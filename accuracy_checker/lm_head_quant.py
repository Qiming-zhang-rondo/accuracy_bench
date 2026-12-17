"""Quant-side output projection QDQ and same-input counterfactuals.

Neither the embedding lookup nor the sampler is an activation of the LM head.
Dispatch on the actual projection's descriptor only, never a model-wide format.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .utils import get_lm_head_module, normalize_quant_type


def _output_module(model):
    head = getattr(model, "lm_head", None)
    return head if head is not None else get_lm_head_module(model)


def _static_calibration(reader, model_path, key):
    """Read only the two per-tensor activation scalars saved by ModelSlim."""
    from .model_loader import ShardWeightReader, build_weight_index

    own_reader = reader is None
    if own_reader:
        reader = ShardWeightReader(model_path, build_weight_index(model_path))
    try:
        base = key.removesuffix(".weight")
        scale = reader.get_tensor(base + ".input_scale")
        offset = reader.get_tensor(base + ".input_offset")
        if scale is None or offset is None or scale.numel() != 1 or offset.numel() != 1:
            raise ValueError("静态 W8A8 要求标量 input_scale 和 input_offset")
        scale, offset = float(scale.item()), float(offset.item())
        if not math.isfinite(scale) or scale <= 0 or not offset.is_integer() or not -128 <= offset <= 127:
            raise ValueError("静态 W8A8 的 input_scale 或 input_offset 无效")
        return dict(input_scale=scale, input_offset=offset)
    finally:
        if own_reader:
            reader.close()


def resolve_lm_head(model, desc, *, mode="auto", enabled=False, requested_type="AUTO",
                    reader=None, model_path=None):
    """Resolve once before L1; activation_applied records execution, not intent."""
    from .layer1_block_compare import _activation_quant_for_weight, _lookup_quant_descriptor

    if mode not in {"auto", "on", "off"}:
        raise ValueError("lm_head_activation_quant must be auto, on or off")
    head = _output_module(model)
    path = next((k for k, module in model.named_modules() if module is head), None)
    key = f"{path}.weight" if path else "lm_head.weight"
    declared = _lookup_quant_descriptor(desc, key)
    if declared is None and key.endswith(".lm_head.weight"):
        key = "lm_head.weight"
        declared = _lookup_quant_descriptor(desc, key)
    if declared is None and getattr(getattr(model, "config", None), "model_type", "") in (
        "deepseek_v4", "deepseek_v41", "deepseek_v4_1",
    ):
        key = "head.weight"
        declared = _lookup_quant_descriptor(desc, key)
    weight = getattr(head, "weight", None)
    kind = normalize_quant_type(declared or getattr(weight, "_acc_quant_type", None) or "FLOAT")
    static = kind == "W8A8" and requested_type.upper() in ("AUTO", "W8A8")
    scheme = "W8A8_STATIC" if static else _activation_quant_for_weight(kind, requested_type)
    requested = mode == "on" or (mode == "auto" and enabled)
    info = dict(mode=mode, weight_type=kind, weight_key=key, activation_type=None,
                activation_applied=False, calls=0)
    if not requested:
        info["reason"] = "未启用输出头输入量化"
    elif scheme is None:
        info["reason"] = f"{kind} 没有与 {requested_type} 匹配的输出头激活量化方案"
    elif not isinstance(head, torch.nn.Linear):
        info["reason"] = "未找到独立的线性输出头"
    elif declared is None:
        info["reason"] = "缺少输出头的量化描述，无法确认激活格式"
    elif static:
        try:
            info.update(_static_calibration(reader, model_path, key))
            info["activation_type"] = scheme
        except ValueError as exc:
            info["reason"] = str(exc)
    else:
        info["activation_type"] = scheme
    if mode == "on" and not info["activation_type"]:
        raise ValueError(f"LM Head {key}: {info['reason']}，请核对 quant_model_description.json")
    return info


def apply_lm_head_qdq(x, info, *, backend="auto", group_size=128, device=None, dtype=None):
    """Apply QDQ in the model dtype before L1's optional FP32 CPU projection."""
    if not info or not info.get("activation_type"):
        return x
    from .layer1_block_compare import _dispatch_act_fake_quant

    work = x.to(device=device or x.device, dtype=dtype or x.dtype)
    if info["activation_type"] == "W8A8_STATIC":
        # The offset correction is already present in dequantized x. Adding
        # the integer kernel's quant_bias here would count that correction twice.
        s, z = info["input_scale"], info["input_offset"]
        q = (work.float() / s + z).round().clamp(-128, 127)
        out = ((q - z) * s).to(work.dtype)
    else:
        out = _dispatch_act_fake_quant(work, info["activation_type"], backend=backend, group_size=group_size)
    result = out.to(device=x.device, dtype=x.dtype)
    info.update(activation_applied=True, calls=info["calls"] + 1, qdq_device=str(work.device),
                qdq_dtype=str(work.dtype))
    return result


def install_lm_head_qdq(model, model_path, *, mode="auto", requested_type="AUTO",
                        backend="auto", group_size=128):
    """Install on one Quant model for generation or captured-logits replay."""
    path = Path(model_path) / "quant_model_description.json"
    desc = {}
    if mode == "on" and path.is_file():
        with path.open(encoding="utf-8") as handle:
            desc = json.load(handle)
    info = resolve_lm_head(model, desc, mode=mode, requested_type=requested_type, model_path=model_path)
    if not info["activation_type"]:
        return None, info

    def before_linear(module, args, kwargs):
        def encode(x):
            return apply_lm_head_qdq(x, info, backend=backend, group_size=group_size)
        if args:
            return (encode(args[0]), *args[1:]), kwargs
        if "input" in kwargs:
            return args, {**kwargs, "input": encode(kwargs["input"])}
        raise ValueError("LM Head forward 缺少输入张量")

    handle = _output_module(model).register_forward_pre_hook(before_linear, with_kwargs=True)
    return handle, info


class _Comparison:
    """Accumulate full-vocabulary statistics without retaining extra logits."""
    def __init__(self):
        self.base2 = self.other2 = self.diff2 = self.dot = 0.0
        self.flips = 0
        self.first = None

    def add(self, a, b, pos):
        a, b = a.float(), b.float()
        self.base2 += (a * a).sum(dtype=torch.float64).item()
        self.other2 += (b * b).sum(dtype=torch.float64).item()
        self.diff2 += (a - b).square().sum(dtype=torch.float64).item()
        self.dot += (a * b).sum(dtype=torch.float64).item()
        flips = a.argmax(-1) != b.argmax(-1)
        self.flips += int(flips.sum())
        if self.first is None and flips.any():
            self.first = pos + int(flips.nonzero()[0, -1])

    def result(self):
        if not all(map(math.isfinite, (self.base2, self.other2, self.diff2, self.dot))):
            raise ValueError("LM Head 对照包含非有限值")
        norm = math.sqrt(self.base2 * self.other2)
        return dict(rel_l2=math.sqrt(self.diff2 / self.base2) if self.base2 else None,
                    cosine=max(-1., min(1., self.dot / norm)) if norm else None,
                    top1_flips=self.flips, first_flip_position=self.first)


@torch.no_grad()
def probe_lm_head(quant_hidden, ref_weight, quant_weight, ref_logits, quant_logits, *,
                  first_position, activation_applied, ref_bias=None, quant_bias=None,
                  rotated=False):
    """Use x_quant before head QDQ as the common input, after the final mixer/norm.

    The patch re-executes the reference head on x_quant. Substituting the real
    reference logits here would erase upstream error and always recover 100%.
    """
    n = quant_hidden.size(1)
    result = dict(positions=n, first_position=first_position, last_position=first_position + n - 1)
    if ref_logits.shape != quant_logits.shape or quant_hidden.size(-1) != ref_weight.size(-1):
        return dict(result, skipped_reason="两侧词表或输出头输入维度不一致，无法做同输入替换")
    if rotated:
        # A fused final norm/rotation cannot be undone by assuming x @ R.T.
        result["skipped_reason"] = "量化侧含旋转，无法确认两侧输出头输入坐标一致，跳过跨权重替换"
        if not activation_applied:
            return result
    weights, activation, combined = _Comparison(), _Comparison(), _Comparison()
    total, patched = _Comparison(), _Comparison()
    # Bound each temporary projection to ~16 MiB. L1 already owns both
    # end-to-end logits matrices. Neither counterfactual is kept in the report.
    chunk = max(1, (16 << 20) // (4 * quant_weight.size(0)))
    for start in range(0, n, chunk):
        span = slice(start, start + chunk)
        pos = first_position + start
        x, actual, reference = quant_hidden[:, span], quant_logits[:, span], ref_logits[:, span]
        weight_only = F.linear(x, quant_weight, quant_bias) if activation_applied else actual
        if activation_applied:
            activation.add(weight_only, actual, pos)
        if not rotated:
            patch = F.linear(x, ref_weight, ref_bias)
            weights.add(patch, weight_only, pos)
            combined.add(patch, actual, pos)
            total.add(reference, actual, pos)
            patched.add(reference, patch, pos)
    result["activation"] = activation.result() if activation_applied else None
    if not rotated:
        base = total.result()["rel_l2"]
        after = patched.result()["rel_l2"]
        recovery = 1. - after / base if base and after is not None else None
        result.update(weights=weights.result(), combined=combined.result(),
                      first_flip_position=combined.first, baseline_rel_l2=base,
                      patch_rel_l2=after, patch_recovery=recovery)
    return result
