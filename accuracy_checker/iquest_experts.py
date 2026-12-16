"""Read one IQuest-Q1 expert in the published BF16 or msModelSlim fused layout."""

import torch

from .utils import normalize_quant_type


def iquest_expert_projections(reader, prefix, quant_desc):
    """Gate and up are packed in this order in the first tensor."""
    if prefix + ".fc" in reader.weight_map:
        keys = (prefix + ".fc", prefix + ".proj")
    else:
        keys = tuple(prefix + ".routed_experts." + name for name in ("w13_weight", "w2_weight"))
    desc = quant_desc or {}
    result = []
    for key, alias in zip(keys, ("gate_proj", "down_proj")):
        if key not in reader.weight_map:
            raise KeyError(f"IQuest-Q1 packed expert projection missing: {key}")
        kind = normalize_quant_type(desc.get(key, desc.get(f"{prefix}.0.{alias}.weight", "FLOAT")))
        result.append((key, kind))
    return result


class _ExpertMetadata:
    """Translate Linear-style metadata names to packed sibling tensors."""

    def __init__(self, reader, key, expert_id, num_experts):
        self.reader, self.key = reader, key
        self.expert_id, self.num_experts = expert_id, num_experts

    def get_tensor(self, name):
        suffix = name.rsplit(".", 1)[-1].removeprefix("weight_")
        actual = self.key + "_" + suffix
        if actual not in self.reader.weight_map:
            return None
        shape = self.reader.get_tensor_shape(actual)
        if not shape or shape[0] != self.num_experts:
            raise ValueError(f"IQuest-Q1 {actual} expected an expert dimension, got {shape}")
        return self.reader.get_tensor_slice(actual, self.expert_id, expected_first_dim=self.num_experts)


def load_iquest_expert(reader, expert_prefix, expert_id, quant_desc, dtype, device="cpu", *, num_experts):
    """Decode a single expert without materializing any other expert on the host."""
    from .model_loader import _dequant_msslim_weight

    if not 0 <= expert_id < num_experts:
        raise IndexError(f"IQuest-Q1 expert {expert_id} outside [0, {num_experts})")
    matrices = []
    for key, kind in iquest_expert_projections(reader, expert_prefix, quant_desc):
        shape = reader.get_tensor_shape(key)
        if len(shape) != 3 or shape[0] != num_experts:
            raise ValueError(f"IQuest-Q1 {key} expected [{num_experts}, out, in], got {shape}")
        payload = reader.get_tensor_slice(key, expert_id, expected_first_dim=num_experts)
        metadata = _ExpertMetadata(reader, key, expert_id, num_experts)
        if kind == "FLOAT":
            if payload.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise ValueError(f"IQuest-Q1 {key}: missing quantization descriptor for {payload.dtype}")
            decoded = payload
        elif kind == "W8A8_MXFP8":
            from .model_loader import dequantize_weight_mxfp8
            scale = metadata.get_tensor("weight_scale")
            rows, columns = payload.shape
            if (scale is None or scale.dtype != torch.uint8 or columns % 32
                    or scale.shape != (rows, columns // 32)):
                raise ValueError(f"IQuest-Q1 {key} needs E8M0 byte scales [out, in/32]")
            if payload.dtype not in (torch.uint8, torch.float8_e4m3fn):
                raise ValueError(f"IQuest-Q1 {key} needs an E4M3FN payload, got {payload.dtype}")
            decoded = dequantize_weight_mxfp8(payload.view(torch.float8_e4m3fn), scale, dtype=dtype)
        else:
            decoded, status = _dequant_msslim_weight(payload, kind, key, metadata, dtype)
            if status != "loaded" or decoded is None:
                raise ValueError(f"IQuest-Q1 failed to decode {key} as {kind} ({status})")
        matrices.append(decoded.to(device=device, dtype=dtype))
    fc, proj = matrices
    if fc.shape != (2 * proj.shape[1], proj.shape[0]):
        raise ValueError(f"IQuest-Q1 incompatible fc/proj shapes: {fc.shape} and {proj.shape}")
    return fc, proj
