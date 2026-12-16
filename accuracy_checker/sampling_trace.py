"""Bounded, read-only observations of Transformers' actual generation pipeline.

Keep at most one pending decode step's full vocabulary on CPU.  The next call
to the processors (or the returned sequences for the last step) tells us the
chosen token without drawing from the RNG again.  Retain only summaries.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch

from .model_structure import get_model_components
from .token_display import token_display_text

MAX_TRACE_STEPS = 256


def validate_trace_steps(steps):
    if type(steps) is not int or not 0 <= steps <= MAX_TRACE_STEPS:
        raise ValueError(f"sampling_trace_steps 必须为 0..{MAX_TRACE_STEPS} 的整数")


def _compare(left, right, label=None):
    if left is None or right is None:
        return None
    changed = left != right
    count = int(changed.sum())
    mask_changes = left.isfinite() ^ right.isfinite()
    masked = int(mask_changes.sum())
    # Masked scores can be -inf. Never serialize Inf, NaN or silently report
    # a zero maximum if the only changes were masks.
    result = {"equal": count == 0, "changed_count": count, "masked_count": masked,
              "max_abs_diff": 0.}
    if count:
        delta = (left - right).abs().masked_fill_(~changed, 0.)
        diff = float(delta.max())
        result["max_abs_diff"] = diff if math.isfinite(diff) else None
        if label is not None:
            # Show an actual changed token, even outside the displayed Top-5.
            i = int(mask_changes.int().argmax() if masked else delta.argmax())
            before, after = float(left[i]), float(right[i])
            result["example"] = {
                "id": i, "token": label(i),
                "before": before if math.isfinite(before) else None,
                "after": after if math.isfinite(after) else None,
            }
    return result


def _summary(scores, selected, label):
    if scores is None:
        return None
    n = int(scores.isfinite().sum())
    probs = scores.softmax(-1)
    result = {"finite_count": n, "top": [], "selected_logit": None, "selected_prob": None}
    if not n or not probs.isfinite().all():
        return result
    if scores[selected].isfinite():
        result["selected_logit"] = float(scores[selected])
    result["selected_prob"] = float(probs[selected])
    top = scores.topk(min(5, n)).indices.tolist()
    # topk does not guarantee which tied item comes first. HF greedy selects
    # the first maximum, so use that same tie-break for the displayed Top-1.
    winner = int(scores.argmax())
    if winner != top[0]:
        top = [winner, *[i for i in top if i != winner][:4]]
    for i in top:
        result["top"].append({"id": i, "token": label(i), "logit": float(scores[i]),
                              "prob": float(probs[i])})
    return result


def _configured_cap(config):
    """Only use the final-head setting. Attention soft caps are unrelated."""
    nested = getattr(config, "text_config", None)
    for item in (nested, config):
        key = "final_logit_softcapping"
        cap = item.get(key) if isinstance(item, dict) else getattr(item, key, None)
        if cap is not None:
            if type(cap) in (int, float) and math.isfinite(cap) and cap > 0:
                return float(cap)
            break
    return None


def _check_softcap(head, model, cap, dtype):
    """Test a hypothesis on observed vocabulary scores, before processors.

    Allow a low-precision division/tanh/multiply and final cast. A match
    within that envelope is evidence of consistency, not proof of a kernel.
    """
    result = {"cap": cap, "status": "indeterminate"}
    if head is None or not (head.isfinite().all() and model.isfinite().all()):
        return result
    expected = (head / cap).tanh() * cap
    error = (model - expected).abs()
    signal = (head - expected).abs()
    # Use a separate bound for each token so an extreme value cannot
    # provide an overly permissive absolute tolerance across the vocabulary.
    rtol = 3 * torch.finfo(dtype).eps
    tol = 1e-6 + expected.abs() * rtol
    result.update(max_abs_diff=error.max().item(), expected_change=signal.max().item(),
                  rtol=rtol, atol=1e-6)
    if (error > tol).any():
        result["status"] = "unchanged" if torch.equal(head, model) else "mismatch"
    elif (signal > 2 * tol).any():
        result["status"] = "consistent"
    return result


class _Tap:
    """LogitsProcessorList inspects the exact two-argument signature."""

    def __init__(self, trace, stages):
        self.trace, self.stages = trace, stages

    def __call__(self, input_ids, scores):
        self.trace.observe(input_ids, scores, self.stages)
        return scores


class _Trace:
    def __init__(self, tokenizer, limit, batch_size):
        self.tokenizer = tokenizer
        self.limit = limit
        self.rows = [[] for _ in range(batch_size)]
        self.finished = set()
        self.eos_ids = set()
        self.meta = {"requested_steps": limit, "processors": [], "temperature": None,
                     "temperature_applied": False, "do_sample": None}
        self.warnings = set()
        self.count = 0
        self.head = None
        self.cap = None
        self.head_dtype = torch.float32
        self.pending = {}

    def instrument(self, processors, config):
        from transformers import LogitsProcessorList

        if (not isinstance(processors, LogitsProcessorList) or not hasattr(config, "do_sample")
                or getattr(config, "num_beams", 1) != 1):
            self.warnings.add("仅支持 Transformers 单束 greedy / sampling 生成")
            self.limit = 0
            return processors

        names = [type(p).__name__ for p in processors]
        temp = next((i for i, name in enumerate(names) if name == "TemperatureLogitsWarper"), None)
        before = temp if temp is not None else next(
            (i for i, name in enumerate(names) if name.endswith("LogitsWarper")), len(names)
        )
        self.meta.update(
            processors=[name for name in names if name != "GenerationProgressProcessor"],
            do_sample=bool(config.do_sample),
            temperature_applied=temp is not None,
            temperature=processors[temp].temperature if temp is not None else None,
        )
        # A model's generation_config can supply defaults absent from the request.
        # Record parameters only on processors actually present in this call.
        for kind, attribute in (("TopKLogitsWarper", "top_k"), ("TopPLogitsWarper", "top_p"),
                                ("RepetitionPenaltyLogitsProcessor", "penalty")):
            if kind in names:
                key = "repetition_penalty" if attribute == "penalty" else attribute
                self.meta[key] = getattr(processors[names.index(kind)], attribute, None)
        eos = getattr(config, "eos_token_id", None)
        if eos is not None:
            self.eos_ids = set(torch.as_tensor(eos).flatten().tolist())

        # One tap per boundary, even if two stages coincide. Keep the actual
        # processors, in their original order, including any model defaults.
        taps = {0: ["model_logits"]}
        taps.setdefault(before, []).append("pre_temperature")
        if temp is not None:
            taps.setdefault(temp + 1, []).append("post_temperature")
        taps.setdefault(len(names), []).append("final")
        observed = LogitsProcessorList()
        for i in range(len(names) + 1):
            if i in taps:
                observed.append(_Tap(self, taps[i]))
            if i < len(names):
                observed.append(processors[i])
        return observed

    def capture_head(self, module, args, output):
        if self.count >= self.limit:
            return
        if torch.is_tensor(output) and output.ndim in (2, 3):
            last = output[:, -1, :] if output.ndim == 3 else output
            if last.shape[0] == len(self.rows):
                self.head_dtype = last.dtype
                self.head = last.detach().to(device="cpu", dtype=torch.float32, copy=True)

    def observe(self, ids, scores, stages):
        if stages[0] == "model_logits":
            self.finish_step(ids)
            if self.count >= self.limit:
                return
            if scores.ndim != 2 or scores.shape[0] != len(self.rows):
                self.warnings.add("处理器的 batch 或 logits 形状无法逐条对齐")
                self.limit = 0
                return
            self.position = ids.shape[-1]
            self.count += 1
            if self.head is not None and self.head.shape == scores.shape:
                self.pending["lm_head"] = self.head
                self.pending_dtype = self.head_dtype
            else:
                self.warnings.add("未观测到与当前词表同形的 LM Head 输出")
            self.head = None
        elif not self.pending:
            return
        # Copy before the next processor can modify the same storage in place.
        snapshot = scores.detach().to(device="cpu", dtype=torch.float32, copy=True)
        for stage in stages:
            self.pending[stage] = snapshot

    def finish_step(self, ids):
        if not self.pending:
            return
        pending, self.pending = self.pending, {}
        if "final" not in pending or ids.shape[1] != self.position + 1:
            self.warnings.add("无法对齐采样结果与位置，已跳过该步")
            return

        labels = {}

        def label(i):
            if i not in labels:
                try:
                    text = self.tokenizer.decode([i], skip_special_tokens=False)
                except (AttributeError, IndexError, KeyError, OverflowError, RuntimeError, TypeError, ValueError):
                    text = ""
                labels[i] = token_display_text(text, i)
            return labels[i]

        for b, token in enumerate(ids[:, self.position].tolist()):
            if b in self.finished:
                continue
            if token in self.eos_ids:
                self.finished.add(b)  # Keep the first EOS, ignore later batch padding.
            row = {name: matrix[b] for name, matrix in pending.items()}
            stages = {name: _summary(row.get(name), token, label) for name in (
                "lm_head", "model_logits", "pre_temperature", "post_temperature", "final"
            )}
            head, model, pre = row.get("lm_head"), row["model_logits"], row["pre_temperature"]
            self.rows[b].append({
                "step": self.count, "position": self.position, "token_id": token,
                "token": label(token), "stages": stages,
                "lm_head_vs_pre_temperature": _compare(head, pre, label),
                "lm_head_vs_model_logits": _compare(head, model),
                "model_logits_vs_pre_temperature": _compare(model, pre),
            })
            if self.cap is not None:
                self.rows[b][-1]["softcap"] = _check_softcap(
                    head, model, self.cap, self.pending_dtype if head is not None else torch.float32)

    def results(self, sequences):
        self.finish_step(sequences)
        if not self.count and not self.warnings:
            self.warnings.add("当前 generate 未经过可观测的 Transformers logits 处理链")
        warning = "；".join(sorted(self.warnings)) or None
        return [{**self.meta, "steps": steps, "warning": warning} for steps in self.rows]


@contextmanager
def trace_sampling(model, tokenizer, steps, batch_size):
    """Only instrument this Boundary batch's model. Never patch HF globally."""
    validate_trace_steps(steps)
    if not steps:
        yield None
        return

    trace = _Trace(tokenizer, steps, batch_size)
    trace.cap = _configured_cap(getattr(model, "config", None))
    original = getattr(model, "_get_logits_processor", None)
    if not callable(original) or callable(getattr(model, "_get_logits_warper", None)):
        # Older HF applies a separate warper list *after* logits_processor.
        # Reporting the processor output as the final score would be wrong.
        trace.warnings.add("当前模型或 Transformers 版本未使用统一的 logits 处理链，无法确认最终分数")
        yield trace
        return

    def build(*args, **kwargs):
        processors = original(*args, **kwargs)
        config = kwargs.get("generation_config") if not args else args[0]
        return trace.instrument(processors, config)

    try:
        head = get_model_components(model).lm_head
    except ValueError:
        head = getattr(model, "lm_head", None)
    overridden = "_get_logits_processor" in vars(model)
    model._get_logits_processor = build
    hook = None
    try:
        if isinstance(head, torch.nn.Module):
            hook = head.register_forward_hook(trace.capture_head)
        yield trace
    finally:
        if hook is not None:
            hook.remove()
        if overridden:
            model._get_logits_processor = original
        else:
            del model._get_logits_processor
