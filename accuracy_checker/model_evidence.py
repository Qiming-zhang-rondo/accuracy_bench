"""Small, offline evidence for reports. Never load weights or run a tokenizer.

Distinguish config declarations, weight descriptors and what was actually
compared. In particular neither a C8 directory name nor cache scale metadata
establishes the cache arithmetic executed by the deployment framework.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from array import array
from pathlib import Path

from .text_adapters import K31, V41, text_adapter


def input_evidence(ids, source, mode=None):
    """Fingerprint one *final* ID sequence, before batch repetition."""
    result = {"source": source}
    if mode is not None:
        result["chat_template_mode"] = mode
        result["template_applied"] = (source == "messages" or mode == "always")
    if source == "captured_input_ids":
        result["template_applied"] = False
    if ids is None:
        return result
    values = ids.tolist() if hasattr(ids, "tolist") else ids
    if not isinstance(values, (list, tuple)):
        return result
    if len(values) == 1 and isinstance(values[0], (list, tuple)):
        values = values[0]
    if not values or not all(type(i) is int and 0 <= i < 2**63 for i in values):
        return result  # No silent batch flattening, dtype conversion or re-tokenization.
    data = array("q", values)
    if sys.byteorder != "little":
        data.byteswap()
    return {**result, "token_count": len(data), "hash_format": "int64-le",
            "sha256": hashlib.sha256(data).hexdigest()}


def _common_input(rows):
    """Do not claim that differently tokenized inputs or legacy caches match."""
    if not rows:
        return {}
    common = {k: v for k, v in rows[0].items() if all(r.get(k) == v for r in rows)}
    if len({r["sha256"] for r in rows if "sha256" in r}) > 1:
        common["mismatch"] = True
    return common


def _read_json(path, max_bytes):
    # Reporting must not invalidate an otherwise successful diagnostic.
    try:
        if path.is_file() and path.stat().st_size <= max_bytes:
            with path.open(encoding="utf-8") as f:
                obj = json.load(f)
                if isinstance(obj, dict):
                    return obj
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _strings(xs):
    return isinstance(xs, list) and all(isinstance(x, str) and 0 < len(x) <= 96 for x in xs)


def _integer(x, minimum=0):
    return type(x) is int and x >= minimum


_QWEN4 = {"qwen4_exp_text", "qwen4_exp"}
_QWEN35_MOE = {"qwen3_5_moe", "qwen3_5_moe_text"}
_QWEN35 = _QWEN35_MOE | {"qwen3_5", "qwen3_5_text", "qwen3_next"}


_KIMI = {"kimi_k3", K31}


def _attention(c, kind, n):
    if kind in _KIMI:
        linear = c.get("linear_attn_config")
        dsa = c.get("dsa_config")
        if not isinstance(linear, dict) or (kind == K31 and not isinstance(dsa, dict)):
            return None, None
        kda = linear.get("kda_layers")
        other = linear.get("full_attn_layers")
        if not (isinstance(kda, list) and isinstance(other, list)
                and all(_integer(i, 1) for i in kda + other)
                and sorted(kda + other) == list(range(1, n+1))):
            return None, None
        if kind == K31 and dsa.get("dsa_layers") != other:
            return None, None
        # Both official Kimi schedules are one-based.
        indices = set(kda)
        full = "gated_dsa" if kind == K31 else "gated_mla"
        return ["kda" if i+1 in indices else full for i in range(n)], "linear_attn_config" + (
            " + dsa_config" if kind == K31 else "")
    if kind == V41:
        ratios = c.get("compress_ratios")
        lookup = {0: "sliding_attention", 1: "csa_ratio_1", 2: "csa_ratio_2"}
        if (isinstance(ratios, list) and len(ratios) >= n
                and all(_integer(r) and r in lookup for r in ratios[:n])):
            return [lookup[r] for r in ratios[:n]], "compress_ratios[:num_hidden_layers]"
        return None, None
    if kind == "iquest_q1":
        # IQuest's decoder builds this schedule before forward, and ignores
        # a stale serialized layer_types when sliding windows are disabled.
        if c.get("use_sliding_window") is False or c.get("use_hybrid_layers") is False:
            return ["full_attention"] * n, "use_sliding_window/use_hybrid_layers"
        first, block, last = (c.get(key) for key in
                              ("first_layers_types", "hybrid_layers_types_block", "last_layers_types"))
        count = c.get("num_hybrid_layers_block")
        if (_integer(count) and count <= n and _strings(first) and _strings(last)
                and (not count or _strings(block))):
            if len(first) + count * len(block or []) + len(last) == n:
                return first + (block or []) * count + last, "hybrid_layers_types_block"
            return None, None
    layers = c.get("layer_types")
    if _strings(layers) and len(layers) == n:
        if kind in _QWEN4:  # HF converts legacy full_attention into QSA.
            return ["indexed_attention" if x == "full_attention" else x for x in layers], "layer_types (QSA)"
        if kind == "glm_moe_dsa":
            return ["mla_dsa" if x == "indexed_attention" else x for x in layers], "layer_types (GLM DSA)"
        return layers, "layer_types"
    interval = c.get("full_attention_interval")
    if kind in _QWEN4 | _QWEN35 and _integer(interval, 1):
        dense = "indexed_attention" if kind in _QWEN4 else "full_attention"
        return [dense if (i+1) % interval == 0 else "linear_attention" for i in range(n)], "full_attention_interval"
    if kind == "deepseek_v4":
        ratios = c.get("compress_ratios")
        if isinstance(ratios, list) and len(ratios) >= n and all(_integer(r) for r in ratios[:n]):
            lookup = {0: "sliding_attention", 4: "compressed_sparse_attention",
                      128: "heavily_compressed_attention"}
            return [lookup.get(r) for r in ratios[:n]], "compress_ratios"
    if kind in {"glm_moe_dsa", "glm_mla", "deepseek_v3", "deepseek_v2"} and _integer(c.get("kv_lora_rank"), 1):
        return ["mla_dsa" if kind == "glm_moe_dsa" else "mla"] * n, "model_type + kv_lora_rank"
    return None, None


def _ffn(c, kind, n, experts):
    layers = c.get("mlp_layer_types")
    if _strings(layers) and len(layers) == n:
        return ["moe" if x == "sparse" else x for x in layers], "mlp_layer_types"
    if kind in {"qwen3", "qwen3_5", "qwen3_5_text", "llama"} and not experts:
        return ["dense"] * n, "model_type"
    if not experts:
        return None, None
    if kind == V41:
        return ["moe"] * n, "model_type + n_routed_experts"
    if kind in _KIMI:
        first, freq = c.get("first_k_dense_replace"), c.get("moe_layer_freq")
        if _integer(first) and _integer(freq, 1):
            return ["moe" if i >= first and i % freq == 0 else "dense" for i in range(n)], "first_k_dense_replace + moe_layer_freq"
    if kind in _QWEN4 | _QWEN35_MOE:
        return ["moe"] * n, "model_type + num_experts"
    if kind == "deepseek_v4":
        n_hash = c.get("num_hash_layers")
        if _integer(n_hash):
            return ["hash_moe" if i < n_hash else "moe" for i in range(n)], "num_hash_layers"
    first = c.get("first_k_dense_replace")
    if _integer(first) and kind in {"glm_moe_dsa", "glm_mla", "deepseek_v3", "deepseek_v2"}:
        interval = c.get("moe_layer_freq", 1) if kind == "deepseek_v2" else 1
        if _integer(interval, 1):
            return ["dense" if i < first or i % interval else "moe" for i in range(n)], "first_k_dense_replace"
    if kind in {"iquest_q1", "qwen3_moe", "qwen2_moe", "qwen3_next"}:
        mlp_only = c.get("mlp_only_layers", [0] if kind == "iquest_q1" else [])
        step = 1 if kind == "iquest_q1" else c.get("decoder_sparse_step", 1)
        if isinstance(mlp_only, list) and all(_integer(x) for x in mlp_only) and _integer(step, 1):
            dense = set(mlp_only)
            return ["dense" if i in dense or (i+1) % step else "moe" for i in range(n)], "mlp_only_layers + model_type"
    return None, None


# Allow-list only the short format strings, never dump an entire descriptor.
_FORMAT = re.compile(r"(?:W\d+A\d+|FP\d+|INT\d+|FLOAT|DEEPSEEK_FP4)(?:_[A-Z0-9_]+)?")


def descriptor_formats(desc):
    if not desc:
        return {}
    formats = sorted({s for s in desc.values()
                      if isinstance(s, str) and len(s) < 64 and _FORMAT.fullmatch(s)})
    if not formats:
        return {}
    source = ("native_loader" if any(k.startswith("__acc_native_") or k.startswith("__acc_deepseek")
                                      for k in desc) else "quant_model_description.json")
    result = {"quant_formats": formats[:32], "quant_formats_source": source}
    # PLE exports may declare only a shard's .quant_type. Never infer the
    # table type from the model-wide W/A format or a neighboring projection.
    ple = {}
    for key, value in desc.items():
        if ".ple.ple_embedding.ngram_embedding." not in key or value not in formats:
            continue
        match = re.search(r"(?:^|\.)layers\.(\d{1,4})\.ple\.ple_embedding\.ngram_embedding\."
                          r"(?:shard_\d+\.)?(?:weight|quant_type)$", key)
        if match:
            ple.setdefault(match[1], set()).add(value)
    if ple:
        result["ple_table_formats"] = sorted(set().union(*ple.values()))[:8]
        result["ple_formats_by_layer"] = {idx: sorted(types)[:8] for idx, types in ple.items()}
    return result


def describe_checkpoint(path, side, formats=None):
    """Only explicit settings and registered model-specific layer schedules."""
    if not path:
        return {}
    root = Path(path)
    raw = _read_json(root / "config.json", 4 << 20)
    text = raw.get("text_config")
    nested = isinstance(text, dict) and bool(text)
    c = {**raw, **text} if nested else raw
    out = {}
    if raw:
        out["source"] = f"{side}/config.json" + (" · text_config" if nested else "")
    for key in ("model_type", "expert_dtype"):
        if isinstance(c.get(key), str):
            out[key] = c[key]
    adapter = text_adapter(raw)
    if adapter or raw.get("model_type") == "kimi_k3":
        out["model_type"] = adapter or "kimi_k3"
        if nested:
            out["text_model_type"] = text.get("model_type")
        if _integer(c.get("num_experts_per_token"), 1):
            out["num_experts_per_tok"] = c["num_experts_per_token"]
        dsa = c.get("dsa_config")
        for name in ("attn_res_block_size", "hc_mult", "index_topk"):
            value = dsa.get(name, c.get(name)) if isinstance(dsa, dict) else c.get(name)
            if _integer(value, 1):
                out[name] = value
    if _strings(c.get("architectures")):
        out["architectures"] = c["architectures"][:8]
    for key in ("num_hidden_layers", "hidden_size", "head_dim", "num_attention_heads",
                "num_key_value_heads", "vocab_size", "num_experts_per_tok", "sliding_window",
                "num_experts", "kv_lora_rank", "num_mtp_layers", "max_position_embeddings"):
        if _integer(c.get(key)):
            out[key] = c[key]
    for key in ("n_routed_experts", "num_local_experts"):
        if _integer(c.get(key)):
            out.setdefault("num_experts", c[key])
    for key in ("final_logit_softcapping", "logit_scale"):
        value = c.get(key)
        if type(value) is int or (type(value) is float and math.isfinite(value)):
            out[key] = value
    dtype = c.get("dtype") or c.get("torch_dtype")
    if isinstance(dtype, str):
        out["config_dtype"] = dtype
    quant = raw.get("quantization_config") or c.get("quantization_config")
    if isinstance(quant, dict) and isinstance(quant.get("quant_method"), str):
        out["quant_method"] = quant["quant_method"]
        if isinstance(quant.get("expert_dtype"), str):
            out.setdefault("expert_dtype", quant["expert_dtype"])
        if isinstance(quant.get("format"), str):
            out["weight_format"] = quant["format"]
    if formats is None:
        formats = descriptor_formats(_read_json(root / "quant_model_description.json", 32 << 20))
    out.update(formats)

    kind, n = out.get("model_type"), out.get("num_hidden_layers", 0)
    if 0 < n <= 4096:
        for key, (layers, source) in (
            ("attention", _attention(c, kind, n)),
            ("ffn", _ffn(c, kind, n, out.get("num_experts"))),
        ):
            if layers:
                out[key], out[key + "_source"] = layers, source
        if kind == V41:
            for key in ("engram_layer_ids", "kv_source_layer_ids", "index_source_layer_ids"):
                ids = c.get(key)
                if isinstance(ids, list) and all(_integer(i) and i < n for i in ids):
                    out[key] = ids
            if _integer(c.get("candidate_source_layer_id")) and c["candidate_source_layer_id"] < n:
                out["candidate_source_layer_id"] = c["candidate_source_layer_id"]
        ple = c.get("ple_layer_ids")
        if kind in _QWEN4 and isinstance(ple, list) and all(_integer(i, 1) and i <= n for i in ple):
            out["ple_layers"] = [i-1 for i in ple]  # config uses 1-based layer IDs
    return out


_ARCH_FIELDS = (
    "model_type", "num_hidden_layers", "hidden_size", "head_dim", "num_attention_heads",
    "num_key_value_heads", "num_experts", "num_experts_per_tok", "vocab_size", "attention",
    "ffn", "sliding_window", "final_logit_softcapping", "logit_scale", "kv_lora_rank", "ple_layers",
    "engram_layer_ids", "kv_source_layer_ids", "index_source_layer_ids", "candidate_source_layer_id",
    "attn_res_block_size", "hc_mult", "index_topk",
)


def _boundary_evidence(boundary, execution):
    ev = boundary.get("evidence", {})
    execution["framework_name"] = boundary.get("framework_name")
    if ev.get("lm_head"):
        execution["lm_head"] = ev["lm_head"]
    execution["limitations"] = list(boundary.get("limitations") or [])
    if ev.get("error"):
        execution["error"] = str(ev["error"])[:1000]
    captured = ev.get("captured_logits")
    if captured is not None:
        return captured.get("input_evidence", {})
    runs = ev.get("transformers_run", {})
    for key in ("thinking", "max_new_tokens", "concurrency", "num_runs", "sampling_trace_steps"):
        if key in ev:
            execution[key] = ev[key]
    rows = []
    for side in ("quant", "ref"):
        batch = runs.get(side)
        if not batch:
            continue
        execution[side + "_runs"] = {k: batch[k] for k in (
            "completed_runs", "badcase_runs", "inconclusive_runs", "clean_runs",
            "badcase_rate", "first_badcase_run", "stopped_early") if k in batch}
        actual = batch.get("runs", [])
        if actual and actual[0].get("generation_config"):
            # Only supplied kwargs, not parameters inherited from model defaults.
            execution[side + "_generation_kwargs"] = actual[0]["generation_config"]
        if actual and actual[0].get("decode_stats"):
            # Batch statistics repeat on each row. Show one batch, never sum across rows.
            execution[side + "_first_batch"] = actual[0]["decode_stats"]
        rows.extend(r.get("input_evidence", {}) for r in actual)
    return _common_input(rows)


def build_model_evidence(args, mode, *, l2_results=None, boundary=None, l0=None):
    """Bundle small, explicitly sourced fields for all four diagnostic modes."""
    execution = {"mode": mode, "dtype": getattr(args, "dtype", None),
                 "kv_cache_quant_verified": False}
    formats = getattr(args, "_report_formats", {})
    quant = describe_checkpoint(getattr(args, "quant_model", None), "quant", formats.get("quant"))
    skip_ref = mode == "boundary" and (
        getattr(args, "no_ref", False) or getattr(args, "boundary_issue_mode", None) == "intermittent")
    ref = {} if skip_ref else describe_checkpoint(getattr(args, "ref_model", None), "ref", formats.get("ref"))
    identity = getattr(args, "_report_input", {})
    if mode != "l2":
        execution["prefill_parallel"] = getattr(args, "prefill_parallel", None)
    if mode == "boundary":
        execution["boundary_issue_mode"] = getattr(args, "boundary_issue_mode", "reproducible")
        identity = _boundary_evidence(boundary or {}, execution)
    else:
        limits = []
        if getattr(args, "_report_lm_head", None):
            execution["lm_head"] = args._report_lm_head
        execution.update(
            rotation_requested=bool(getattr(args, "rotation_matrix", None)),
            activation_quant_requested=getattr(args, "_report_activation_request",
                                               bool(getattr(args, "activation_quant", False))),
            quant_method=getattr(args, "quant_method", None),
        )
        if mode in ("l1", "full"):
            execution["compare_mode"] = getattr(args, "compare_mode", None)
            execution["activation_profile_requested"] = bool(getattr(args, "activation_profile", False))
        if l0 is not None:
            execution.update(l0_status=l0.overall_status, l0_summary=l0.summary)
            limits.extend(f"L0 {c.status} · {c.name} · {c.detail[:300]}"
                          for c in getattr(l0, "checks", ()) if c.status in {"WARN", "FAIL"})
        if l2_results:
            layers = [r for r in l2_results if isinstance(r, dict)]
            cache_rows = [r.get("input_evidence", {}) for r in layers]
            cached = _common_input(cache_rows)
            execution["l2_tokens_verified"] = bool(cached.get("sha256"))
            if mode == "l2" or not identity:
                identity = cached
            elif _common_input([identity, *cache_rows]).get("mismatch"):
                identity = {"mismatch": True}
                execution["l2_tokens_verified"] = False
            runs = {r.get("cache_run_id") for r in layers if r.get("cache_run_id")}
            if len(runs) > 1:
                limits.append("L2 各层来自不同批次的 L1 缓存，请用同一次运行的层输入复核。")
            if getattr(args, "_report_cache_run", None) and runs - {args._report_cache_run}:
                limits.append("L2 使用了本次 L1 之外的缓存。请核对缓存来源后再关联两阶段结果。")
            configs = [r["activation_replay"] for r in layers if r.get("activation_replay")]
            if configs:
                mixed = any(row != configs[0] for row in configs)
                execution["l2_activation_replay"] = "mixed" if mixed else configs[0]
                if mixed:
                    limits.append("L2 各层的激活量化回放配置不同，请统一配置并刷新缓存。")
        if limits:
            execution["limitations"] = limits
    return {
        "ref": ref,
        "quant": quant,
        "input": identity,
        "execution": execution,
        "disagreements": [k for k in _ARCH_FIELDS if k in ref and k in quant and ref[k] != quant[k]],
    }
