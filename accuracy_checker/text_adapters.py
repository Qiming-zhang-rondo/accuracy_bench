"""Dispatch the versioned text backbones by checkpoint contract, never file name."""
from __future__ import annotations

import json
import os
from pathlib import Path

V41 = "deepseek_v41"
K31 = "kimi_k31"
NAMES = {V41: "DeepSeek-V4.1 Flash", K31: "Kimi K3.1 Pro"}


def generation_uses_cache(adapter):
    """Only the native text decoders have a full-prefix diagnostic baseline."""
    return adapter not in NAMES or os.getenv("ACC_BENCH_FULL_PREFIX") != "1"


def text_adapter(raw):
    if not raw:
        return None
    def read(key):
        return raw.get(key) if isinstance(raw, dict) else getattr(raw, key, None)

    model_type = str(read("model_type") or "").lower()
    archs = read("architectures") or []
    if isinstance(archs, str):
        archs = [archs]
    names = {str(a).lower() for a in archs}
    text = read("text_config")
    nested = text.get("model_type") if isinstance(text, dict) else getattr(text, "model_type", None)
    if (model_type in {V41, "deepseek_v41_text", "deepseek_v4_1"}
            or nested == "deepseek_v41_text" or "deepseekv41forcausallm" in names):
        return V41
    if model_type in {K31, "kimi_k3_1"} or "kimik31forconditionalgeneration" in names:
        return K31
    return None


def validate_pair(ref, quant):
    """Never compare first-generation blocks against a different graph."""
    kind = text_adapter(ref)
    if kind != text_adapter(quant):
        raise ValueError("Ref/Quant 文本主干版本不同，请核对两侧 config.json")
    if not kind:
        return
    x, y = (r.get("text_config") or r for r in (ref, quant))
    fields = ("num_hidden_layers", "hidden_size", "num_attention_heads", "vocab_size",
              "moe_intermediate_size", "q_lora_rank", "qk_rope_head_dim")
    if kind == V41:
        fields += ("hc_mult", "n_routed_experts", "num_experts_per_tok", "sliding_window",
                   "engram_layer_ids", "engram_num_embeddings", "kv_source_layer_ids",
                   "index_source_layer_ids", "candidate_source_layer_id", "index_topk",
                   "candidate_block_size", "candidate_topk_blocks", "rope_theta", "rope_scaling")
    else:
        fields += ("attn_res_block_size", "linear_attn_config", "dsa_config", "num_experts",
                   "num_experts_per_token", "kv_lora_rank", "routed_expert_hidden_size",
                   "first_k_dense_replace", "hidden_act")
    diff = [k for k in fields if x.get(k) != y.get(k)]
    if kind == V41:
        n = x.get("num_hidden_layers", 0)
        if x.get("compress_ratios", [])[:n] != y.get("compress_ratios", [])[:n]:
            diff.append("compress_ratios")
    if diff:
        raise ValueError(f"{NAMES[kind]} Ref/Quant 主干配置不一致: {', '.join(diff)}")


def validate_request(args, mode):
    from .model_loader import _read_raw_model_config
    skip_ref = mode == "boundary" and (args.no_ref or args.boundary_issue_mode == "intermittent")
    paths = (args.quant_model,) if skip_ref else (args.ref_model, args.quant_model)
    raw = [_read_raw_model_config(p) for p in paths if p]
    kinds = [text_adapter(r) for r in raw]
    if args.model_type in NAMES and args.model_type not in kinds:
        raise ValueError(f"--model_type {args.model_type} 与检查点 config.json 不匹配")
    kind = next((k for k in kinds if k), None)
    if not kind:
        return
    if len(raw) == 2:
        validate_pair(*raw)
    if args.model_type not in {"auto", kind}:
        raise ValueError(f"{NAMES[kind]} 请使用 --model_type {kind} 或 auto")
    if args.prefill_parallel != "pp":
        raise ValueError(f"{NAMES[kind]} 仅支持 --prefill_parallel pp")
    if mode != "boundary" and args.quant_method != "dequantize":
        raise ValueError(f"{NAMES[kind]} 需要 --quant_method dequantize")
    if mode in {"l1", "full"} and args.compare_mode != "grouped_dual":
        raise ValueError(f"{NAMES[kind]} 分层读取专家需要 --compare_mode grouped_dual")
    if kind == K31 and args.kimi_kda_backend not in {"auto", "torch"}:
        raise ValueError("Kimi K3.1 使用 torch KDA，请使用 --kimi_kda_backend auto 或 torch")


def final_modules(model):
    from .model_structure import get_model_components
    parts = get_model_components(model)
    m = parts.text_model
    return tuple(module for module in (
        parts.final_norm, parts.lm_head, getattr(m, "hc_head", None),
        getattr(m, "hyper_connection_mixer", None), getattr(m, "output_attn_res_norm", None),
        getattr(m, "output_attn_res_proj", None),
    ) if module is not None)



def bind_kimi_experts(comparator, layer, layer_idx, reader, desc, is_quant, is_ct, device,
                      activation=False):
    """Use the same selected-expert computation for L1, L2 and HF generation."""
    moe = getattr(layer, "block_sparse_moe", None)
    if moe is not None:
        moe.forward = comparator._make_chunked_mlp_forward(
            None, layer, [device], comparator.expert_chunk_size or 8, layer_idx,
            reader, desc, is_quant, is_ct, apply_activation_quant=activation,
        )


def load_text_backbone(path, dtype, devices, chunk_size=8, verbose=True):
    """Load shared text parameters by PP stage, leave experts and Engram on disk."""
    import logging
    from .model_loader import (
        build_weight_index, create_model_skeleton, is_compressed_tensors_model,
        is_quantized_model, load_layer_weights_indexed, native_quant_description,
        ShardWeightReader,
    )
    from .model_structure import get_model_components
    from .utils import normalize_quant_desc_values

    logger = logging.getLogger(__name__)
    model = create_model_skeleton(path, dtype=dtype, verbose=verbose, streaming_experts=True)
    parts = get_model_components(model)
    adapter = text_adapter(model.config)
    if adapter not in NAMES:
        raise ValueError(f"Unknown text adapter: {path}")
    desc_file = Path(path) / "quant_model_description.json"
    desc = (normalize_quant_desc_values(json.loads(desc_file.read_text(encoding="utf-8")))
            if desc_file.is_file() else native_quant_description(path))
    index = build_weight_index(path)
    if not index:
        raise FileNotFoundError(f"No safetensors in {path}")
    reader = ShardWeightReader(path, index)
    quantized, ct = is_quantized_model(path), is_compressed_tensors_model(path)
    if adapter == K31:
        from .layer1_block_compare import ShardedBlockComparator
        comparator = ShardedBlockComparator(
            path, path, tokenizer=None, dtype=dtype, verbose=False,
            compare_mode="grouped_dual", expert_chunk_size=chunk_size or 8,
        )

    def load(indices):
        load_layer_weights_indexed(
            model, path, indices, "cpu", dtype, index, reader,
            is_quant=quantized, is_ct=ct, quant_desc=desc,
            skip_routed_experts=True, verbose=False,
        )

    try:
        load([])
        parts.embed.to(devices[0])
        n = len(parts.layers)
        for i, layer in enumerate(parts.layers):
            owner = devices[i * len(devices) // n]
            load([i])
            layer.to(owner)
            if adapter == K31:
                bind_kimi_experts(comparator, layer, i, reader, desc, quantized, ct, owner)
            if verbose and (i == 0 or (i+1) % 8 == 0 or i+1 == n):
                logger.info("  %s · 已加载 %d/%d 层 · %s", NAMES[adapter], i+1, n, owner)
        load([-1])
        for module in final_modules(model):
            module.to(devices[-1])
        missing = [k for k, v in model.named_parameters() if v.is_meta]
        if missing:
            raise ValueError(f"{adapter} 未载入参数: {missing[:4]}")
    finally:
        # close() drops cached safetensors handles. Kimi reopens individual
        # shards lazily through the same reader in subsequent MoE forwards.
        reader.close()
    model._acc_text_adapter = adapter
    return model.eval()
