"""
L2 Cache 机制

L2 把 target_layer 的 input hidden_states 缓存到磁盘。
同 model/prompt/layer/version 再次运行时直接加载，跳过前置层。

V1 L1 和 V2 subgraph_locate 共用此模块。

Cache 目录:
  优先级: --cache_dir 参数 > ACC_CACHE_DIR 环境变量 > 当前目录下的 .acc_cache/
  目录不存在时自动创建。
"""

import hashlib
import json
import os
import time

import torch


_cache_dir_override = None


def set_cache_dir(path: str):
    """设置 cache 目录（由 --cache_dir 参数调用）"""
    global _cache_dir_override
    _cache_dir_override = path


def get_cache_dir() -> str:
    if _cache_dir_override is not None:
        return _cache_dir_override
    env = os.environ.get("ACC_CACHE_DIR", "")
    if env:
        return env
    return os.path.join(os.getcwd(), ".acc_cache")


def get_report_dir() -> str:
    return os.path.join(get_cache_dir(), "reports")


CACHE_FORMAT_VERSION = "4"  # v4 also stores token ids needed by hash-routed MoE replay
INT4_UNPACK_VERSION = "2"  # bump when _decode_int4_packed changes
QWEN4_PLE_RUNTIME_VERSION = "int64-config-v1"


def _model_cache_identity(model_path: str) -> str:
    # Old Qwen4 caches may contain hidden states from rounded PLE hash IDs.
    # Version only this architecture; leave other models' cache keys intact.
    model_path = os.fspath(model_path)
    try:
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
        text = config.get("text_config", config)
        if config.get("model_type") in {"qwen4_exp", "qwen4_exp_text"} or text.get("model_type") in {"qwen4_exp", "qwen4_exp_text"}:
            return model_path + "|qwen4_ple:" + QWEN4_PLE_RUNTIME_VERSION
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return model_path


def model_hash(model_path: str) -> str:
    return hashlib.sha256(_model_cache_identity(model_path).encode()).hexdigest()[:8]


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:8]


def _cache_key(model_path, prompt, seqlen, target_layer, side, quant_mode):
    mh = model_hash(model_path)
    ph = prompt_hash(prompt)
    return f"{mh}_{ph}_s{seqlen}_L{target_layer}_{side}_{CACHE_FORMAT_VERSION}_{INT4_UNPACK_VERSION}_{quant_mode}.pt"


def _latest_manifest_path(ref_model_path, quant_model_path, prompt, quant_mode):
    identity = "\0".join((_model_cache_identity(ref_model_path), _model_cache_identity(quant_model_path), prompt, quant_mode))
    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
    return os.path.join(get_cache_dir(), f"latest_l1_{digest}.json")


def save_latest_l1_cache_manifest(ref_model_path, quant_model_path, prompt,
                                  quant_mode, layers, *, run_id=None, lm_head=None):
    """Publish the cache layers produced by the latest successful L1 run."""
    cache_dir = get_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    path = _latest_manifest_path(
        ref_model_path, quant_model_path, prompt, quant_mode
    )
    payload = {
        "version": 1,
        "created_at": time.time(),
        "ref_model_hash": model_hash(ref_model_path),
        "quant_model_hash": model_hash(quant_model_path),
        "prompt_hash": prompt_hash(prompt),
        "quant_mode": quant_mode,
        "layers": sorted({int(layer) for layer in layers}),
    }
    # The output projection is downstream of every cached decoder input.
    # Keep only its small, measured summary, never another copy of the logits.
    if run_id:
        payload["run_id"] = run_id
        if lm_head and lm_head.get("probe"):
            payload["lm_head"] = lm_head
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
    return path


def load_latest_l1_cache_manifest(ref_model_path, quant_model_path, prompt,
                                  quant_mode):
    """Return the latest L1 layer set, or None for legacy/no manifest."""
    payload = _read_manifest(ref_model_path, quant_model_path, prompt, quant_mode)
    layers = payload.get("layers")
    if not isinstance(layers, list):
        return None
    try:
        return sorted({int(layer) for layer in layers})
    except (TypeError, ValueError):
        return None


def _read_manifest(ref_model_path, quant_model_path, prompt, quant_mode):
    path = _latest_manifest_path(ref_model_path, quant_model_path, prompt, quant_mode)
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def cached_lm_head(ref_model_path, quant_model_path, prompt, quant_mode, results):
    """Attach an L1 head experiment only to decoder replays from that exact run."""
    payload = _read_manifest(ref_model_path, quant_model_path, prompt, quant_mode)
    head, run = payload.get("lm_head"), payload.get("run_id")
    if not run or not isinstance(head, dict) or not results:
        return None
    if any(row.get("cache_run_id") != run or row.get("layer_idx") not in payload.get("layers", [])
           for row in results):
        return None
    return dict(head, source="l1_cache", run_id=run)


def save_cache(model_path, prompt, seqlen, target_layer, side, quant_mode,
               tensor, layer_state=None, input_ids=None, replay_config=None, run_id=None):
    cache_dir = get_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    key = _cache_key(model_path, prompt, seqlen, target_layer, side, quant_mode)
    path = os.path.join(cache_dir, key)
    if layer_state is None and input_ids is None and replay_config is None and run_id is None:
        payload = tensor.cpu()
    else:
        payload = {
            "hidden_states": tensor.cpu(),
            "layer_state": ({k: v.detach().cpu() for k, v in layer_state.items()}
                            if isinstance(layer_state, dict) else
                            layer_state.cpu() if layer_state is not None else None),
            "input_ids": input_ids.cpu() if input_ids is not None else None,
            "replay_config": replay_config,
            "run_id": run_id,
        }
    torch.save(payload, path)
    return path


def load_cache(model_path, prompt, seqlen, target_layer, side, quant_mode, device):
    cache_dir = get_cache_dir()
    key = _cache_key(model_path, prompt, seqlen, target_layer, side, quant_mode)
    path = os.path.join(cache_dir, key)
    if not os.path.exists(path):
        return None
    tensor = torch.load(path, weights_only=True, map_location=device)
    return tensor
