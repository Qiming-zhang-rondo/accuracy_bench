"""Compatibility loader for one captured vLLM logits JSON.

The capture format is intentionally permissive: existing tools use slightly
different names (``positions``/``token_positions`` and ``logits``/
``captured_logits``).  Native vLLM ``text_completion`` responses containing
``choices[0].prompt_logprobs`` are accepted directly.  Exact input IDs may
come from response ``prompt_token_ids`` (produced by ``return_token_ids=true``)
or a paired vLLM request whose ``prompt`` is already a token-ID array.  The
normalized object always has the recorded input ids and positions; full
vocabulary logits are optional.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from .token_display import token_display_text


_ID_KEYS = ("input_ids", "prompt_token_ids", "tokens")
_MASK_KEYS = ("attention_mask", "attn_mask", "key_padding_mask")
_POSITION_KEYS = ("token_positions", "positions", "position_ids", "position")
_LOGITS_KEYS = ("logits", "captured_logits", "vllm_logits", "vocab_logits")
_TOPK_KEYS = (
    "prompt_logprobs", "topk", "top_k_logits", "logprobs",
    "token_logprobs", "top_k",
)


@dataclass
class CapturedToken:
    token_id: int
    value: Optional[float] = None
    probability: Optional[float] = None
    token_str: str = ""
    # Native prompt_logprobs can append the observed token outside Top-K.
    display_only: bool = False


@dataclass
class CapturedLogits:
    input_ids: torch.Tensor
    token_positions: List[int]
    attention_mask: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None  # normalized [N, vocab], CPU fp32
    topk: Optional[List[List[CapturedToken]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_path: str = ""

    @property
    def has_full_logits(self) -> bool:
        return self.logits is not None and self.logits.ndim == 2


def _first(mapping: Dict[str, Any], keys: Tuple[str, ...]):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _unwrap(data: Any) -> Dict[str, Any]:
    if isinstance(data, dict):
        # Native /v1/completions response.  vLLM stores prompt_logprobs and
        # prompt_token_ids on each choice, not at the response root.
        choices = data.get("choices")
        if data.get("object") == "text_completion" and isinstance(choices, list):
            choice = next((item for item in choices if isinstance(item, dict)), None)
            if choice is not None and choice.get("prompt_logprobs") is not None:
                merged = dict(data)
                merged.update(choice)
                merged["_capture_format"] = "vllm_text_completion_prompt_logprobs"
                return merged
        for key in ("data", "capture", "result", "payload"):
            child = data.get(key)
            if isinstance(child, dict) and (
                _first(child, _ID_KEYS) is not None
                or _first(child, _LOGITS_KEYS) is not None
                or _first(child, _TOPK_KEYS) is not None
            ):
                merged = dict(data)
                merged.update(child)
                return merged
        return data
    if isinstance(data, list):
        return {"records": data}
    raise ValueError("captured logits JSON must be an object or records array")


def _as_input_ids(value: Any) -> torch.Tensor:
    if isinstance(value, dict):
        value = _first(value, _ID_KEYS)
    if value is None:
        raise ValueError("captured logits JSON missing input_ids")
    ids = torch.as_tensor(value)
    if ids.dtype != torch.long or (ids < 0).any():
        raise ValueError("captured input_ids must be non-negative integer token IDs")
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("captured replay input_ids must have shape [1,S]")
    return ids.cpu()


def _request_prompt_input_ids(request: Dict[str, Any]) -> torch.Tensor:
    prompt = request.get("prompt")
    if (
        isinstance(prompt, list)
        and len(prompt) == 1
        and isinstance(prompt[0], list)
    ):
        prompt = prompt[0]
    if not isinstance(prompt, list) or not prompt or not all(
        isinstance(token_id, int) and not isinstance(token_id, bool)
        for token_id in prompt
    ):
        raise ValueError(
            "paired vLLM request must contain prompt as a non-empty token-ID "
            "array; text prompts are not re-tokenized in exact replay mode"
        )
    return _as_input_ids(prompt)


def _vllm_prompt_input_ids(
    payload: Dict[str, Any], request: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    value = _first(payload, _ID_KEYS)
    if value is not None:
        ids = _as_input_ids(value)
        if request and isinstance(request.get("prompt"), list):
            if not torch.equal(ids, _request_prompt_input_ids(request)):
                raise ValueError("paired request token IDs differ from response prompt_token_ids")
        return ids
    if request is not None:
        return _request_prompt_input_ids(request)
    raise ValueError(
        "vLLM prompt_logprobs response missing prompt_token_ids; "
        "prompt_logprobs[0] is null, so the first prompt token cannot be "
        "reconstructed exactly. Provide --captured_request_json whose prompt "
        "is a token-ID array, place logprob_request.json beside the response, "
        "or re-run vLLM with return_token_ids=true"
    )


def _records_payload(records: Any):
    if not isinstance(records, list) or not records:
        return None
    positions: List[Any] = []
    logits: List[Any] = []
    topk: List[Any] = []
    ids = None
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("captured records must contain one object per position")
        if ids is None:
            ids = _first(record, _ID_KEYS)
        positions.append(_first(record, _POSITION_KEYS))
        logits.append(_first(record, _LOGITS_KEYS))
        topk.append(_first(record, _TOPK_KEYS))
    if not positions or all(value is None for value in logits + topk):
        return None
    return ids, None if all(p is None for p in positions) else positions, logits, topk


def _normalize_positions(raw: Any, seq_len: int) -> List[int]:
    """Absolute indices into the original prompt, independent of saved row count."""
    if raw is None:
        return list(range(seq_len))
    values = raw if isinstance(raw, list) else [raw]
    if len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    if not values or any(type(p) is not int and not (isinstance(p, str) and p.isdecimal())
                         for p in values):
        raise ValueError("captured positions must be non-empty integer indices")
    positions = [int(p) for p in values]
    if min(positions) < 0 or max(positions) >= seq_len:
        raise ValueError(f"captured position outside input sequence of length {seq_len}")
    if len(set(positions)) != len(positions):
        raise ValueError("captured positions must not contain duplicates")
    return positions


def _select_dense_rows(count, positions, seq_len):
    """Distinguish a complete sequence from one preselected row per position."""
    if count == len(positions):
        if count == seq_len and any(p != i for i, p in enumerate(positions)):
            raise ValueError("ambiguous full sequence permutation; use explicit per-position records")
        return False
    if count == seq_len:
        return True
    raise ValueError(f"captured rows ({count}) must match positions ({len(positions)}) "
                     f"or the full input sequence ({seq_len}); provide explicit positions for cropped rows")


def _normalize_full_logits(raw: Any, positions: List[int], input_ids: torch.Tensor):
    if raw is None:
        return None
    keyed = isinstance(raw, dict)
    if keyed:
        # Some collectors serialize rows as {"position": [vocab logits]}.
        # Preserve the requested position order instead of relying on JSON
        # object insertion order.
        ordered = []
        for position in positions:
            value = raw.get(str(position), raw.get(position))
            if value is None:
                raise ValueError(f"captured logits missing position {position}")
            ordered.append(value)
        raw = ordered
    logits = torch.as_tensor(raw, dtype=torch.float32)
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError("captured full logits currently support batch size 1")
        logits = logits[0]
    if logits.ndim != 2 or logits.shape[1] == 0:
        raise ValueError("captured full logits must have shape [N,V] or [1,N,V]")
    if not keyed and _select_dense_rows(logits.shape[0], positions, input_ids.shape[1]):
        logits = logits[positions]
    return logits.cpu()


def _token_from_item(item: Any) -> Optional[CapturedToken]:
    if isinstance(item, dict):
        tid = _first(item, ("token_id", "id", "token"))
        if isinstance(tid, (list, dict)) or tid is None:
            return None
        value = _first(item, ("logit", "value", "score", "logprob"))
        probability = _first(item, ("probability", "prob", "p"))
        if probability is None and "logprob" in item and value is not None:
            # vLLM commonly stores Top-K log-probabilities.  Keep the raw
            # value for diagnostics and derive a display-only probability.
            import math
            probability = math.exp(float(value))
        return CapturedToken(
            token_id=int(tid),
            value=float(value) if value is not None else None,
            probability=float(probability) if probability is not None else None,
            token_str=token_display_text(
                item.get("token_str")
                or item.get("decoded_token")
                or item.get("text")
                or "",
                int(tid),
            ),
        )
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return CapturedToken(token_id=int(item[0]), value=float(item[1]))
    return None


def _normalize_topk(raw: Any, native=False) -> Optional[List[List[CapturedToken]]]:
    if raw is None:
        return None
    # ``top_k`` is also a generation-config integer; it is not a row of
    # captured candidates unless an array/object is supplied.
    if isinstance(raw, (int, float, str)):
        return None
    rows = raw if isinstance(raw, list) else [raw]
    out: List[List[CapturedToken]] = []
    for row in rows:
        if isinstance(row, dict):
            # Common map form: {"123": {"logit": ...}, ...}
            items = []
            for key, value in row.items():
                if isinstance(value, dict):
                    value = dict(value)
                    value.setdefault("token_id", key)
                    items.append(value)
                else:
                    items.append((int(key), value))
        else:
            items = row if isinstance(row, list) else [row]
        # Never take the observed request token's insertion order as rank.
        pairs = []
        for item in items:
            token = _token_from_item(item)
            if token is not None:
                rank = item.get("rank") if isinstance(item, dict) else None
                pairs.append((int(rank) if rank is not None else None, token))
        if any(rank is not None for rank, _ in pairs):
            pairs.sort(key=lambda pair: pair[0] if pair[0] is not None else 2 ** 31)
            # Only the contiguous rank prefix can participate in comparisons.
            gap = False
            for i, (rank, token) in enumerate(pairs, start=1):
                gap |= rank != i
                token.display_only = gap
        elif native and pairs:
            if any(token.value is None for _, token in pairs):
                raise ValueError("vLLM prompt_logprobs needs ranks or logprobs")
            pairs.sort(key=lambda pair: pair[1].value, reverse=True)
        tokens = [token for _, token in pairs]
        out.append(tokens)
    return out


def _native_top_k(topk, positions, input_ids, requested):
    """Determine a common measured K, never treating the extra target as K+1."""
    if type(requested) is int and requested > 0:
        k = requested
    else:
        # Without the request, a last-ranked observed token might be extra.
        # A non-target at rank k proves at least k candidates were requested.
        ids = input_ids[0].tolist()
        k = max((i for p, row in zip(positions, topk)
                 for i, token in enumerate(row, 1)
                 if not token.display_only and token.token_id != ids[p + 1]), default=1)
    for row in topk:
        depth = sum(not t.display_only for t in row)
        if depth:
            k = min(k, depth)
    for row in topk:
        for token in row[k:]:
            token.display_only = True
    return k


def load_captured_logits(
    path: str, request_path: Optional[str] = None,
) -> CapturedLogits:
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    payload = _unwrap(raw)
    native_prompt_logprobs = (
        payload.get("_capture_format")
        == "vllm_text_completion_prompt_logprobs"
    )
    paired_request_path = None
    paired_request = None
    if native_prompt_logprobs and (request_path or _first(payload, _ID_KEYS) is None):
        paired_request_path = request_path
        if paired_request_path is None:
            candidate = os.path.join(os.path.dirname(os.path.abspath(path)),
                                     "logprob_request.json")
            if os.path.isfile(candidate):
                paired_request_path = candidate
        if paired_request_path is not None:
            paired_request_path = os.path.abspath(paired_request_path)
            with open(paired_request_path, encoding="utf-8") as handle:
                paired_request = json.load(handle)
            if not isinstance(paired_request, dict):
                raise ValueError("paired vLLM request JSON must be an object")
    record_data = _records_payload(payload.get("records"))

    if record_data is not None:
        record_ids, positions_raw, record_logits, record_topk = record_data
        input_ids = _as_input_ids(
            _first(payload, _ID_KEYS) if _first(payload, _ID_KEYS) is not None else record_ids
        )
        logits_raw = record_logits
        topk_raw = None if all(item is None for item in record_topk) else record_topk
    else:
        input_ids = (
            _vllm_prompt_input_ids(payload, paired_request)
            if native_prompt_logprobs
            else _as_input_ids(_first(payload, _ID_KEYS))
        )
        logits_raw = _first(payload, _LOGITS_KEYS)
        topk_raw = _first(payload, _TOPK_KEYS)
        positions_raw = _first(payload, _POSITION_KEYS)
        if positions_raw is None and isinstance(logits_raw, dict):
            positions_raw = list(logits_raw)

    seq_len = input_ids.shape[1]
    positions = _normalize_positions(positions_raw, seq_len)

    # Record-style logits are already one row per position.  For ordinary
    # [B,S,V] captures, _normalize_full_logits selects the recorded positions.
    if record_data is not None:
        if len(logits_raw) != len(positions):
            raise ValueError("cropped records must explicitly identify each position")
        if all(item is None for item in logits_raw):
            logits = None
        else:
            if any(item is None for item in logits_raw):
                raise ValueError("record logits must be present for every position")
            logits = torch.as_tensor(logits_raw, dtype=torch.float32)
            if logits.ndim == 3 and logits.shape[1] == 1:
                logits = logits[:, 0]
            if logits.ndim != 2 or logits.shape[1] == 0:
                raise ValueError("record logits must be one vector per position")
            logits = logits.cpu()
    else:
        logits = _normalize_full_logits(logits_raw, positions, input_ids)

    topk = _normalize_topk(topk_raw, native=native_prompt_logprobs)
    if topk is not None and record_data is None and not native_prompt_logprobs:
        if _select_dense_rows(len(topk), positions, seq_len):
            topk = [topk[p] for p in positions]
    if native_prompt_logprobs:
        if logits is not None:
            raise ValueError(
                "native vLLM prompt_logprobs response unexpectedly contains full logits"
            )
        if positions != list(range(seq_len)) or len(topk or []) != seq_len:
            raise ValueError(
                "vLLM prompt_logprobs rows must match prompt_token_ids length"
            )
        # prompt_logprobs[i] is the distribution used to score prompt token i,
        # while Hugging Face logits at row i-1 predict that token.  Drop the
        # leading null row and shift positions by one for exact alignment.
        aligned = [
            (prompt_position - 1, row)
            for prompt_position, row in zip(positions, topk or [])
            if prompt_position > 0 and row
        ]
        positions = [position for position, _ in aligned]
        topk = [row for _, row in aligned]
        if not topk:
            raise ValueError(
                "vLLM prompt_logprobs response has no comparable prompt positions"
            )
    if logits is None and topk is None:
        raise ValueError(
            "captured logits JSON must contain full logits or Top-K fields"
        )
    if topk is not None and len(topk) != len(positions):
        raise ValueError("captured Top-K rows count does not match positions")
    metadata = {
        key: payload[key]
        for key in ("model", "tokenizer", "tokenizer_path", "prompt", "generation_config", "temperature", "top_p", "top_k")
        if key in payload
    }
    if native_prompt_logprobs:
        metadata.update({
            "capture_format": "vllm_text_completion_prompt_logprobs",
            "response_id": payload.get("id"),
            "response_text": payload.get("text"),
            "finish_reason": payload.get("finish_reason"),
            "input_ids_source": (
                "response_prompt_token_ids"
                if _first(payload, _ID_KEYS) is not None else "paired_request_prompt_ids"
            ),
            "paired_request_json": paired_request_path,
        })
        metadata["prompt_logprobs_top_k"] = _native_top_k(
            topk, positions, input_ids, (paired_request or {}).get("prompt_logprobs"),
        )
    attention_mask = _first(payload, _MASK_KEYS)
    if attention_mask is not None:
        attention_mask = torch.as_tensor(attention_mask, dtype=torch.long)
        if attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("captured attention_mask must have same shape as input_ids")
        attention_mask = attention_mask.cpu()
    return CapturedLogits(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_positions=positions,
        logits=logits,
        topk=topk,
        metadata=metadata,
        source_path=path,
    )


__all__ = ["CapturedToken", "CapturedLogits", "load_captured_logits"]
