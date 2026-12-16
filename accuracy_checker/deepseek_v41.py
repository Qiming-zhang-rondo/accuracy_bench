"""DeepSeek-V4.1 Flash text decoder for full-prefix and incremental diagnostics.

Equations and released tensor layout: deepseek-ai/DeepSeek-V4.1-Flash-1214,
inference/{model,engram,kernel}.py. The benchmark compares decoded weights
with floating-point attention state. It does not emulate deployment cache
packing, image spans or speculative decoding.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel

from .prefix_cache import PrefixCache, PrefixGenerationMixin, append_tokens, cached_logits_output, causal_topk


def is_v41(config):
    from .text_adapters import V41, text_adapter
    return text_adapter(config) == V41


class DeepseekV41Config(PretrainedConfig):
    model_type = "deepseek_v41"

    def __init__(self, **kwargs):
        text = kwargs.pop("text_config", None)
        kwargs.pop("vision_config", None)
        if text is not None:
            text = text.copy() if isinstance(text, dict) else text.to_dict()
            if text.get("model_type") and not is_v41(text):
                raise ValueError("DeepSeek-V4.1 requires a deepseek_v41_text backbone")
            kwargs.update(text)
        kwargs.pop("model_type", None)
        fields = dict(
            vocab_size=129280, hidden_size=5120, moe_intermediate_size=2304,
            num_hidden_layers=40, num_attention_heads=64, num_key_value_heads=1,
            head_dim=512, qk_rope_head_dim=64, q_lora_rank=1280, o_lora_rank=1024,
            o_groups=8, swiglu_limit=10., rms_norm_eps=1e-20, n_routed_experts=384,
            n_shared_experts=1, num_experts_per_tok=6, scoring_func="sqrtsoftplus",
            norm_topk_prob=True, routed_scaling_factor=1.5, sliding_window=128,
            index_n_heads=32, index_head_dim=128, index_topk=512,
            hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, engram_layer_ids=[],
            candidate_source_layer_id=-1, candidate_block_size=8, candidate_topk_blocks=2048,
            compress_rope_theta=160000., rope_theta=10000., tie_word_embeddings=False,
            max_position_embeddings=1048576, use_cache=True,
        )
        fields.update(kwargs)
        n = fields["num_hidden_layers"]
        if n == 40:
            fields.setdefault("compress_ratios", [0] * 2 + [2] * 18 + [1] * 20)
            fields.setdefault("kv_source_layer_ids", [2, 8, 14, 20])
            fields.setdefault("index_source_layer_ids", [2, 8, 14, 20, 24, 28, 32, 36])
            if "candidate_source_layer_id" not in kwargs:
                fields["candidate_source_layer_id"] = 20
        else:
            fields.setdefault("compress_ratios", [0] * n)
            fields.setdefault("kv_source_layer_ids", [])
            fields.setdefault("index_source_layer_ids", [])
        # Store decoder parameters independently of Transformers' rope aliases.
        yarn = fields.pop("rope_scaling", None) or fields.pop("v41_yarn", None) or {}
        if yarn.get("rope_type", yarn.get("type", "yarn")) not in ("yarn", "default"):
            raise ValueError("Unsupported DeepSeek-V4.1 RoPE variant")
        theta = fields.pop("rope_theta")
        super().__init__(**fields)
        self.v41_yarn = yarn
        self.rope_theta = theta
        self.use_cache = fields["use_cache"]
        for token in ("pad_token_id", "bos_token_id", "eos_token_id"):
            if token in fields:
                setattr(self, token, fields[token])
        self._check_schedule()

    def _check_schedule(self):
        n = self.num_hidden_layers
        if (n <= 0 or len(self.compress_ratios) < n or self.o_groups <= 0 or
                self.num_attention_heads % self.o_groups or
                self.num_key_value_heads != 1 or self.hc_mult < 1 or self.hc_sinkhorn_iters < 1 or
                self.sliding_window < 1 or self.index_topk < 1 or self.qk_rope_head_dim % 2 or
                not 0 < self.qk_rope_head_dim <= min(self.head_dim, self.index_head_dim) or
                self.n_shared_experts != 1 or self.scoring_func != "sqrtsoftplus" or
                getattr(self, "hidden_act", "silu") != "silu" or getattr(self, "attention_bias", False) or
                not 0 < self.num_experts_per_tok <= self.n_routed_experts):
            raise ValueError("Unsupported DeepSeek-V4.1 text configuration")
        kv, idx = set(self.kv_source_layer_ids), set(self.index_source_layer_ids)
        candidate = self.candidate_source_layer_id
        if not kv <= idx or not idx <= set(range(n)) or (candidate >= 0 and candidate not in idx):
            raise ValueError("Invalid DeepSeek-V4.1 cross-layer attention sources")
        if candidate >= 0 and (min(self.candidate_topk_blocks, self.candidate_block_size) < 1 or
                               self.candidate_topk_blocks * self.candidate_block_size < self.index_topk):
            raise ValueError("Invalid DeepSeek-V4.1 candidate budget")
        for i, ratio in enumerate(self.compress_ratios[:n]):
            if (ratio not in (0, 1, 2) or (not ratio and i in idx) or
                    (ratio and (not i or ratio != self.compress_ratios[i - 1]) and i not in kv) or
                    (0 <= candidate < i and i in kv)):
                raise ValueError(f"Invalid DeepSeek-V4.1 compression source at layer {i}")
        if self.engram_layer_ids:
            fields = ("engram_max_ngram_size", "engram_head_dim", "engram_n_heads",
                      "engram_vocab_size", "engram_compressed_vocab_size")
            if (not set(self.engram_layer_ids) <= set(range(n))
                    or len(self.engram_layer_ids) != len(getattr(self, "engram_num_embeddings", []))
                    or any(getattr(self, field, 0) <= 0 for field in fields)
                    or self.engram_max_ngram_size < 2
                    or len(self.engram_layer_ids) != len(set(self.engram_layer_ids))
                    or not 0 <= getattr(self, "engram_pad_token_id", -1) < self.vocab_size):
                raise ValueError("Invalid DeepSeek-V4.1 Engram schedule")


class _Store:
    """One lazy checkpoint reader per side. Neither expert banks nor tables are Parameters."""
    def __init__(self, path):
        self.path = path
        self._reader = None
        self._desc = {}

    @property
    def reader(self):
        if self._reader is None:
            from .model_loader import ShardWeightReader, build_weight_index
            from .utils import normalize_quant_desc_values
            desc = Path(self.path) / "quant_model_description.json"
            if desc.is_file():
                self._desc = normalize_quant_desc_values(json.loads(desc.read_text(encoding="utf-8")))
            self._reader = ShardWeightReader(self.path, build_weight_index(self.path))
        return self._reader

    def projection(self, i, expert, proj, shape, x):
        from .model_loader import (_dequant_msslim_weight, _quant_desc_type_for_reader,
                                   dequantize_deepseek_v4_native_weight)
        name = f"model.layers.{i}.mlp.experts.{expert}.{proj}.weight"
        reader = self.reader
        key, _ = reader._resolve_key(name)
        if key is None:
            key, _ = reader._resolve_key(name.replace(".experts.", ".routed."))
        if key is None:
            raise ValueError(f"Missing V4.1 routed weight {name}")
        base = key[:-len(".weight")]
        value = reader.get_tensor(key)
        scheme = _quant_desc_type_for_reader(self._desc, name, reader)
        scale = reader.get_tensor(base + ".scale")
        if scale is not None:
            if value.dtype == torch.uint8 or "float4" in str(value.dtype):
                value = value.view(torch.int8)
            scheme = "DEEPSEEK_FP4" if value.dtype == torch.int8 else "FP8_E4M3"
            value = dequantize_deepseek_v4_native_weight(value, scale, dtype=x.dtype)
        elif scheme != "FLOAT":
            value, _ = _dequant_msslim_weight(value, scheme, base, reader, x.dtype)
        elif not value.is_floating_point() or "float8" in str(value.dtype):
            raise ValueError(f"Missing scale/quantization descriptor for {key}")
        if value is None or tuple(value.shape) != shape:
            raise ValueError(f"Unsupported DeepSeek-V4.1 expert tensor {key}, expected {shape}")
        return value.to(device=x.device, dtype=x.dtype), scheme, key

    def table(self, i, indices, shape):
        from .model_loader import _decode_deepseek_v4_e8m0_scale
        reader = self.reader
        base = f"model.layers.{i}.engram.embed."
        # Only request the unique rows from the mapped safetensors slices.
        unique, back = torch.unique(indices.cpu().reshape(-1), sorted=True, return_inverse=True)
        def gather(suffix, expected):
            key = base + suffix
            if reader.get_tensor_shape(key) != expected:
                raise ValueError(f"Invalid V4.1 Engram {key}, expected {expected}")
            resolved, shard = reader._resolve_key(key)
            mapped = reader._get_sf(shard).get_slice(resolved)
            return mapped[unique.tolist()]
        values = gather("weight", shape)
        if str(values.dtype) == "torch.float8_e4m3fn":
            if shape[1] % 32:
                raise ValueError("V4.1 FP8 Engram rows require 32-column scales")
            scale = gather("scale", (shape[0], shape[1] // 32))
            scale = _decode_deepseek_v4_e8m0_scale(scale)
            values = (values.float().unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)
        elif values.dtype not in {torch.float16, torch.float32, torch.bfloat16}:
            raise ValueError(f"Unsupported V4.1 Engram dtype {values.dtype}")
        return values.index_select(0, back).view(*indices.shape, shape[1])


@lru_cache(maxsize=4)
def _token_map(tokenizer_json, expected):
    from tokenizers import Regex, Tokenizer, normalizers
    backend = Tokenizer.from_file(str(tokenizer_json))
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
    ])
    compressed, ids = {}, []
    for i in range(backend.get_vocab_size(with_added_tokens=True)):
        raw = backend.decode([i], skip_special_tokens=False)
        if "\ufffd" in raw:
            label = backend.id_to_token(i)
        else:
            value = normalizer.normalize_str(raw)
            label = " " if value == " " else (value.strip() or raw)
        ids.append(compressed.setdefault(label, len(compressed)))
    if len(compressed) != expected:
        raise ValueError(f"V4.1 Engram vocabulary has {len(compressed)} compressed ids, expected {expected}")
    return torch.tensor(ids, dtype=torch.long, device="cpu")


def _hash_layout(c, i):
    from sympy import nextprime
    order = c.engram_layer_ids.index(i)
    width = (c.engram_max_ngram_size - 1) * c.engram_n_heads
    prime = c.engram_vocab_size - 1
    sizes = []
    for idx in range((order + 1) * width):
        prime = int(nextprime(prime))
        if idx >= order * width:
            sizes.append(prime)
    if sum(sizes) != c.engram_num_embeddings[order]:
        raise ValueError(f"V4.1 layer {i} Engram row count differs from the hash layout")
    return sizes


def _hash_ids(ids, token_map, c, i, sizes, slot=None):
    import numpy as np
    ids = ids.detach().cpu().long()
    if ids.min() < 0 or ids.max() >= len(token_map):
        raise ValueError("V4.1 token id outside the Engram tokenizer map")
    length = c.engram_max_ngram_size
    rng = np.random.default_rng(i * 10007)
    bound = max(1, np.iinfo(np.int64).max // c.engram_compressed_vocab_size // 2)
    multipliers = torch.from_numpy(1 + 2 * rng.integers(bound, size=length, dtype=np.int64))
    # Only the previous n-1 normalized IDs are needed. Hash and look up rows
    # for this input chunk, never for the preceding prompt during decode.
    current = token_map[ids]
    previous = slot.get("engram_tail") if slot is not None else None
    if previous is None:
        history = F.pad(current, (length - 1, 0), value=int(token_map[c.engram_pad_token_id]))
    else:
        history = torch.cat((previous, current), 1)
    if slot is not None:
        slot["engram_tail"] = history[:, 1 - length:].clone()
    products = history.unfold(1, length, 1).flip(-1) * multipliers
    buckets = torch.tensor(sizes, dtype=torch.long, device="cpu")
    rolling = products[..., 0]
    rows = []
    for shift, primes in enumerate(buckets.split(c.engram_n_heads), 1):
        rolling = torch.bitwise_xor(rolling, products[..., shift])
        rows.append(rolling.unsqueeze(-1).remainder(primes))
    return torch.cat(rows, -1) + (buckets.cumsum(0) - buckets)


class _Engram(nn.Module):
    def __init__(self, c, i, store):
        super().__init__()
        self.config, self.idx, self.store = c, i, store
        self.sizes = _hash_layout(c, i)
        self.shape = sum(self.sizes), c.engram_head_dim
        if store is None:
            self.embed = nn.Embedding(*self.shape)
        self.wkv = nn.Linear(len(self.sizes) * c.engram_head_dim,
                             (c.hc_mult + 1) * c.hidden_size, bias=False)
        self.q_weight = nn.Parameter(torch.ones(c.hc_mult, c.hidden_size))
        self.k_weight = nn.Parameter(torch.ones_like(self.q_weight))

    def forward(self, x, ids, slot=None):
        c = self.config
        if ids is None or tuple(ids.shape) != tuple(x.shape[:2]):
            raise ValueError("V4.1 Engram requires aligned input_ids")
        if self.store is not None:
            mapping = _token_map(Path(self.store.path) / "tokenizer.json", c.engram_compressed_vocab_size)
        else:
            if c.engram_compressed_vocab_size != c.vocab_size:
                raise ValueError("V4.1 Engram requires a tokenizer.json for compressed IDs")
            mapping = torch.arange(c.vocab_size, device="cpu")
        indices = _hash_ids(ids, mapping, c, self.idx, self.sizes, slot)
        if self.store is None:
            values = self.embed(indices.to(x.device))
        else:
            values = self.store.table(self.idx, indices, self.shape).to(x)
        kv = self.wkv(values.flatten(-2)).float().unflatten(-1, (c.hc_mult + 1, c.hidden_size))
        k, v = kv[..., :-1, :], kv[..., -1:, :]
        q = x.float()
        similarity = (q * (self.q_weight.float() * self.k_weight.float()) * k).sum(-1)
        similarity *= torch.rsqrt(q.square().mean(-1) + c.rms_norm_eps)
        similarity *= torch.rsqrt(k.square().mean(-1) + c.rms_norm_eps) * c.hidden_size ** -0.5
        score = torch.copysign(similarity.abs().clamp_min(1e-6).sqrt(), similarity)
        return (q + score.sigmoid().unsqueeze(-1) * v).to(x.dtype)


class _Norm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        h = x.float()
        return (self.weight.float() * (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps))).to(x.dtype)


def _angles(c, length, compressed, device, start=0):
    d = c.qk_rope_head_dim
    base = c.compress_rope_theta if compressed else c.rope_theta
    band = torch.arange(d // 2, dtype=torch.float32, device=device)
    frequency = 1.0 / (base ** (band * (2. / d)))
    yarn = c.v41_yarn
    if compressed and yarn.get("original_max_position_embeddings", 0) > 0:
        def cutoff(beta):
            return math.log(yarn["original_max_position_embeddings"] / (2 * math.pi * beta)) * d / (2 * math.log(base))
        begin = max(0, math.floor(cutoff(yarn.get("beta_fast", 32))))
        end = min(d - 1, math.ceil(cutoff(yarn.get("beta_slow", 1))))
        ramp = ((band - begin) / max(end - begin, 1e-3)).clamp(0, 1)
        frequency = frequency * (1 - ramp) + (frequency / yarn["factor"]) * ramp
    theta = torch.arange(start, start + length, device=device, dtype=torch.float32)[:, None] * frequency
    return theta.cos(), theta.sin()


def _rotate(x, angles, inverse=False):
    cos, sin = angles
    n = cos.shape[-1] * 2
    shape = (1, x.shape[1]) + (1,) * (x.ndim - 3) + (n // 2,)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    if inverse:
        sin = -sin
    a, b = x[..., -n:].float().unflatten(-1, (-1, 2)).unbind(-1)
    pair = torch.stack((a * cos - b * sin, a * sin + b * cos), -1)
    return torch.cat((x[..., :-n], pair.flatten(-2).to(x.dtype)), -1)


class _GroupedLinear(nn.Linear):
    def forward(self, x):
        groups = x.size(-2)
        return torch.einsum("bsgd,grd->bsgr", x, self.weight.view(groups, -1, x.size(-1)))


class _FloatLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x.float(), self.weight.float())


class _Compressor(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.ratio = ratio
        projection = _FloatLinear if ratio > 1 else nn.Linear
        self.kv_proj = projection(c.hidden_size, c.head_dim, bias=False)
        if ratio > 1:
            self.gate_proj = _FloatLinear(c.hidden_size, c.head_dim, bias=False)
        self.kv_norm = _Norm(c.head_dim, c.rms_norm_eps)

    def forward(self, x, slot=None):
        r = self.ratio
        if r == 1:
            return self.kv_norm(self.kv_proj(x))
        # The no-cache oracle discards the final partial group. For cached
        # decode, retain its two FP32 projections until the group completes.
        cut = (x if slot is not None else x[:, :x.shape[1] // r * r]).float()
        kv, scores = self.kv_proj(cut), self.gate_proj(cut)
        if slot is not None:
            prev = slot.pop("partial", None)
            if prev is not None:
                kv = torch.cat((prev[0], kv), 1)
                scores = torch.cat((prev[1], scores), 1)
            if kv.size(1) % r:
                end = kv.size(1) // r * r
                slot["partial"] = (kv[:, end:].detach().clone(), scores[:, end:].detach().clone())
                kv, scores = kv[:, :end], scores[:, :end]
        groups = kv.size(1) // r
        if not groups:
            return kv.to(x.dtype)
        pooled = (kv.unflatten(1, (groups, r)) * scores.unflatten(1, (groups, r)).softmax(2)).sum(2)
        return self.kv_norm(pooled.to(x.dtype))


def _candidates(scores, visible, size, count):
    """Select the best blocks plus the forced newest block (included in budget)."""
    padded = F.pad(scores, (0, -scores.size(-1) % size), value=-torch.inf)
    maxima = padded.unflatten(-1, (-1, size)).amax(-1)
    last = (visible - 1) // size
    block = torch.arange(maxima.shape[-1], device=scores.device)
    maxima.masked_fill_(block == last, torch.inf)
    selected = causal_topk(maxima, min(count, maxima.shape[-1]), block)
    # Preserve the newest-first, descending-score candidate layout.
    values = maxima.gather(-1, selected.clamp_min(0)).masked_fill_(selected < 0, -torch.inf)
    return selected.gather(-1, values.argsort(dim=-1, descending=True))


class _Indexer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.config, self.idx = c, i
        self.wq_b = nn.Linear(c.q_lora_rank, c.index_n_heads * c.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(c.hidden_size, c.index_n_heads, bias=False)
        if i in c.kv_source_layer_ids:
            self.wk = nn.Linear(c.head_dim, c.index_head_dim, bias=False)
            self.k_norm = _Norm(c.index_head_dim, c.rms_norm_eps)

    def forward(self, x, qr, angles, state, start=0):
        c = self.config
        keys = state["index_key"]
        batch, seq = x.shape[:2]
        nk = keys.size(1)
        if not nk:
            return x.new_empty((batch, seq, 0), dtype=torch.long)
        ratio = c.compress_ratios[self.idx]
        q = _rotate(self.wq_b(qr).unflatten(-1, (c.index_n_heads, c.index_head_dim)), angles)
        weights = self.weights_proj(x) * (c.index_n_heads * c.index_head_dim) ** -0.5
        # Bound score temporaries (including for long contexts). Keep only the
        # winning block IDs across layers, never a [batch, seq, seq] bitmap.
        step = max(1, min(128, (16 << 20) // (batch * c.index_n_heads * nk)))
        arange = torch.arange(nk, device=x.device)
        count = min(nk, c.index_topk)
        candidates, parts = [], []
        prune_blocks = nk > c.candidate_topk_blocks * c.candidate_block_size
        for lo in range(0, seq, step):
            hi = min(seq, lo + step)
            visible = (torch.arange(start + lo + 1, start + hi + 1, device=x.device) // ratio)[:, None]
            heads = torch.einsum("bqhd,bkd->bqhk", q[:, lo:hi], keys)
            scores = (heads.relu() * weights[:, lo:hi, :, None]).sum(-2)
            scores.masked_fill_(arange >= visible, -torch.inf)
            if prune_blocks and self.idx == c.candidate_source_layer_id:
                blocks = _candidates(scores, visible, c.candidate_block_size, c.candidate_topk_blocks)
                candidates.append(blocks.int())
            elif prune_blocks and 0 <= c.candidate_source_layer_id < self.idx:
                allowed = state["candidate_blocks"][:, lo:hi].long()
                table = x.new_zeros((batch, hi - lo, 1 + math.ceil(nk / c.candidate_block_size)), dtype=torch.bool)
                table.scatter_(-1, allowed + 1, True)
                scores.masked_fill_(~table[..., 1:].repeat_interleave(c.candidate_block_size, dim=-1)[..., :nk],
                                    -torch.inf)
            # Appending masked future columns must not alter a historical
            # key choice at a tied BF16 cutoff. Keep chronological KV order.
            best = causal_topk(scores, count, arange)
            valid = best.masked_fill(best < 0, nk).sort(dim=-1).values
            parts.append(valid.masked_fill(valid == nk, -1).int())
        if candidates:
            state["candidate_blocks"] = torch.cat(candidates, dim=1)
        return torch.cat(parts, dim=1)


def _window_kv(slot, kv, window, start):
    """Seed the chronological SWA ring, then overwrite one slot per step."""
    if start:
        ring = slot["window_kv"]
        ring[:, start % window].copy_(kv[:, 0].detach())
        return ring
    # Prefill attention uses every prompt row, but retain only its last window.
    ring = slot["window_kv"] = kv.new_empty(kv.size(0), window, kv.size(2))
    count = min(kv.size(1), window)
    first = (kv.size(1) - count) % window
    split = min(window - first, count)
    tail = kv[:, -count:].detach()
    ring[:, first:first + split].copy_(tail[:, :split])
    if split < count:
        ring[:, :count - split].copy_(tail[:, split:])
    return kv


def _sparse_attend(q, kv, subset, sink, window, *, start=0, compressed=None):
    """Joint normalizer for window, selected compressed positions and the zero-valued sink."""
    batch, seq, heads, width = q.shape
    window = min(window, start + seq)
    span = torch.arange(window, device=q.device)
    batch_idx = torch.arange(batch, device=q.device)[:, None, None]
    sink = sink.float().view(1, 1, heads, 1)
    out = []
    for lo in range(0, seq, 64):
        hi = min(lo + 64, seq)
        position = torch.arange(start + lo, start + hi, device=q.device)
        ids = (position[:, None] - (window - 1) + span).expand(batch, -1, -1)
        if start:
            # Single-token decode sees just the occupied part of the ring,
            # in exactly the chronological order of the full-prefix oracle.
            ids = ids.remainder(kv.shape[1])
        if subset is not None and compressed is None:
            extra = subset[:, lo:hi]
            ids = torch.cat((ids, torch.where(extra < 0, -1, extra + seq)), -1)
        block = kv[batch_idx, ids.clamp_min(0)]
        if compressed is not None and subset.size(-1):
            # Never concatenate the full compressed prefix to a decode ring.
            extra = subset[:, lo:hi].long()
            block = torch.cat((block, compressed[batch_idx, extra.clamp_min(0)]), 2)
            ids = torch.cat((ids, extra), -1)
        block = block.float()
        logits = (q[:, lo:hi].float() @ block.transpose(-1, -2)) * (width ** -0.5)
        logits.masked_fill_(ids.unsqueeze(-2) < 0, -torch.inf)
        scores = torch.cat((logits, sink.expand(batch, hi - lo, -1, -1)), -1)
        out.append((scores.softmax(-1)[..., :-1] @ block).to(q.dtype))
    return torch.cat(out, dim=1)


class _Attention(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.idx, self.config = i, c
        self.ratio = c.compress_ratios[i]
        self.sliding_window = c.sliding_window
        dim = c.num_attention_heads * c.head_dim
        self.q_a_proj = nn.Linear(c.hidden_size, c.q_lora_rank, bias=False)
        self.q_a_norm = _Norm(c.q_lora_rank, c.rms_norm_eps)
        self.q_b_proj = nn.Linear(c.q_lora_rank, dim, bias=False)
        self.kv_proj = nn.Linear(c.hidden_size, c.head_dim, bias=False)
        self.kv_norm = _Norm(c.head_dim, c.rms_norm_eps)
        self.sinks = nn.Parameter(torch.zeros(c.num_attention_heads, dtype=torch.float32))
        self.o_a_proj = _GroupedLinear(dim // c.o_groups, c.o_groups * c.o_lora_rank, bias=False)
        self.o_b_proj = nn.Linear(c.o_groups * c.o_lora_rank, c.hidden_size, bias=False)
        if i in c.kv_source_layer_ids:
            self.compressor = _Compressor(c, self.ratio)
        if i in c.index_source_layer_ids:
            self.indexer = _Indexer(c, i)

    def forward(self, x, state, *, slot=None, start=0):
        c, r = self.config, self.ratio
        seq = x.size(1)
        angles = _angles(c, seq, bool(r), x.device, start)
        qr = self.q_a_norm(self.q_a_proj(x))
        q = _rotate(self.q_b_proj(qr).unflatten(-1, (c.num_attention_heads, c.head_dim)), angles)
        kv = _rotate(self.kv_norm(self.kv_proj(x)), angles)
        if slot is not None:
            kv = _window_kv(slot, kv, c.sliding_window, start)
        selected = compressed = None
        if r:
            if hasattr(self, "compressor"):
                latent = self.compressor(x, slot=slot)
                if latent.size(1):
                    # A pooled row uses the position of its first token. A
                    # just-completed pair therefore rotates at start-1.
                    theta = (_angles(c, 1, True, x.device, start - start % r) if start % r else
                             tuple(a[:seq - seq % r:r] for a in angles))
                    k = self.indexer.k_norm(self.indexer.wk(latent))
                    state["index_key"] = _rotate(k, theta)
                    state["compressed_kv"] = _rotate(latent, theta)
                else:
                    state["compressed_kv"] = x.new_empty((x.size(0), 0, c.head_dim))
                    state["index_key"] = x.new_empty((x.size(0), 0, c.index_head_dim))
                if slot is not None:
                    for key in ("compressed_kv", "index_key"):
                        state[key] = append_tokens(slot, key, state[key], dim=1)
            if hasattr(self, "indexer"):
                state["index_ids"] = self.indexer(x, qr, angles, state, start=start)
            selected = state["index_ids"]
            if slot is None:
                kv = torch.cat((kv, state["compressed_kv"]), 1)
            else:
                compressed = state["compressed_kv"]
        output = _sparse_attend(q, kv, selected, self.sinks, c.sliding_window,
                                start=start, compressed=compressed)
        context = _rotate(output, angles, inverse=True)
        grouped = context.view(x.size(0), seq, c.o_groups, -1)
        reduced = self.o_a_proj(grouped)
        return self.o_b_proj(reduced.flatten(-2))


class _HyperConnection(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        n = (2 + c.hc_mult) * c.hc_mult
        self.fn = nn.Parameter(torch.zeros(n, c.hidden_size * c.hc_mult, dtype=torch.float32))
        self.base = nn.Parameter(torch.zeros(n, dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones(3, dtype=torch.float32))

    def forward(self, hidden):
        c = self.config
        n, eps = c.hc_mult, c.hc_eps
        flat = hidden.flatten(2).float()
        logits = F.linear(flat, self.fn.float()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.rms_norm_eps)
        sizes = (n, n, n * n)
        fields = [part * scale + bias for part, scale, bias in
                  zip(logits.split(sizes, -1), self.scale.float().unbind(), self.base.float().split(sizes))]
        pre, post = fields[0].sigmoid() + eps, 2 * fields[1].sigmoid()
        matrix = fields[2].unflatten(-1, (n, n)).softmax(-1) + eps
        for iteration in range(c.hc_sinkhorn_iters):
            if iteration:
                matrix = matrix / (matrix.sum(-1, keepdim=True) + eps)
            matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
        return pre, post, matrix


def _mix(h, pre):
    return (h.float() * pre.unsqueeze(-1)).sum(2).to(h.dtype)


def _residual(h, update, post, comb):
    value = comb.transpose(-2, -1) @ h.float()
    return (value + post.unsqueeze(-1) * update.unsqueeze(-2)).to(h.dtype)


class _Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.weight = nn.Parameter(torch.zeros(c.n_routed_experts, c.hidden_size))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(c.n_routed_experts, dtype=torch.float32))

    def forward(self, x):
        c = self.config
        score = F.softplus(F.linear(x.float(), self.weight.float()) / getattr(c, "gate_temp", 1.)).sqrt()
        ids = (score + self.e_score_correction_bias.float()).topk(c.num_experts_per_tok).indices
        p = score.gather(-1, ids)
        if c.norm_topk_prob and p.size(-1) > 1:
            p = p / (p.sum(-1, keepdim=True) + 1e-20)
        return p * c.routed_scaling_factor, ids


def _swiglu(g, u, limit, route=None):
    gate, up = g.float(), u.float()
    if limit > 0:
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    value = F.silu(gate) * up
    if route is not None:
        value *= route.unsqueeze(-1)
    return value.to(g.dtype)


class _Expert(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.limit = c.swiglu_limit
        self.gate_proj = nn.Linear(c.hidden_size, c.moe_intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.moe_intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.moe_intermediate_size, c.hidden_size, bias=False)

    def forward(self, x, route=None):
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x), self.limit, route))


class _MoE(nn.Module):
    def __init__(self, c, i, store):
        super().__init__()
        self.config, self.idx, self.store = c, i, store
        self.gate = _Gate(c)
        self.shared_experts = _Expert(c)
        self.activation_qdq = None
        if store is None:
            self.routed = nn.ModuleList(_Expert(c) for _ in range(c.n_routed_experts))

    def _stream(self, expert, x, route):
        c = self.config

        def proj(name, h, out):
            weight, scheme, key = self.store.projection(self.idx, expert, name, (out, h.size(-1)), h)
            if self.activation_qdq is not None and scheme != "FLOAT":
                h = self.activation_qdq(h, scheme, key)
            return F.linear(h, weight)

        gate = proj("gate_proj", x, c.moe_intermediate_size)
        up = proj("up_proj", x, c.moe_intermediate_size)
        return proj("down_proj", _swiglu(gate, up, c.swiglu_limit, route), c.hidden_size)

    def forward(self, x):
        h = x.flatten(0, 1)
        weights, ids = self.gate(h)
        out = torch.zeros_like(h, dtype=torch.float32)
        for expert in ids.cpu().unique(sorted=True).tolist():
            row, rank = torch.where(ids == expert)
            tokens, route = h[row], weights[row, rank]
            if self.store is None:
                result = self.routed[expert](tokens, route)
            else:
                result = self._stream(expert, tokens, route)
            out[row] += result.float()
        return (out + self.shared_experts(h)).to(h.dtype).view_as(x)


class _Context:
    """Intra-step sharing. L1/L2 also snapshot this state for layer replay."""
    def __init__(self):
        self.next_layer = 0
        self.tensors = {}

    def for_layer(self, attention, device, slot, start):
        state = {}
        overwrite = hasattr(attention, "compressor") or not attention.ratio
        for key, value in self.tensors.items():
            if overwrite and key != "pre_mix":
                continue
            if slot is not None and key in ("compressed_kv", "index_key") and value.device != device:
                # Mirror a shared source at the first consumer of each PP
                # stage. Transfer only newly completed groups on decode.
                delta = value[:, start // attention.ratio:].to(device)
                state[key] = append_tokens(slot, key, delta)
            else:
                state[key] = value.to(device)
        return state


class DeepseekV41DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx, context, store):
        super().__init__()
        self.layer_idx, self.config, self.context = layer_idx, config, context
        self.self_attn = _Attention(config, layer_idx)
        self.attn_hc = _HyperConnection(config)
        self.ffn_hc = _HyperConnection(config)
        self.input_layernorm = _Norm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = _Norm(config.hidden_size, config.rms_norm_eps)
        self.mlp = _MoE(config, layer_idx, store)
        self.engram = _Engram(config, layer_idx, store) if layer_idx in config.engram_layer_ids else None

    def snapshot_state(self):
        if self.layer_idx == 0:
            return {}
        if self.context.next_layer != self.layer_idx:
            raise ValueError(f"V4.1 missing preceding state for layer {self.layer_idx}")
        # A source overwrites the latent and all prior indices. Otherwise
        # preserve keys needed by later blocks when resuming this prefix.
        overwrite = hasattr(self.self_attn, "compressor")
        return {k: v.detach().cpu() for k, v in self.context.tensors.items()
                if not overwrite or k == "pre_mix"}

    def restore_state(self, state):
        if not isinstance(state, dict) or (self.layer_idx and "pre_mix" not in state):
            raise ValueError("V4.1 layer replay requires its cross-layer state")
        self.context.next_layer = self.layer_idx
        self.context.tensors = dict(state)

    def forward(self, hidden_states, input_ids=None, v41_state=None, *,
                context=None, slot=None, start=0, **kwargs):
        x = hidden_states
        context = self.context if context is None else context
        if x.ndim != 4 or x.shape[-2:] != (self.config.hc_mult, self.config.hidden_size):
            raise ValueError("DeepSeek-V4.1 requires [batch, seq, hc_mult, hidden_size]")
        if v41_state is not None:
            if slot is not None:
                raise ValueError("V4.1 layer replay cannot be combined with an incremental cache")
            self.restore_state(v41_state)
        if self.layer_idx == 0:
            image_id = getattr(self.config, "image_token_id", None)
            if input_ids is not None and image_id is not None and (input_ids == image_id).any():
                raise ValueError("V4.1 text decoder does not process image placeholders")
            context.tensors.clear()
            context.next_layer = 0
            pre = x.new_zeros(x.shape[:-1], dtype=torch.float32)
            pre[..., 0] = 1.
            state = {}
        else:
            if context.next_layer != self.layer_idx:
                raise ValueError(f"V4.1 missing preceding state for layer {self.layer_idx}")
            state = context.for_layer(self.self_attn, x.device, slot, start)
            pre = state.pop("pre_mix")
            if pre.shape != x.shape[:-1]:
                raise ValueError("V4.1 cross-layer state does not match the current prefix")
        if self.engram is not None:
            x = self.engram(x, input_ids, slot=slot)
        # Staggered mHC: the previous FFN supplies this attention's readout.
        # The current attention's readout is used by this FFN, one stage later.
        read, write, residual = self.attn_hc(x)
        attn = self.self_attn(self.input_layernorm(_mix(x, pre)), state, slot=slot, start=start)
        x = _residual(x, attn, write, residual)
        nxt, write, residual = self.ffn_hc(x)
        ffn = self.mlp(self.post_attention_layernorm(_mix(x, read)))
        state["pre_mix"] = nxt
        context.tensors = state
        context.next_layer = self.layer_idx + 1
        return _residual(x, ffn, write, residual)


class _Collapse(nn.Module):
    def __init__(self, context, n):
        super().__init__()
        self.context, self.n = context, n

    def forward(self, x, context=None):
        context = self.context if context is None else context
        if context.next_layer != self.n:
            raise ValueError("V4.1 logits require the final layer's pre_mix")
        return _mix(x, context.tensors["pre_mix"].to(x.device))


class DeepseekV41ForCausalLM(PreTrainedModel, PrefixGenerationMixin):
    config_class = DeepseekV41Config
    base_model_prefix = "model"

    def __init__(self, config):
        super().__init__(config)
        path = getattr(config, "_name_or_path", None)
        if not path and (config.n_routed_experts * config.moe_intermediate_size * config.hidden_size
                         * config.num_hidden_layers > 100_000_000 or
                         sum(getattr(config, "engram_num_embeddings", [])) > 1_000_000):
            raise ValueError("Set DeepSeek-V4.1 config._name_or_path for on-demand expert and Engram loading")
        store = _Store(path) if path else None
        context = _Context()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList(
            DeepseekV41DecoderLayer(config, i, context, store) for i in range(config.num_hidden_layers))
        self.model.hc_head = _Collapse(context, config.num_hidden_layers)
        self.model.norm = _Norm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = _FloatLinear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        if config.dtype is not None:
            for name, p in self.named_parameters():
                # mHC mixing, gate correction and the softmax sink are FP32.
                if any(k in name for k in (".attn_hc.", ".ffn_hc.", ".sinks", ".e_score_correction_bias")):
                    continue
                p.data = p.data.to(config.dtype)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False,
                past_key_values=None, cache=None, logits_to_keep=0, return_dict=True, **kwargs):
        if kwargs.get("pixel_values") is not None or kwargs.get("images") is not None:
            raise ValueError("V4.1 text decoder does not process images")
        cache = PrefixCache.resolve(self, input_ids, attention_mask, position_ids, use_cache, past_key_values, cache)
        start = cache.seen_tokens if cache is not None else 0
        # Do not pin the prompt's candidate indices or KV views in the
        # model's L1/L2 context between generation calls.
        context = _Context() if cache is not None else None
        x = self.model.embed_tokens(input_ids.to(self.model.embed_tokens.weight.device))
        x = x.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1)
        for block in self.model.layers:
            slot = cache.layers.setdefault(block.layer_idx, {}) if cache is not None else None
            x = block(x.to(block.input_layernorm.weight.device), input_ids=input_ids,
                      context=context, slot=slot, start=start)
        x = self.model.hc_head(x, context=context)
        x = self.model.norm(x.to(self.model.norm.weight.device))
        if isinstance(logits_to_keep, int):
            x = x[:, -logits_to_keep:]
        else:
            x = x[:, logits_to_keep.to(x.device)]
        logits = self.lm_head(x.to(self.lm_head.weight.device)).to(input_ids.device)
        if cache is not None:
            cache.seen_tokens += input_ids.size(1)
        output = cached_logits_output(logits, cache)
        return output if return_dict else output.to_tuple()
