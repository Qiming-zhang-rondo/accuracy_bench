"""Request-local incremental state for the two native text decoders.

Transformers owns token selection, stopping and the all-ones attention mask.
Each model owns its per-layer state instead of using a uniform HF DynamicCache:
a layer may need recurrence, a sliding window, or shared compressed keys.
"""
from __future__ import annotations

from weakref import ref

import torch
from transformers import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast


class PrefixGenerationMixin(GenerationMixin):
    @classmethod
    def _supports_default_dynamic_cache(cls):
        # Let the first forward allocate PrefixCache. Transformers 5 passes
        # the returned state back and slices the next input to the new token.
        return False


# Transformers renamed this field from past_key_values to cache. The generation
# loop looks for the field by name, so returning only logits breaks decoding.
_CACHE_FIELD = ("cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__
                else "past_key_values")


def cached_logits_output(logits, cache):
    return CausalLMOutputWithPast(logits=logits, **{_CACHE_FIELD: cache})


class PrefixCache:
    """One unpadded, fixed-size batch. The model never owns a reference to it."""

    is_compileable = False
    is_croppable = False

    def __init__(self):
        self.layers = {}
        self.seen_tokens = 0
        self._owner = None
        self._batch = None

    def get_seq_length(self, layer_idx=0):
        # Absolute positions keep increasing even when SWA evicts old rows.
        return self.seen_tokens

    @classmethod
    def resolve(cls, model, input_ids, attention_mask, position_ids, use_cache, past_key_values, cache):
        if past_key_values is not None:
            if cache is not None and past_key_values is not cache:
                raise ValueError("Conflicting cache and past_key_values")
            cache = past_key_values
        if input_ids is None or input_ids.ndim != 2 or not all(input_ids.shape):
            raise ValueError("Expected nonempty input_ids [batch, tokens]")
        batch, step = input_ids.shape
        if cache is not None:
            if not use_cache or not isinstance(cache, cls):
                raise ValueError("Pass the model's PrefixCache with use_cache=True")
            if cache._owner is not None and (cache._owner() is not model or cache._batch != batch):
                raise ValueError("Cache belongs to a different model or batch size")
        elif use_cache:
            cache = cls()

        start = cache.seen_tokens if cache is not None else 0
        if start and step != 1:
            raise ValueError("After prefill, pass exactly one new token per sequence")
        if attention_mask is not None:
            if (attention_mask.shape not in ((batch, start + step), (batch, step))
                    or not (attention_mask == 1).all()):
                raise ValueError("Incremental text decoders require unpadded input_ids")
        if position_ids is not None:
            if (position_ids.ndim != 2 or position_ids.shape[0] not in (1, batch)
                    or position_ids.shape[1] != step
                    or not (position_ids == torch.arange(start, start + step, device=position_ids.device)).all()):
                raise ValueError("Expected contiguous absolute position_ids starting at cache length")
        if cache is not None and cache._owner is None:
            cache._owner, cache._batch = ref(model), batch
        return cache


class _TokenBuffer:
    """Grow on the owning device. Returned views never include spare capacity."""

    def __init__(self, value, dim):
        self.dim = dim
        shape = list(value.shape)
        shape[dim] = 0
        self.data = value.new_empty(shape)
        self.length = 0

    def append(self, delta, dim):
        data = self.data
        if (self.dim != dim or data.dtype != delta.dtype or data.device != delta.device
                or data.shape[:dim] != delta.shape[:dim] or data.shape[dim+1:] != delta.shape[dim+1:]):
            raise ValueError("Token cache shape, dtype, device or sequence dimension changed")
        end = self.length + delta.shape[dim]
        if end > data.shape[dim]:
            shape = list(delta.shape)
            # Reserve a little space after prefill, then grow geometrically.
            # Never preallocate the model's potentially million-token maximum.
            shape[dim] = max(end + 16, self.length + self.length // 4)
            new = delta.new_empty(shape)
            if self.length:
                new.narrow(dim, 0, self.length).copy_(data.narrow(dim, 0, self.length))
            self.data = new
        if end > self.length:
            self.data.narrow(dim, self.length, end - self.length).copy_(delta.detach())
            self.length = end
        return self.data.narrow(dim, 0, end)


def append_tokens(state, key, delta, dim=1):
    """Append [B, S, ...] or [B, H, S, ...] on-device, including empty deltas."""
    if key not in state:
        state[key] = _TokenBuffer(delta, dim)
    return state[key].append(delta, dim)


def causal_topk(scores, keep, positions):
    """Select an unordered set of keys. Pad masked entries with -1.

    torch.topk alone can change a past query's selected set when future
    masked columns are appended. Break only ties at the cutoff by earlier
    column, without perturbing distinct scores or sorting the whole context.
    """
    if keep == scores.size(-1):
        return positions.expand_as(scores).masked_fill(scores == -torch.inf, -1)
    cutoff = scores.topk(keep, sorted=False).values.amin(-1, keepdim=True)
    priority = torch.where(scores == cutoff, -positions.float(), -torch.inf)
    priority.masked_fill_(scores > cutoff, 1.0)
    ids = priority.topk(keep, sorted=False).indices
    return ids.masked_fill(scores.gather(-1, ids) == -torch.inf, -1)
