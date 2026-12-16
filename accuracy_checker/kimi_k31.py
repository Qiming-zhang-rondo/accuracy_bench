"""Kimi-K3.1-Pro eager text decoder for accuracy checks.

The released moonshotai/Kimi-K3.1-Pro config registers AutoConfig only.
Keep its language_model.* keys. K3's KDA, AttnRes and LatentMoE surround
a NoPE, gated MLA with a per-layer learned DSA index. This is a floating
point reference, not a simulation of deployment-side cache quantization.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel

from .kimi_fla_shim import PortableFusedRMSNormGated, PortableShortConvolution
from .kimi_kda import torch_recurrent_kda
from .prefix_cache import (
    PrefixCache, PrefixGenerationMixin, append_tokens, cached_logits_output, causal_topk,
)


class _KimiK31TextConfig(PretrainedConfig):
    # A bare PretrainedConfig loses this discriminator on HF serialization.
    model_type = "kimi_linear"


class KimiK31Config(PretrainedConfig):
    model_type = "kimi_k31"
    has_no_defaults_at_init = True

    def __init__(self, text_config=None, **kwargs):
        if not isinstance(text_config, dict):
            raise ValueError("Kimi K3.1 requires nested text_config")
        c = _KimiK31TextConfig(**text_config)
        linear = getattr(c, "linear_attn_config", None)
        dsa = getattr(c, "dsa_config", None)
        if not isinstance(linear, dict) or not isinstance(dsa, dict):
            raise ValueError("Kimi K3.1 needs both linear_attn_config and dsa_config")
        kda = linear.get("kda_layers", [])
        sparse = dsa.get("dsa_layers", [])
        if (not kda or not sparse or sorted(kda + sparse) != list(range(1, c.num_hidden_layers + 1))
                or sorted(linear.get("full_attn_layers", sparse)) != sorted(sparse)):
            raise ValueError("Kimi K3.1 requires complementary one-based KDA / DSA layer schedules")
        if (not c.mla_use_nope or not c.mla_use_output_gate
                or c.num_attention_heads != c.num_key_value_heads
                or not linear.get("use_full_rank_gate") or dsa.get("index_rope_dim", 0)
                or dsa.get("index_k_norm_type", "layernorm") != "layernorm"
                or dsa.get("index_topk_freq", 1) != 1 or not c.q_lora_rank
                or dsa["index_topk"] < 1 or not 0 < c.attn_res_block_size
                or not -5 <= linear.get("gate_lower_bound", 0) < 0):
            raise ValueError("Unsupported Kimi K3.1 variant: expected AttnRes, full-rank KDA and gated NoPE DSA")
        if (c.hidden_act != "situ" or not c.latent_moe_use_norm
                or c.moe_router_activation_func != "sigmoid" or c.num_expert_group != 1
                or c.topk_method != "noaux_tc" or not 0 < c.num_experts_per_token <= c.num_experts
                or c.num_shared_experts < 1 or c.moe_layer_freq < 1
                or getattr(c, "num_nextn_predict_layers", 0) or getattr(c, "tie_word_embeddings", False)):
            raise ValueError("Unsupported Kimi K3.1 variant: expected Stable LatentMoE, SiTU and untied text head")
        kwargs.pop("model_type", None)
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)
        self.text_config = c
        self.num_hidden_layers = c.num_hidden_layers
        self.hidden_size = c.hidden_size
        self.vocab_size = c.vocab_size
        self.use_cache = c.use_cache = True
        for key in ("eos_token_id", "bos_token_id", "pad_token_id"):
            setattr(self, key, kwargs.get(key, getattr(c, key, None)))


def _linear(n, m, dtype):
    return nn.Linear(n, m, bias=False, dtype=dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x):
        t = x.float()
        return (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


def _mix(prefix, history, projection, norm):
    # Each token attends to its *own* completed block sums plus the current
    # partial sum. Only the score reads normalized states, values stay raw.
    if not history.shape[1]:
        return prefix
    values = torch.cat((history, prefix.flatten(0, 1).unsqueeze(1)), 1).float()
    key = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + norm.eps)
    scores = (key * (norm.weight.float() * projection.weight.float())).sum(-1)
    return (scores.softmax(1).unsqueeze(1) @ values).reshape_as(prefix).to(prefix.dtype)


class _DeltaAttention(nn.Module):
    def __init__(self, c, dtype):
        super().__init__()
        spec = c.linear_attn_config
        self.head_dim = spec["head_dim"]
        self.num_heads = spec["num_heads"]
        self.bound = spec["gate_lower_bound"]
        size = self.num_heads * self.head_dim
        for name in ("q", "k", "v"):
            setattr(self, name + "_proj", _linear(c.hidden_size, size, dtype))
            setattr(self, name + "_conv1d", PortableShortConvolution(
                size, spec["short_conv_kernel_size"], dtype=torch.float32))
        self.f_a_proj = _linear(c.hidden_size, self.head_dim, dtype)
        self.f_b_proj = _linear(self.head_dim, size, dtype)
        self.g_proj = _linear(c.hidden_size, size, dtype)
        self.b_proj = _linear(c.hidden_size, self.num_heads, dtype)
        # Released K3.1 pads the 96 decay rates to 128. They are per head,
        # never 128 per-channel rates broadcast over the 96 heads.
        count = 128 if self.num_heads == 96 else self.num_heads
        self.A_log = nn.Parameter(torch.zeros(count, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(size, dtype=torch.float32))
        self.o_norm = PortableFusedRMSNormGated(
            self.head_dim, eps=c.rms_norm_eps, activation="sigmoid", dtype=torch.float32)
        self.o_proj = _linear(size, c.hidden_size, dtype)

    def forward(self, x, state=None):
        shape = (*x.shape[:2], self.num_heads, self.head_dim)

        def project(proj, conv, name):
            value, tail = conv(
                proj(x).to(conv.weight.dtype), cache=None if state is None else state.get(name),
                output_final_state=state is not None,
            )
            if state is not None:
                state[name] = tail.detach()
            return value.to(x.dtype).reshape(shape)

        if self.A_log.numel() not in (self.num_heads, 128 if self.num_heads == 96 else self.num_heads):
            raise ValueError("Kimi K3.1 KDA requires one decay rate per head (optional 96→128 padding)")
        q = project(self.q_proj, self.q_conv1d, "q_conv")
        k = project(self.k_proj, self.k_conv1d, "k_conv")
        v = project(self.v_proj, self.v_conv1d, "v_conv")
        out, recurrent = torch_recurrent_kda(
            q, k, v, self.f_b_proj(self.f_a_proj(x)).reshape(shape), self.b_proj(x).float(),
            initial_state=None if state is None else state.get("recurrent"),
            output_final_state=state is not None,
            A_log=self.A_log[:self.num_heads], dt_bias=self.dt_bias,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=self.bound,
        )
        if state is not None:
            # The eager recurrence accumulates in FP32, even for BF16 models.
            state["recurrent"] = recurrent.detach()
        return self.o_proj(self.o_norm(out, self.g_proj(x).reshape(shape)).flatten(-2))


class _Indexer(nn.Module):
    """Weighted ReLU index scores. Never build a [T, heads, T] tensor."""
    query_block = 64
    key_block = 2048

    def __init__(self, c, dtype):
        super().__init__()
        dsa = c.dsa_config
        self.num_heads = dsa["index_num_heads"]
        self.head_dim = dsa["index_head_dim"]
        self.topk = dsa["index_topk"]
        self.wq_b = _linear(c.q_lora_rank, self.num_heads * self.head_dim, dtype)
        self.wk = _linear(c.hidden_size, self.head_dim, dtype)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=c.rms_norm_eps, dtype=dtype)
        self.weights_proj = _linear(c.hidden_size, self.num_heads, dtype)

    def forward(self, x, q_latent, state=None):
        batch, length = x.shape[:2]
        queries = self.wq_b(q_latent).reshape(batch, length, self.num_heads, self.head_dim)
        keys = self.k_norm(self.wk(x))
        if state is not None:
            keys = append_tokens(state, "index_key", keys, dim=1)
        prefix = keys.shape[1] - length
        weights = self.weights_proj(x).float() * ((self.head_dim * self.num_heads) ** -0.5)
        keep = min(self.topk, keys.shape[1])
        pos = torch.arange(keys.shape[1], device=x.device)
        if length == 1 and keep == keys.shape[1]:
            # Until the prefix exceeds top-k the new token sees every key.
            return pos.expand(batch, 1, -1)
        selected = []
        for start in range(0, length, self.query_block):
            stop = min(length, start + self.query_block)
            limit = prefix + stop
            q = queries[:, start:stop].float().flatten(1, 2)
            w = weights[:, start:stop, :, None]
            chunks = []
            for offset in range(0, limit, self.key_block):
                end = min(limit, offset + self.key_block)
                dots = q @ keys[:, offset:end].float().transpose(1, 2)
                scores = (dots.view(*w.shape[:3], -1).relu_() * w).sum(2)
                chunks.append(scores)
            scores = torch.cat(chunks, -1)
            if length > 1:
                scores.masked_fill_(pos[:limit] > pos[prefix + start:limit, None], -torch.inf)
            ids = causal_topk(scores, min(keep, limit), pos[:limit])
            selected.append(F.pad(ids, (0, keep - ids.size(-1)), value=-1))
        return torch.cat(selected, dim=1)


class _GatedDSA(nn.Module):
    """NoPE MLA. The shared key tail is concatenated without rotary encoding."""
    query_block = 64

    def __init__(self, c, dtype):
        super().__init__()
        self.heads = c.num_attention_heads
        self.nope = c.qk_nope_head_dim
        self.tail = c.qk_rope_head_dim
        self.value_dim = c.v_head_dim
        self.rank = c.kv_lora_rank
        self.indexer = _Indexer(c, dtype)
        self.q_a_proj = _linear(c.hidden_size, c.q_lora_rank, dtype)
        self.q_a_layernorm = _RMSNorm(c.q_lora_rank, c.rms_norm_eps, dtype)
        self.q_b_proj = _linear(c.q_lora_rank, self.heads * (self.nope + self.tail), dtype)
        self.kv_a_proj_with_mqa = _linear(c.hidden_size, self.rank + self.tail, dtype)
        self.kv_a_layernorm = _RMSNorm(self.rank, c.rms_norm_eps, dtype)
        self.kv_b_proj = _linear(self.rank, self.heads * (self.nope + self.value_dim), dtype)
        self.g_proj = _linear(c.hidden_size, self.heads * self.value_dim, dtype)
        self.o_proj = _linear(self.heads * self.value_dim, c.hidden_size, dtype)

    def forward(self, x, state=None):
        b, t = x.shape[:2]
        q_latent = self.q_a_layernorm(self.q_a_proj(x))
        ids = self.indexer(x, q_latent, state=state)
        q = self.q_b_proj(q_latent).view(b, t, self.heads, -1).transpose(1, 2)
        latent, tail = self.kv_a_proj_with_mqa(x).split([self.rank, self.tail], -1)
        kv = self.kv_b_proj(self.kv_a_layernorm(latent)).view(b, t, self.heads, -1)
        k, v = kv.split([self.nope, self.value_dim], -1)
        k = torch.cat((k, tail.unsqueeze(2).expand(-1, -1, self.heads, -1)), -1).transpose(1, 2)
        v = v.transpose(1, 2)
        if state is not None:
            # Cache projected K/V in model dtype. Re-projecting the latent
            # prefix or absorbing kv_b_proj would change the reference path.
            # Store adjacent B,H dimensions so batched matmul can flatten
            # them without re-packing the history on every decode step.
            k = append_tokens(state, "key", k, dim=2)
            v = append_tokens(state, "value", v, dim=2)
        prefix = k.shape[2] - t
        chunks = []
        for start in range(0, t, self.query_block):
            stop = min(start + self.query_block, t)
            limit = prefix + stop
            targets = ids[:, start:stop]
            # Map -1 to an extra, discarded column so padding never selects key 0.
            allow = torch.zeros((b, stop - start, limit + 1), device=x.device, dtype=torch.bool)
            allow.scatter_(2, targets.masked_fill(targets < 0, limit), True)
            scores = q[:, :, start:stop] @ k[:, :, :limit].transpose(2, 3)
            scores = scores.float().mul_(q.size(-1) ** -0.5)
            scores.masked_fill_(~allow[:, None, :, :limit], -torch.inf)
            chunks.append(scores.softmax(-1).to(v.dtype) @ v[:, :, :limit])
        out = torch.cat(chunks, 2).transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(out * self.g_proj(x).sigmoid())


class _SiTU(nn.Module):
    def __init__(self, c, dtype, *, expert=False, shared=False):
        super().__init__()
        self.expert = expert
        self.beta = float(c.activation_situ_beta)
        self.linear_beta = float(c.activation_situ_linear_beta)
        if expert:
            self.w1 = _linear(c.routed_expert_hidden_size, c.moe_intermediate_size, dtype)
            self.w3 = _linear(c.routed_expert_hidden_size, c.moe_intermediate_size, dtype)
            self.w2 = _linear(c.moe_intermediate_size, c.routed_expert_hidden_size, dtype)
        else:
            size = c.moe_intermediate_size * c.num_shared_experts if shared else c.intermediate_size
            self.gate_proj = _linear(c.hidden_size, size, dtype)
            self.up_proj = _linear(c.hidden_size, size, dtype)
            self.down_proj = _linear(size, c.hidden_size, dtype)

    def forward(self, x):
        gate, up, down = ((self.w1, self.w3, self.w2) if self.expert
                          else (self.gate_proj, self.up_proj, self.down_proj))
        g = gate(x).float()
        a = self.beta * (g / self.beta).tanh() * g.sigmoid()
        b = self.linear_beta * (up(x).float() / self.linear_beta).tanh()
        return down((a * b).to(x.dtype))


class _Gate(nn.Module):
    def __init__(self, c, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.num_experts, c.hidden_size, dtype=dtype))
        nn.init.normal_(self.weight, std=0.02)
        self.e_score_correction_bias = nn.Parameter(torch.zeros(c.num_experts, dtype=torch.float32))
        self.top_k = c.num_experts_per_token
        self.scale = c.routed_scaling_factor
        self.renormalize = c.moe_renormalize

    def forward(self, x):
        score = F.linear(x.reshape(-1, x.size(-1)).float(), self.weight.float()).sigmoid()
        ids = (score + self.e_score_correction_bias.float()).topk(self.top_k, sorted=False).indices
        weights = score.gather(1, ids)
        if self.renormalize and self.top_k > 1:
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-20)
        return ids, weights * self.scale


class _LatentMoE(nn.Module):
    def __init__(self, c, dtype, streaming):
        super().__init__()
        self.config = c
        self.top_k = c.num_experts_per_token
        self.num_experts = c.num_experts
        self.gate = _Gate(c, dtype)
        self.routed_expert_down_proj = _linear(c.hidden_size, c.routed_expert_hidden_size, dtype)
        self.routed_expert_norm = _RMSNorm(c.routed_expert_hidden_size, c.rms_norm_eps, dtype)
        self.routed_expert_up_proj = _linear(c.routed_expert_hidden_size, c.hidden_size, dtype)
        self.shared_experts = _SiTU(c, dtype, shared=True)
        self.streaming = streaming
        self.experts = (nn.ModuleList([nn.Identity()]) if streaming else
                        nn.ModuleList(_SiTU(c, dtype, expert=True) for _ in range(self.num_experts)))

    def forward(self, x):
        if self.streaming:
            raise RuntimeError("Kimi K3.1 routed experts require the streaming forward hook")
        ids, weights = self.gate(x)
        latent = self.routed_expert_down_proj(x).flatten(0, 1)
        combined = torch.zeros_like(latent, dtype=torch.float32)
        for expert in ids.unique().tolist():
            rows, slots = torch.where(ids == expert)
            result = self.experts[expert](latent[rows])
            combined.index_add_(0, rows, result.float() * weights[rows, slots, None])
        routed = self.routed_expert_up_proj(self.routed_expert_norm(combined.to(x.dtype)))
        return self.shared_experts(x) + routed.reshape_as(x)


class KimiK31DecoderLayer(nn.Module):
    use_attn_residuals = True

    def __init__(self, c, layer_idx, dtype, streaming_experts):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_res_block_size = c.attn_res_block_size
        self.is_linear_attn = layer_idx + 1 in c.linear_attn_config["kda_layers"]
        self.self_attn = _DeltaAttention(c, dtype) if self.is_linear_attn else _GatedDSA(c, dtype)
        if layer_idx >= c.first_k_dense_replace and layer_idx % c.moe_layer_freq == 0:
            self.block_sparse_moe = _LatentMoE(c, dtype, streaming_experts)
        else:
            self.mlp = _SiTU(c, dtype)
        self.input_layernorm = _RMSNorm(c.hidden_size, c.rms_norm_eps, dtype)
        self.post_attention_layernorm = _RMSNorm(c.hidden_size, c.rms_norm_eps, dtype)
        self.self_attention_res_norm = _RMSNorm(c.hidden_size, c.rms_norm_eps, dtype)
        self.self_attention_res_proj = _linear(c.hidden_size, 1, dtype)
        self.mlp_res_norm = _RMSNorm(c.hidden_size, c.rms_norm_eps, dtype)
        self.mlp_res_proj = _linear(c.hidden_size, 1, dtype)

    def forward(self, hidden_states, block_residual=None, position_ids=None, cache_state=None, **kwargs):
        x = hidden_states
        b, length, width = x.shape
        expected = (self.layer_idx + self.attn_res_block_size - 1) // self.attn_res_block_size
        if block_residual is None and expected == 0:
            block_residual = x.new_empty((b * length, 0, width))
        if block_residual is None or block_residual.shape != (b * length, expected, width):
            raise ValueError(f"Kimi K3.1 layer {self.layer_idx} needs {expected} previous AttnRes blocks")
        history = block_residual.to(x.device)
        mix = _mix(x, history, self.self_attention_res_proj, self.self_attention_res_norm)
        out = self.self_attn(self.input_layernorm(mix), state=cache_state)
        if self.layer_idx % self.attn_res_block_size == 0:
            # Store the incoming *raw* partial sum. This layer starts a new block.
            history = torch.cat((history, x.reshape(b * length, 1, width)), 1)
        else:
            out = x + out
        mix = _mix(out, history, self.mlp_res_proj, self.mlp_res_norm)
        mlp = self.mlp if hasattr(self, "mlp") else self.block_sparse_moe
        return out + mlp(self.post_attention_layernorm(mix)), history


class _Backbone(nn.Module):
    def __init__(self, c, dtype, streaming_experts):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(KimiK31DecoderLayer(c, i, dtype, streaming_experts)
                                    for i in range(c.num_hidden_layers))
        self.output_attn_res_norm = _RMSNorm(c.hidden_size, c.rms_norm_eps, dtype)
        self.output_attn_res_proj = _linear(c.hidden_size, 1, dtype)
        self.norm = _RMSNorm(c.hidden_size, c.rms_norm_eps, dtype)

    def merge_output(self, hidden_states, block_residual):
        if block_residual is None:
            raise ValueError("Kimi K3.1 final projection requires AttnRes history")
        device = self.output_attn_res_proj.weight.device
        return _mix(hidden_states.to(device), block_residual.to(device),
                    self.output_attn_res_proj, self.output_attn_res_norm)

    def forward(self, input_ids, cache=None):
        h = self.embed_tokens(input_ids.to(self.embed_tokens.weight.device))
        # AttnRes mixes layers for each token independently. Only the current
        # chunk's partial sums cross PP boundaries, never earlier token rows.
        blocks = None
        for layer in self.layers:
            state = cache.layers.setdefault(layer.layer_idx, {}) if cache is not None else None
            h, blocks = layer(h.to(layer.input_layernorm.weight.device), block_residual=blocks,
                              cache_state=state)
        return self.norm(self.merge_output(h, blocks).to(self.norm.weight.device))


class KimiK31ForConditionalGeneration(PreTrainedModel, PrefixGenerationMixin):
    """Text replay with per-request KDA recurrence and floating-point DSA K/V."""
    config_class = KimiK31Config
    base_model_prefix = "language_model"

    def __init__(self, config, streaming_experts=False, dtype=torch.float32):
        super().__init__(config)
        c = config.text_config
        self.language_model = nn.Module()
        self.language_model.config = c
        self.language_model.model = _Backbone(c, dtype, streaming_experts)
        self.language_model.lm_head = _linear(c.hidden_size, c.vocab_size, dtype)
        self._acc_bench_lazy_meta = streaming_experts
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.model.embed_tokens

    def get_output_embeddings(self):
        return self.language_model.lm_head

    def forward(self, input_ids, attention_mask=None, position_ids=None,
                use_cache=False, cache=None, past_key_values=None,
                logits_to_keep=0, return_dict=True, **kwargs):
        if any(kwargs.get(k) is not None for k in ("pixel_values", "videos", "media", "inputs_embeds")):
            raise NotImplementedError("Kimi K3.1 accuracy checks accept text token IDs only")
        cache = PrefixCache.resolve(self, input_ids, attention_mask, position_ids,
                                    use_cache, past_key_values, cache)
        hidden = self.language_model.model(input_ids, cache=cache)
        selected = hidden[:, -logits_to_keep:] if isinstance(logits_to_keep, int) else hidden[:, logits_to_keep]
        head = self.language_model.lm_head
        logits = head(selected.to(head.weight.device)).float().to(input_ids.device)
        if cache is not None:
            cache.seen_tokens += input_ids.shape[1]
        result = cached_logits_output(logits, cache)
        return result if return_dict else result.to_tuple()
