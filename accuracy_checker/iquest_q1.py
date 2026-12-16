"""IQuest-Q1 main decoder in eager PyTorch.

The published checkpoint has neither a Transformers auto_map nor modeling
code. Equations and parameter names follow IQuestLab/vllm-iquest-q1
(cf13cab), including the different residual connection after layer zero.
"""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    DynamicCache,
    GenerationMixin,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.modeling_outputs import CausalLMOutputWithPast


class IQuestQ1Config(PretrainedConfig):
    model_type = "iquest_q1"

    def __init__(self, **kwargs):
        defaults = {
            "vocab_size": 160000,
            "hidden_size": 3072,
            "head_dim": 128,
            "rotary_dim": 32,
            "intermediate_size": 1536,
            "dense_intermediate_size": 12288,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "num_hidden_layers": 88,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "mlp_only_layers": [0],
            "max_position_embeddings": 524288,
            "sliding_window": 4096,
            "first_layers_types": ["full_attention"],
            "last_layers_types": ["full_attention"] * 3,
            "hybrid_layers_types_block": ["full_attention"] + ["sliding_attention"] * 3,
            "num_hybrid_layers_block": 21,
            "use_hybrid_layers": True,
            "rope_theta": 1000000.0,
            "swa_rope_theta": 10000.0,
            "no_rope_layers": [],
            "enable_sink_attention": True,
            "softmax_scale": None,
            "rms_norm_eps": 1e-6,
            "first_layer_ffn_out_scale": 1.0,
            "first_layer_attn_out_scale": 1.0,
            "ffn_out_scale": 0.53881590608,
            "attn_out_scale": 1.0,
            "enable_lm_head_fp32": True,
            "use_cache": True,
            "tie_word_embeddings": False,
        }
        defaults.update(kwargs)
        # These scalar fields are used directly; some HF versions translate
        # rope_theta to a nested dict in PretrainedConfig.
        rope_theta = defaults["rope_theta"]
        super().__init__(**defaults)
        self.rope_theta = rope_theta
        self.use_cache = defaults["use_cache"]
        for key in ("eos_token_id", "bos_token_id", "pad_token_id"):
            if key in defaults:
                setattr(self, key, defaults[key])
        self.layer_types = (
            self.first_layers_types
            + self.hybrid_layers_types_block * self.num_hybrid_layers_block
            + self.last_layers_types
            if self.use_hybrid_layers
            else ["full_attention"] * self.num_hidden_layers
        )
        if len(self.layer_types) != self.num_hidden_layers or not set(self.layer_types) <= {
            "full_attention",
            "sliding_attention",
        }:
            raise ValueError("Invalid IQuest-Q1 full/sliding layer schedule")
        if not getattr(self, "use_sliding_window", True):
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        if "sliding_attention" in self.layer_types and (not self.sliding_window or self.sliding_window <= 0):
            raise ValueError("IQuest-Q1 sliding attention requires a positive sliding_window")
        if (
            self.num_attention_heads % self.num_key_value_heads
            or self.rotary_dim % 2
            or not 0 < self.rotary_dim <= self.head_dim
            or not 0 < self.num_experts_per_tok <= self.num_experts
        ):
            raise ValueError("Invalid IQuest-Q1 head dimensions or expert configuration")
        if (
            getattr(self, "num_mtp_layers", 0)
            or getattr(self, "shared_kv_num_layers", 0)
            or getattr(self, "use_over_encoding", False)
            or getattr(self, "attention_bias", False)
            or getattr(self, "logit_scale", 1.0) != 1.0
            or getattr(self, "embed_scale", 1.0) != 1.0
            or getattr(self, "hidden_act", "silu") != "silu"
            or getattr(self, "moe_router_dtype", "fp32") not in ("fp32", "float32")
        ):
            raise ValueError("Unsupported IQuest-Q1 configuration; expected the released main decoder")
        # Ref and exported quant configs can spell the same router dtype differently.
        self.moe_router_dtype = "fp32"


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (value * self.weight).to(x.dtype)


class FP32Linear(nn.Linear):
    def forward(self, x):
        return F.linear(x.float(), self.weight.float())


class IQuestQ1Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        h, d = config.hidden_size, config.head_dim
        self.q_proj = nn.Linear(h, self.num_heads * d, bias=False)
        self.k_proj = nn.Linear(h, self.kv_heads * d, bias=False)
        self.v_proj = nn.Linear(h, self.kv_heads * d, bias=False)
        self.o_proj = nn.Linear(self.num_heads * d, h, bias=False)
        self.q_norm = RMSNorm(d, config.rms_norm_eps)
        self.k_norm = RMSNorm(d, config.rms_norm_eps)
        self.window = (
            config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
        )
        self.theta = config.swa_rope_theta if self.window else config.rope_theta
        self.rotary_dim = 0 if layer_idx in config.no_rope_layers else config.rotary_dim
        self.scale = d**-0.5 if config.softmax_scale is None else config.softmax_scale
        self.sink_k = (
            nn.Parameter(torch.zeros(self.kv_heads, d)) if config.enable_sink_attention else None
        )

    def _rope(self, x, cos, sin):
        a, b = x[..., : self.rotary_dim].chunk(2, -1)
        rotated = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        return torch.cat((rotated, x[..., self.rotary_dim :]), dim=-1)

    def forward(self, hidden_states, position_ids, attention_mask=None, past_key_values=None):
        b, n, _ = hidden_states.shape

        def split_heads(x):
            return x.reshape(b, n, -1, self.head_dim).transpose(1, 2)

        q = self.q_norm(split_heads(self.q_proj(hidden_states)))
        k = self.k_norm(split_heads(self.k_proj(hidden_states)))
        v = split_heads(self.v_proj(hidden_states))
        if self.rotary_dim:
            frequency = self.theta ** (
                -torch.arange(0, self.rotary_dim, 2, device=q.device).float() / self.rotary_dim
            )
            angle = position_ids[:, None, :, None].float() * frequency
            cos, sin = angle.cos().to(q.dtype), angle.sin().to(q.dtype)
            q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        group = self.num_heads // self.kv_heads
        sink = self.sink_k.repeat_interleave(group, dim=0) if self.sink_k is not None else None
        keys = k.size(2)
        # Bound the temporary QxK score tensor, including very long full-attention layers.
        query_tile = max(1, min(n, 4_194_304 // (b * self.num_heads * min(keys, self.window or keys))))
        outputs = []
        for start in range(0, n, query_tile):
            end = min(n, start + query_tile)
            qpos = torch.arange(keys - n + start, keys - n + end, device=q.device)
            lo = max(0, keys - n + start + 1 - self.window) if self.window else 0
            hi = keys - n + end
            kpos = torch.arange(lo, hi, device=q.device)
            visible = kpos <= qpos[:, None]
            if self.window:
                visible = visible & (kpos > qpos[:, None] - self.window)
            qt = q[:, :, start:end].float()
            # Group adjacent Q heads in the matrix rows; each KV head remains
            # a single copy even for full-attention layers.
            qgroup = qt.reshape(b, self.kv_heads, group * (end - start), self.head_dim)
            scores = qgroup @ k[:, :, lo:hi].float().transpose(-1, -2)
            scores = scores.reshape(b, self.num_heads, end - start, hi - lo) * self.scale
            scores.masked_fill_(~visible, float("-inf"))
            if attention_mask is not None:
                offset = attention_mask.shape[-1] - keys
                if attention_mask.ndim == 2:
                    scores.masked_fill_(
                        ~attention_mask[:, None, None, offset + lo : offset + hi].bool(), float("-inf")
                    )
                elif attention_mask.ndim == 4:
                    mask = attention_mask[:, :, start:end, offset + lo : offset + hi]
                    scores = (
                        scores.masked_fill(~mask, float("-inf"))
                        if mask.dtype == torch.bool
                        else scores + mask
                    )
                else:
                    raise ValueError("IQuest-Q1 expects a 2D padding or 4D attention mask")
            if sink is not None:
                sink_score = (qt * sink[None, :, None, :]).sum(-1, keepdim=True) * self.scale
                scores = torch.cat((scores, sink_score), dim=-1)
            if sink is None:
                # Empty rows can occur in left padding. Preserve genuine
                # NaNs/Infs so diagnostics can still identify corrupt inputs.
                empty = scores.isneginf().all(dim=-1, keepdim=True)
                scores = scores.masked_fill(empty, 0)
            probs = scores.softmax(-1)[..., : hi - lo].to(v.dtype)
            if sink is None:
                probs = probs.masked_fill(empty, 0)
            probs = probs.reshape(b, self.kv_heads, group * (end - start), hi - lo)
            attended = probs @ v[:, :, lo:hi]
            outputs.append(attended.reshape(b, self.num_heads, end - start, self.head_dim))
        result = torch.cat(outputs, dim=2).transpose(1, 2).reshape(b, n, -1)
        return self.o_proj(result)


class DenseMLP(nn.Module):
    def __init__(self, h, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(h, intermediate, bias=False)
        self.up_proj = nn.Linear(h, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class IQuestQ1Experts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Parameter(torch.empty(c.num_experts, 2 * c.intermediate_size, c.hidden_size))
        self.proj = nn.Parameter(torch.empty(c.num_experts, c.hidden_size, c.intermediate_size))

    def forward(self, x, weights, indices):
        out = torch.zeros_like(x, dtype=torch.float32)
        for expert in indices.unique().tolist():
            tokens, slots = torch.where(indices == expert)
            gate, up = F.linear(x[tokens], self.fc[expert]).chunk(2, dim=-1)
            projected = F.linear(F.silu(gate) * up, self.proj[expert])
            out.index_add_(0, tokens, projected.float() * weights[tokens, slots, None])
        return out.to(x.dtype)


class IQuestQ1MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.router = FP32Linear(c.hidden_size, c.num_experts, bias=False)
        self.experts = IQuestQ1Experts(c)
        self.top_k = c.num_experts_per_tok
        self.num_experts = c.num_experts

    def route(self, x):
        weights, indices = self.router(x).softmax(-1).topk(self.top_k)
        return weights / weights.sum(-1, keepdim=True), indices

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        return self.experts(flat, *self.route(flat)).reshape_as(x)


class IQuestQ1DecoderLayer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.self_attn = IQuestQ1Attention(c, index)
        self.mlp = (
            DenseMLP(c.hidden_size, c.dense_intermediate_size)
            if index in c.mlp_only_layers
            else IQuestQ1MoE(c)
        )
        self.attention_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.attn_out_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.feed_forward_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.ffn_out_norm = RMSNorm(c.hidden_size, c.rms_norm_eps) if index == 0 else None
        self.attn_scale = c.first_layer_attn_out_scale if index == 0 else c.attn_out_scale
        self.ffn_scale = c.first_layer_ffn_out_scale if index == 0 else c.ffn_out_scale

    def forward(
        self, hidden_states, position_ids=None, attention_mask=None, past_key_values=None, **kwargs
    ):
        h = self.attention_norm(hidden_states)
        if position_ids is None:
            position_ids = torch.arange(h.size(1), device=h.device).unsqueeze(0)
        attn = self.self_attn(h, position_ids, attention_mask, past_key_values)
        h = (hidden_states if self.ffn_out_norm is not None else h) + self.attn_out_norm(
            attn
        ) * self.attn_scale
        ffn = self.mlp(self.feed_forward_norm(h))
        if self.ffn_out_norm is not None:
            ffn = self.ffn_out_norm(ffn)
        return h + ffn * self.ffn_scale


class IQuestQ1ForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = IQuestQ1Config
    base_model_prefix = "model"
    _supports_cache_class = True

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList(
            IQuestQ1DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.model.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        head = FP32Linear if config.enable_lm_head_fp32 else nn.Linear
        self.lm_head = head(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=None,
        return_dict=True,
        logits_to_keep=0,
        cache=None,
        labels=None,
        **kwargs,
    ):
        # Transformers generation changed the kwarg from past_key_values to
        # cache. Reuse the supplied object on every decode step in both APIs.
        cache = cache if cache is not None else past_key_values
        if use_cache is False:
            cache = None
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            if attention_mask is not None and attention_mask.ndim == 2:
                positions = attention_mask.long().cumsum(-1) - 1
                position_ids = positions.clamp_min(0)[:, -input_ids.size(1):]
            else:
                past = int(cache.get_seq_length()) if cache is not None else 0
                position_ids = torch.arange(
                    past, past + input_ids.size(1), device=input_ids.device
                ).unsqueeze(0)
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            dev = layer.attention_norm.weight.device
            h = layer(
                h.to(dev),
                position_ids=position_ids.to(dev),
                attention_mask=attention_mask.to(dev) if attention_mask is not None else None,
                past_key_values=cache,
            )
        h = self.model.norm(h.to(self.model.norm.weight.device))
        selected = h[:, -logits_to_keep:] if isinstance(logits_to_keep, int) else h[:, logits_to_keep]
        logits = self.lm_head(selected.to(self.lm_head.weight.device)).float().to(input_ids.device)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                   labels[:, 1:].reshape(-1).to(logits.device))
        cache_field = "cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__ else "past_key_values"
        output = CausalLMOutputWithPast(loss=loss, logits=logits, **{cache_field: cache})
        return output if return_dict else output.to_tuple()
