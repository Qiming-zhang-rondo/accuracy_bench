"""Exact reductions, observational semantics and end-to-end L1 profiling."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from accuracy_checker import activation_profile as ap
from accuracy_checker.layer1_block_compare import ShardedBlockComparator


@pytest.mark.parametrize("tile_rows", [2, 13, 500])
def test_tiled_stats_and_heatmap_match_dense_oracle(monkeypatch, tile_rows):
    width = 128
    monkeypatch.setattr(ap, "_MAX_TILE_ELEMENTS", width * tile_rows)
    # A strided HC output and a peak in the final partial tile/batch.
    x = torch.ones((2, 99, 2, width), dtype=torch.bfloat16)[..., ::2]
    x[:, :80, 0, 3] = 10
    x[1, -1, 1, -1] = -24
    stats = ap.summarize_activation(x)
    json.dumps(stats, allow_nan=False)
    assert stats["tokens"] == 198
    assert stats["channels"] == 128
    assert stats["rms"] == pytest.approx(x.float().square().mean().sqrt().item())
    assert stats["peak_value"] == -24
    assert (stats["peak_token"], stats["peak_batch"], stats["peak_channel"]) == (98, 1, 127)
    assert stats["channel_shape"] == [2, 64] and stats["peak_channel_coordinates"] == [1, 63]
    assert stats["peak_channel_hits"] == 1
    assert stats["peak_channel_rate"] == pytest.approx(1 / 198)
    assert stats["outlier_tokens"] == 161
    assert stats["outlier_channels"] == 2
    assert stats["top_channels"][0] == {
        "channel": 3, "hits": 160, "rate": 160 / 198, "peak_abs": 10.0,
    }
    heatmap = stats["heatmap"]
    assert len(heatmap) <= 16 and len(heatmap[0]) <= 48
    expected = [
        [float(group.abs().max()) for group in block.split(stats["channel_bin_size"], -1)]
        for block in x.flatten(2).split(stats["token_bin_size"], 1)
    ]
    assert heatmap == expected


def test_outliers_relative_to_each_token_and_nonfinite_is_invalid():
    x = torch.ones(10, 128)
    x[0] *= 1e4
    stats = ap.summarize_activation(x)
    assert stats["outlier_tokens"] == 0 and stats["top_channels"] == []
    assert ap.summarize_activation(torch.zeros_like(x))["peak_over_rms"] == 0
    x[-1, 0] = float("nan")
    invalid = ap.summarize_activation(x)
    assert "error" in invalid and "peak_abs" not in invalid
    json.dumps(invalid, allow_nan=False)


def test_profile_is_before_quant_hook_and_never_changes_or_leaks():
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_a_proj = nn.Identity()
            self.mlp = nn.Identity()

        def forward(self, hidden):
            q = self.self_attn.q_a_proj(hidden * 2)
            return self.mlp(q + 1), None

    ref, quant = Decoder(), Decoder()
    quant.self_attn.q_a_proj.register_forward_pre_hook(lambda _, args: (args[0].round(),))
    x = torch.full((1, 2, 128), 0.125)
    expected = quant(x)[0]
    with ap.capture_layer_activations(ref, quant, rotated=True) as profile:
        ref(x)
        assert torch.equal(quant(x)[0], expected)
    assert profile["attention_input"]["quant"]["peak_abs"] == 0.25
    assert profile["attention_input"]["quant"]["module"] == "self_attn.q_a_proj"
    assert profile["ffn_input"]["quant"]["peak_abs"] == 1
    assert profile["block_output"]["quant"]["space"] == "quant_rotated"
    assert profile["block_output"]["ref"]["peak_abs"] == 1.25
    with pytest.raises(RuntimeError), ap.capture_layer_activations(ref, quant):
        raise RuntimeError("abort")
    assert not ref._forward_hooks and not quant._forward_hooks
    assert not ref.self_attn.q_a_proj._forward_pre_hooks
    assert len(quant.self_attn.q_a_proj._forward_pre_hooks) == 1


def test_missing_and_multi_call_probes_do_not_invent_absolute_positions():
    class Chunked(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Identity()

        def forward(self, x):
            return torch.cat([self.linear_attn.in_proj_qkv(input=v) for v in x.chunk(2, 1)], 1)

    ref, quant = Chunked(), nn.Identity()
    x = torch.randn(1, 5, 64)
    with ap.capture_layer_activations(ref, quant) as profile:
        ref(x)
        quant(x)
    assert "multiple calls" in profile["attention_input"]["ref"]["error"]
    assert "quant" not in profile["attention_input"]
    assert "ffn_input" not in profile
    assert profile["block_output"]["ref"]["tokens"] == 5


def test_kimi_kda_moe_measures_executed_modules_and_recovers_token_layout():
    class KimiLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Identity()
            self.attention = self.self_attn  # same projection must be hooked once
            self.mlp = nn.Identity()  # unused dense alternative
            self.block_sparse_moe = nn.Identity()

        def forward(self, hidden_states):
            q = self.self_attn.q_proj(hidden_states)
            out = self.block_sparse_moe(q.flatten(0, 1))
            return out.view_as(q), torch.zeros(4, 0, 128)

    ref, quant = KimiLike(), KimiLike()
    x = torch.ones(2, 4, 128)
    x[1, 2, 23] = -19
    with ap.capture_layer_activations(ref, quant) as profile:
        ref(hidden_states=x)
        quant(hidden_states=x)
    for side in ("ref", "quant"):
        assert profile["attention_input"][side]["module"] == "self_attn.q_proj"
        moe = profile["ffn_input"][side]
        assert moe["module"] == "block_sparse_moe"
        assert moe["shape"] == [2, 4, 128] and moe["original_shape"] == [8, 128]
        assert (moe["peak_batch"], moe["peak_token"], moe["peak_channel"]) == (1, 2, 23)
        assert profile["block_output"][side]["peak_value"] == -19
    assert not ref._forward_pre_hooks and not quant._forward_pre_hooks


@pytest.mark.parametrize("parent,projection", [
    ("linear_attn", "in_proj_qkvz"), ("self_attention", "query_key_value"),
    ("attn", "wq_a"), ("self_attn", "q_a_proj"),
])
def test_detect_live_projections_but_reject_partial_ffn(parent, projection):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            attn = nn.Module()
            attn.q_proj = nn.Identity()
            setattr(attn, projection, nn.Identity())
            setattr(self, parent, attn)
            self.ffn = nn.Identity()

        def forward(self, x):
            y = getattr(getattr(self, parent), projection)(x)
            self.ffn(y[:, :1])
            return y

    layer = Layer()
    with ap.capture_layer_activations(layer, nn.Identity()) as profile:
        layer(torch.ones(1, 7, 32))
    assert profile["attention_input"]["ref"]["module"] == f"{parent}.{projection}"
    assert "token layout" in profile["ffn_input"]["ref"]["error"]
    assert "peak_token" not in profile["ffn_input"]["ref"]


@pytest.mark.parametrize("family", ["deepseek_v4", "glm_moe_dsa", "qwen3_5_moe", "qwen4_exp"])
@torch.no_grad()
def test_actual_hf_moe_layers_are_profiled_without_changing_logits(family):
    hf = pytest.importorskip(f"transformers.models.{family}.modeling_{family}")
    common = dict(vocab_size=32, hidden_size=32, num_hidden_layers=1,
                  num_attention_heads=2, moe_intermediate_size=8, num_experts_per_tok=2)
    mla = dict(n_routed_experts=4, q_lora_rank=8, index_n_heads=2, index_head_dim=8, index_topk=2)
    if family == "deepseek_v4":
        config = hf.DeepseekV4Config(**common, **mla, num_key_value_heads=1, head_dim=16,
                                     o_groups=1, o_lora_rank=8, hc_mult=2, hc_sinkhorn_iters=2)
        cls = hf.DeepseekV4ForCausalLM
    elif family == "glm_moe_dsa":
        config = hf.GlmMoeDsaConfig(**common, **mla, num_key_value_heads=2, head_dim=8,
                                    kv_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4,
                                    v_head_dim=8, intermediate_size=32, first_k_dense_replace=0)
        cls = hf.GlmMoeDsaForCausalLM
    else:
        qwen = dict(num_key_value_heads=1, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
                    linear_key_head_dim=8, linear_value_head_dim=8, shared_expert_intermediate_size=8,
                    num_experts=4, layer_types=["linear_attention"],
                    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]})
        if family == "qwen4_exp":
            config = hf.Qwen4ExpTextConfig(**common, **qwen, hc_count=4, hc_lowrank=4, ple_layer_ids=[])
            cls = hf.Qwen4ExpForCausalLM
        else:
            config = hf.Qwen3_5MoeTextConfig(**common, **qwen)
            cls = hf.Qwen3_5MoeForCausalLM
    model = cls._from_config(config, attn_implementation="eager").eval()
    ids = torch.tensor([[3, 5, 9, 4], [3, 6, 8, 9]])
    expected = model(ids, use_cache=False).logits
    with ap.capture_layer_activations(model.model.layers[0], nn.Identity()) as profile:
        actual = model(ids, use_cache=False).logits
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    proj = "linear_attn.in_proj_qkv" if family.startswith("qwen") else "self_attn.q_a_proj"
    assert profile["attention_input"]["ref"]["module"] == proj
    assert profile["ffn_input"]["ref"]["module"] == "mlp"
    for site in ("attention_input", "ffn_input", "block_output"):
        assert profile[site]["ref"]["tokens"] == 8
    streams = {"qwen4_exp": 4, "deepseek_v4": 2}.get(family)
    if streams:
        block = profile["block_output"]["ref"]
        assert block["channel_shape"] == [streams, 32]
        assert block["peak_channel_coordinates"] == list(divmod(block["peak_channel"], 32))


@pytest.mark.parametrize("mode", ["dual", "grouped_dual"])
def test_iquest_l1_observes_actual_normalized_projection_input(tmp_path, monkeypatch, mode):
    from tests.test_iquest_model import model_with_weights

    monkeypatch.chdir(tmp_path)
    model = model_with_weights()
    model.config.save_pretrained(tmp_path)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    checker = ShardedBlockComparator(
        str(tmp_path), str(tmp_path), None, ref_device="cpu", quant_device="cpu",
        dtype=torch.float32, compare_mode=mode, verbose=False, collect_full_logits=False,
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    on = checker.compare_ids(ids, layers_per_shard=1, activation_profile=True)
    off = checker.compare_ids(ids, layers_per_shard=1)
    assert [r.metrics for r in on.results] == [r.metrics for r in off.results]
    assert all(r.activation_profile is None for r in off.results)
    assert on.results[0].activation_profile is None  # embedding
    hidden = model.model.embed_tokens(ids)
    for layer, result in zip(model.model.layers, on.results[1:], strict=True):
        profile = result.activation_profile
        expected = layer.attention_norm(hidden)
        for side in ("ref", "quant"):
            observed = profile["attention_input"][side]
            assert observed["module"] == "self_attn.q_proj"
            assert observed["peak_abs"] == pytest.approx(float(expected.detach().abs().max()))
        hidden = layer(hidden)
        assert profile["block_output"]["ref"]["peak_abs"] == pytest.approx(
            float(hidden.detach().abs().max())
        )
