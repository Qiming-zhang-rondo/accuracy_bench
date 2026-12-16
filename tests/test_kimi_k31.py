"""Kimi K3.1 eager text reference and L1 streaming contract."""
import json

import pytest
import torch
from safetensors.torch import save_file

from accuracy_checker.activation_profile import capture_layer_activations
from accuracy_checker.kimi_k31 import KimiK31Config, KimiK31ForConditionalGeneration
from accuracy_checker.layer1_block_compare import ShardedBlockComparator
from accuracy_checker.model_loader import ShardWeightReader, create_model_skeleton
from accuracy_checker.model_structure import get_model_components


def tiny_raw():
    return dict(
        model_type="kimi_k31", architectures=["KimiK31ForConditionalGeneration"],
        auto_map={"AutoConfig": "configuration_kimi_k3.KimiK3Config"},
        eos_token_id=1, bos_token_id=2, pad_token_id=0,
        text_config=dict(
            model_type="kimi_linear", vocab_size=48, hidden_size=16, num_hidden_layers=3,
            attn_res_block_size=2, num_attention_heads=2, num_key_value_heads=2,
            activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
            hidden_act="situ", intermediate_size=32, latent_moe_use_norm=True,
            first_k_dense_replace=1, num_experts=4, num_experts_per_token=2,
            moe_intermediate_size=4, routed_expert_hidden_size=6, num_expert_group=1,
            moe_layer_freq=1, num_shared_experts=2, moe_renormalize=True,
            moe_router_activation_func="sigmoid", topk_method="noaux_tc",
            routed_scaling_factor=1.0, rms_norm_eps=1e-5, tie_word_embeddings=False,
            q_lora_rank=6, kv_lora_rank=4, qk_nope_head_dim=4, qk_rope_head_dim=2,
            v_head_dim=4, mla_use_nope=True, mla_use_output_gate=True,
            linear_attn_config=dict(full_attn_layers=[2], kda_layers=[1, 3], num_heads=2,
                                    use_full_rank_gate=True, gate_lower_bound=-5.0,
                                    head_dim=4, short_conv_kernel_size=4),
            dsa_config=dict(dsa_layers=[2], index_head_dim=4, index_num_heads=3,
                            index_k_norm_type="layernorm", index_topk=2, index_rope_dim=0),
        ),
    )


def _tiny(**kwargs):
    torch.manual_seed(77)
    return KimiK31ForConditionalGeneration(KimiK31Config(**tiny_raw()), **kwargs).eval()


def test_meta_skeleton_uses_release_keys_without_remote_code(tmp_path):
    raw = tiny_raw()
    raw["text_config"]["linear_attn_config"]["num_heads"] = 96
    (tmp_path / "config.json").write_text(json.dumps(raw))
    model = create_model_skeleton(str(tmp_path), torch.bfloat16, streaming_experts=True)
    assert all(p.is_meta for p in model.parameters())
    state = model.state_dict()
    assert state["language_model.model.layers.0.self_attn.A_log"].shape == (128,)
    assert state["language_model.model.layers.0.self_attn.q_conv1d.weight"].dtype == torch.float32
    assert state["language_model.model.layers.1.block_sparse_moe.gate.e_score_correction_bias"].dtype == torch.float32
    assert state["language_model.model.layers.1.self_attn.indexer.wq_b.weight"].shape == (12, 6)
    assert state["language_model.lm_head.weight"].dtype == torch.bfloat16
    assert not any(".experts." in name for name in state)


@pytest.mark.parametrize("topk", [2, 12])
@torch.no_grad()
def test_gated_dsa_matches_independent_per_token_oracle(topk):
    attention = get_model_components(_tiny()).layers[1].self_attn
    indexer = attention.indexer
    indexer.topk = topk
    indexer.query_block, indexer.key_block, attention.query_block = 3, 4, 2
    x = torch.randn(2, 7, 16)
    latent = attention.q_a_layernorm(attention.q_a_proj(x))
    q = indexer.wq_b(latent).reshape(2, 7, 3, 4)
    k = indexer.k_norm(indexer.wk(x))
    scores = torch.einsum("bihd,bjd->bijh", q, k).relu()
    scores = (scores * indexer.weights_proj(x).unsqueeze(2)).sum(-1)
    ids = indexer(x, latent)
    q = attention.q_b_proj(latent).reshape(2, 7, 2, 6)
    latent, tail = attention.kv_a_proj_with_mqa(x).split((4, 2), -1)
    k, v = attention.kv_b_proj(attention.kv_a_layernorm(latent)).view(2, 7, 2, 8).chunk(2, dim=-1)
    k = torch.cat((k, tail[:, :, None].expand(-1, -1, 2, -1)), -1)
    expected = torch.empty_like(v)
    for batch in range(2):
        for i in range(7):
            keep = scores[batch, i, :i + 1].topk(min(topk, i + 1)).indices
            assert set(ids[batch, i].tolist()) - {-1} == set(keep.tolist())
            dots = (q[batch, i] * k[batch, keep]).sum(-1) / (6 ** 0.5)
            expected[batch, i] = (dots.softmax(0).unsqueeze(-1) * v[batch, keep]).sum(0)
    expected = attention.o_proj(expected.flatten(-2) * attention.g_proj(x).sigmoid())
    torch.testing.assert_close(attention(x), expected, atol=1e-7, rtol=1e-5)


@torch.no_grad()
def test_kda_attnres_probes_and_cache_free_generation():
    model = _tiny()
    ids = torch.arange(2, 9).unsqueeze(0)
    parts = get_model_components(model)
    h, blocks = parts.embed(ids), None
    for i, layer in enumerate(parts.layers):
        before = h
        with capture_layer_activations(layer, layer) as profile:
            h, blocks = layer(h, block_residual=blocks)
        assert profile["attention_input"]["ref"]["module"] == (
            "self_attn.q_a_proj" if i == 1 else "self_attn.q_proj")
        assert profile["ffn_input"]["quant"]["tokens"] == ids.size(1)
        assert blocks.shape == (ids.size(1), 1 + i // 2, 16)
        if i % 2 == 0:
            torch.testing.assert_close(blocks[:, -1], before.flatten(0, 1))
    backbone = parts.text_model
    # Independent final readout over the two completed blocks + current sum.
    states = torch.cat((blocks, h.transpose(0, 1)), 1)
    weights = backbone.output_attn_res_proj(backbone.output_attn_res_norm(states)).softmax(1)
    expected = parts.lm_head(parts.final_norm((states * weights).sum(1).unsqueeze(0)))
    logits = model(ids).logits
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(logits[:, :4], model(ids[:, :4]).logits)
    output = model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=False)
    assert output[0, ids.size(1)] == logits[0, -1].argmax()
    torch.testing.assert_close(model(ids, use_cache=True).logits, logits)
    with pytest.raises(ValueError, match="AttnRes blocks"):
        parts.layers[1](h)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_incremental_kda_keeps_fp32_recurrence_and_short_conv_tail(dtype):
    attention = get_model_components(_tiny(dtype=dtype)).layers[0].self_attn
    x = torch.randn(2, 9, 16).to(dtype)
    state = {}
    for i in range(x.size(1)):
        actual = attention(x[:, i:i + 1], state=state)
        expected = attention(x[:, :i + 1])[:, -1:]
        torch.testing.assert_close(actual, expected)
        assert state["recurrent"].dtype == torch.float32
        assert state["recurrent"].shape == (2, 2, 4, 4)
        for name in ("q", "k", "v"):
            projected = getattr(attention, name + "_proj")(x[:, :i + 1]).float()
            tail = torch.nn.functional.pad(projected.transpose(1, 2), (4, 0))[..., -4:]
            torch.testing.assert_close(state[name + "_conv"], tail)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_incremental_gated_dsa_crosses_topk_and_key_tiles(dtype):
    attention = get_model_components(_tiny(dtype=dtype)).layers[1].self_attn
    indexer = attention.indexer
    indexer.topk, indexer.query_block, indexer.key_block = 5, 3, 4
    attention.query_block = 2
    x = torch.randn(2, 20, 16).to(dtype)
    state = {}
    start = 0
    for end in range(2, x.size(1) + 1):
        actual = attention(x[:, start:end], state=state)
        expected = attention(x[:, :end])[:, start:]
        torch.testing.assert_close(actual, expected)
        for key in ("index_key", "key", "value"):
            assert state[key].length == end
            assert state[key].data.dtype == dtype
        start = end


@torch.no_grad()
def test_indexer_cutoff_ties_never_rewrite_earlier_tokens():
    indexer = get_model_components(_tiny()).layers[1].self_attn.indexer
    indexer.topk = 3
    indexer.weights_proj.weight.zero_()  # All valid keys tie even past the cutoff.
    x, latent = torch.randn(2, 13, 16), torch.randn(2, 13, 6)
    full = indexer(x, latent)
    state = {}
    for i in range(x.size(1)):
        step = indexer(x[:, i:i + 1], latent[:, i:i + 1], state=state)
        count = min(i + 1, 3)
        expected = torch.arange(count).expand(2, -1)
        torch.testing.assert_close(step[:, 0].sort().values, expected)
        ordered = full[:, i].sort().values
        assert (ordered[:, :3 - count] == -1).all()
        torch.testing.assert_close(ordered[:, -count:], expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_k31_incremental_logits_and_generate_only_project_new_tokens(dtype):
    model = _tiny(dtype=dtype)
    ids = torch.tensor([[24, 34, 24, 42, 8, 41, 9, 29, 16, 24, 31, 19],
                        [27, 26, 8, 10, 41, 3, 36, 22, 32, 21, 28, 41]])
    cache = None
    start = 0
    for end in range(5, ids.size(1) + 1):
        step = model(ids[:, start:end], use_cache=True, past_key_values=cache,
                     attention_mask=torch.ones_like(ids[:, :end]),
                     position_ids=torch.arange(start, end).unsqueeze(0))
        expected = model(ids[:, :end], use_cache=False).logits[:, start:]
        torch.testing.assert_close(step.logits, expected)
        past = step.get("cache", step.get("past_key_values"))
        assert cache is None or past is cache
        cache = past
        assert cache.get_seq_length() == end
        assert set(cache.layers) == {0, 1, 2}
        start = end

    model.generation_config.eos_token_id = None
    kwargs = dict(max_new_tokens=4, do_sample=False)
    expected = model.generate(ids[:, :5], use_cache=False, **kwargs)
    kda, dsa, last = (layer.self_attn for layer in get_model_components(model).layers)
    lengths = {op: [] for op in (kda.q_proj, dsa.q_a_proj, dsa.indexer.wk, dsa.kv_b_proj, last.k_proj)}
    for op in lengths:
        op.register_forward_pre_hook(lambda module, args: lengths[module].append(args[0].size(1)))
    actual = model.generate(ids[:, :5], **kwargs)
    assert torch.equal(actual, expected)
    assert all(sizes == [5, 1, 1, 1] for sizes in lengths.values())


@torch.no_grad()
def test_k31_streamed_expert_equivalence(tmp_path):
    layer = get_model_components(_tiny()).layers[1]
    x = torch.randn(2, 4, 16)
    expected = layer.block_sparse_moe(x)
    prefix = "language_model.model.layers.1."
    weights = {prefix + k: v for k, v in layer.state_dict().items() if ".experts." in k}
    save_file(weights, tmp_path / "model.safetensors")
    reader = ShardWeightReader(str(tmp_path), dict.fromkeys(weights, "model.safetensors"))
    checker = object.__new__(ShardedBlockComparator)
    checker.dtype, checker.activation_quant = torch.float32, False
    try:
        actual = checker._moe_forward_chunked(layer, x, ["cpu"], 2, 1, reader, None, False)
        torch.testing.assert_close(actual, expected)
    finally:
        reader.close()


def test_reject_partial_or_unsupported_dsa():
    raw = tiny_raw()
    spec = raw["text_config"]["dsa_config"]
    spec["index_rope_dim"] = 2
    with pytest.raises(ValueError, match="NoPE DSA"):
        KimiK31Config(**raw)
    spec["dsa_layers"] = [1]
    with pytest.raises(ValueError, match="one-based"):
        KimiK31Config(**raw)
    del raw["text_config"]["dsa_config"]
    with pytest.raises(ValueError, match="dsa_config"):
        KimiK31Config(**raw)


@torch.no_grad()
def test_mxfp4_packed_expert_matches_independent_e2m1(tmp_path):
    # The published weight_packed uses two E2M1 codes per U8, low code
    # first, and one E8M0 scale per group of 32 along each row.
    raw = tiny_raw()
    raw["text_config"].update(routed_expert_hidden_size=64, moe_intermediate_size=32)
    layer = KimiK31ForConditionalGeneration(KimiK31Config(**raw), streaming_experts=True)
    mlp = layer.language_model.model.layers[1].block_sparse_moe
    prefix = "language_model.model.layers.1.block_sparse_moe.experts"
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0., -0.5, -1, -1.5, -2, -3, -4, -6])
    weights, oracle = {}, {}
    rng = torch.Generator().manual_seed(921)
    for name, rows, cols in (("w1", 32, 64), ("w2", 64, 32), ("w3", 32, 64)):
        codes = torch.randint(16, (rows, cols), dtype=torch.uint8, generator=rng)
        scales = torch.randint(120, 126, (rows, cols // 32), dtype=torch.uint8, generator=rng)
        key = f"{prefix}.2.{name}"
        weights[key + ".weight_packed"] = codes[:, ::2] + 16 * codes[:, 1::2]
        weights[key + ".weight_scale"] = scales
        oracle[name] = torch.ldexp(lut[codes.long()].view(rows, -1, 32),
                                   scales.int().unsqueeze(-1) - 127).view(rows, cols)
    save_file(weights, tmp_path / "expert.safetensors")
    reader = ShardWeightReader(str(tmp_path), dict.fromkeys(weights, "expert.safetensors"))
    checker = object.__new__(ShardedBlockComparator)
    checker.dtype, checker.activation_quant = torch.float32, False
    checker._model_config = raw
    try:
        x = torch.randn(3, 64, generator=rng)
        gate, up = x @ oracle["w1"].T, x @ oracle["w3"].T
        expected = ((4 * (gate / 4).tanh() * gate.sigmoid()) *
                    (25 * (up / 25).tanh())) @ oracle["w2"].T
        actual = checker._streaming_expert_forward(
            2, x, "cpu", prefix, reader, None, True, True, mlp)
        torch.testing.assert_close(actual, expected)
        class BadScale:
            def get_tensor(self, key):
                value = reader.get_tensor(key)
                return value[:1] if key.endswith(".weight_scale") else value

        with pytest.raises(ValueError, match="invalid MXFP4"):
            checker._dequant_streaming_weight(BadScale(), prefix + ".2.w1.weight", "MXFP4", "cpu", is_ct=True)
    finally:
        reader.close()


@pytest.mark.parametrize("use_cache", [False, True])
@torch.no_grad()
def test_sampling_trace_preserves_generated_token(use_cache):
    from accuracy_checker.sampling_trace import trace_sampling

    class Tokenizer:
        @staticmethod
        def decode(tokens, **kwargs):
            return str(tokens)

    model = _tiny()
    ids = torch.arange(2, 6).unsqueeze(0)
    kwargs = dict(use_cache=use_cache, max_new_tokens=2, temperature=0.7, top_k=5, do_sample=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        expected = model.generate(ids, **kwargs)
        torch.manual_seed(11)
        with trace_sampling(model, Tokenizer(), 2, 1) as trace:
            output = model.generate(ids, **kwargs)
    assert torch.equal(expected, output)
    step = trace.results(output)[0]["steps"][0]
    assert step["token_id"] == int(output[0, ids.size(1)])
    assert step["lm_head_vs_model_logits"]["equal"]
    assert step["lm_head_vs_pre_temperature"]["equal"]
