"""CPU checks for DeepSeek-V4.1 Flash prefix replay and incremental generation."""

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from accuracy_checker.deepseek_v41 import (
    DeepseekV41Config, DeepseekV41ForCausalLM, _Store, _candidates, _hash_ids,
    _hash_layout, _sparse_attend, is_v41,
)


def tiny_config(**overrides):
    options = dict(
        vocab_size=40, hidden_size=16, moe_intermediate_size=8, num_hidden_layers=5,
        num_attention_heads=4, head_dim=8, qk_rope_head_dim=4, q_lora_rank=12,
        o_lora_rank=4, o_groups=2, n_routed_experts=4, num_experts_per_tok=2,
        index_n_heads=8, index_head_dim=8, index_topk=2, sliding_window=2,
        compress_ratios=[0, 2, 2, 1, 1, 0, 0, 0], kv_source_layer_ids=[1, 3],
        index_source_layer_ids=[1, 3, 4], candidate_source_layer_id=3,
        candidate_block_size=2, candidate_topk_blocks=2, hc_sinkhorn_iters=2, hc_mult=2,
        image_token_id=39, eos_token_id=None,
    )
    options.update(overrides)
    return DeepseekV41Config(**options)


def _model(**kwargs):
    with torch.random.fork_rng():
        torch.manual_seed(101)
        model = DeepseekV41ForCausalLM(tiny_config(**kwargs)).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(std=.2)
    return model


ENGRAM = dict(engram_max_ngram_size=3, engram_n_heads=2, engram_vocab_size=7,
              engram_compressed_vocab_size=40, engram_layer_ids=[1],
              engram_num_embeddings=[48], engram_pad_token_id=2, engram_head_dim=8)


def test_v41_config_meta_contract(tmp_path):
    cfg = {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"],
           "vision_config": {"num_hidden_layers": 32}, "dtype": "bfloat16",
           "text_config": {"model_type": "deepseek_v41_text", "num_hidden_layers": 40,
                           "engram_layer_ids": [1, 14], "engram_n_heads": 8,
                           "engram_head_dim": 256, "engram_max_ngram_size": 4, "engram_pad_token_id": 2,
                           "engram_vocab_size": 16000000, "engram_compressed_vocab_size": 99092,
                           "engram_num_embeddings": [384006168, 384016682]}}
    assert is_v41(cfg) and is_v41(cfg["text_config"]) and not is_v41({"model_type": "deepseek_v4"})
    config = DeepseekV41Config.from_dict(cfg)
    config._name_or_path = str(tmp_path)
    with torch.device("meta"):
        m = DeepseekV41ForCausalLM(config)
    assert len(m.model.layers) == 40
    assert [i for i, l in enumerate(m.model.layers) if l.engram is not None] == [1, 14]
    assert m.model.layers[14].engram.shape == (384016682, 256)
    assert m.model.layers[0].attn_hc.fn.dtype == torch.float32
    assert m.model.layers[0].self_attn.q_a_proj.weight.dtype == torch.bfloat16
    assert not any("engram.embed." in k or ".routed." in k for k in m.state_dict())
    assert all(p.is_meta for p in m.parameters())
    with pytest.raises(ValueError, match="source"):
        tiny_config(kv_source_layer_ids=[3])


def test_engram_full_prefix_hash_and_row_only_lookup(tmp_path, monkeypatch):
    c = tiny_config(**ENGRAM)
    sizes = _hash_layout(c, 1)
    assert sizes == [7, 11, 13, 17]
    ids = torch.tensor([[3, 8, 9, 21]])
    hashed = _hash_ids(ids, torch.arange(40), c, 1, sizes)
    # Reference vectors from DeepSeek's NgramHashState, identity token map.
    assert hashed[0].tolist() == [[2, 13, 24, 46], [3, 10, 28, 38], [0, 11, 24, 47], [3, 12, 30, 34]]
    weights = torch.arange(48).float().view(-1, 1).expand(-1, 64).to(torch.float8_e4m3fn).contiguous()
    scales = torch.tensor([126, 128], dtype=torch.uint8).repeat(48, 1)
    save_file({"layers.1.engram.embed.weight": weights, "layers.1.engram.embed.scale": scales},
              tmp_path / "model.safetensors")
    store = _Store(tmp_path)
    monkeypatch.setattr(store.reader, "get_tensor", lambda k: pytest.fail("full table read"))
    gathered = store.table(1, hashed, (48, 64))
    expected = weights.float()[hashed]
    expected[..., :32] *= .5
    expected[..., 32:] *= 2.
    torch.testing.assert_close(gathered, expected)
    with pytest.raises(ValueError, match="Engram"):
        store.table(1, hashed, (49, 64))


def test_sink_and_window_against_per_query_attention():
    q = torch.randn(2, 7, 3, 4)
    kv = torch.randn(2, 10, 4)
    sink = torch.tensor([-2., 1., 3.])
    ids = torch.tensor([[[-1, -1], [0, -1], [0, -1], [0, 1], [0, 1], [1, 2], [0, 2]]]).expand(2, -1, -1)
    actual = _sparse_attend(q, kv, ids, sink, 2)
    for b in range(2):
        for p in range(7):
            positions = list(range(max(p - 1, 0), p + 1))
            positions += [7 + j for j in ids[b, p].tolist() if j >= 0]
            local = kv[b, positions]
            scores = q[b, p] @ local.T / 2
            expected = torch.cat((scores, sink[:, None]), -1).softmax(-1)[:, :-1] @ local
            torch.testing.assert_close(actual[b, p], expected)


def test_candidate_filter_pins_last_visible_block():
    logits = torch.tensor([[[9., 8., 7., 6., 5., -torch.inf], [9., -torch.inf, -torch.inf, -torch.inf, -torch.inf, -torch.inf]]])
    ids = _candidates(logits, torch.tensor([[5], [1]]), 2, 2)
    assert ids.tolist() == [[[2, 0], [0, -1]]]


@torch.inference_mode()
def test_masked_future_columns_cannot_change_tied_index_keys_or_candidates():
    model = _model(dtype=torch.bfloat16)
    source = model.model.layers[3].self_attn
    source.indexer.weights_proj.weight.zero_()  # make every visible score equal
    x = torch.randn(1, 12, 16, dtype=torch.bfloat16)
    for length in (7, 12):
        state = {}
        source(x[:, :length], state)
        assert state["index_ids"][0, 0].tolist() == [0, -1]
        assert state["index_ids"][0, 6].tolist() == [0, 1]
        assert state["candidate_blocks"][0, 6].tolist() == [3, 0]


@pytest.mark.parametrize("engram", [False, True])
def test_prefix_causality_state_snapshot_and_repeatable_replay(engram):
    model = _model(**(ENGRAM if engram else {}))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [3, 2, 1, 7, 6, 5, 4]])
    full = model(ids, use_cache=False).logits
    assert full.shape == (2, 7, 40) and torch.isfinite(full).all()
    for n in (1, 3, 6):
        prefix = model(ids[:, :n], logits_to_keep=1).logits
        torch.testing.assert_close(prefix[:, 0], full[:, n-1], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(model(ids, logits_to_keep=torch.tensor([0, 2])).logits, full[:, [0, 2]])
    assert model.generate(ids[:1], use_cache=False, max_new_tokens=2, suppress_tokens=[39]).shape[1] == 9
    hidden = model.model.embed_tokens(ids).unsqueeze(2).repeat(1, 1, 2, 1)
    for i, layer in enumerate(model.model.layers):
        state = layer.snapshot_state()
        if i == 2:
            assert state["compressed_kv"].shape == (2, 3, 8)
            assert (state["index_ids"][:, 0] == -1).all()
        if i == 4:
            assert state["candidate_blocks"].shape == (2, 7, 2)
        y = layer(hidden, input_ids=ids)
        torch.testing.assert_close(layer(hidden, input_ids=ids, v41_state=state), y)
        hidden = y
    h = model.model.hc_head(hidden)
    torch.testing.assert_close(model.lm_head(model.model.norm(h)), full)
    with pytest.raises(ValueError, match="preceding state"):
        model.model.layers[2](hidden, input_ids=ids)
    torch.testing.assert_close(model(ids, use_cache=True).logits, full)
    with pytest.raises(ValueError, match="unpadded"):
        model(ids, attention_mask=torch.zeros_like(ids))
    with pytest.raises(ValueError, match="image"):
        model(torch.tensor([[39]]))


@torch.inference_mode()
@pytest.mark.parametrize("prompt,window", [(1, 4), (5, 3), (6, 1)])
def test_cached_decode_matches_every_full_prefix(prompt, window):
    # Exercise empty, partial and complete 2:1 groups, 1:1 cross-layer
    # candidates (pruning starts at five keys), and multiple ring wraps.
    model = _model(**ENGRAM, sliding_window=window,
                   rope_scaling=dict(rope_type="yarn", original_max_position_embeddings=4096,
                                     factor=4, beta_fast=32, beta_slow=1))
    ids = torch.tensor([[1, 8, 11, 3, 5, 13, 2, 6, 7, 12, 10, 20],
                        [3, 4, 1, 16, 9, 2, 19, 5, 8, 21, 14, 7]])
    expected = [model(ids[:, :n], use_cache=False, logits_to_keep=0 if n == prompt else 1).logits
                for n in range(prompt, ids.size(1) + 1)]
    layer = model.model.layers[1]
    lengths = {m: [] for m in (layer.self_attn.q_a_proj, layer.self_attn.compressor.kv_proj,
                               layer.engram.embed, layer.self_attn.indexer.wk)}
    for m in lengths:
        m.register_forward_pre_hook(lambda mod, args: lengths[mod].append(args[0].size(1)))
    cache, start = None, 0
    for n, reference in enumerate(expected, prompt):
        out = model(ids[:, start:n], attention_mask=torch.ones_like(ids[:, :n]),
                    position_ids=torch.arange(start, n)[None], use_cache=True, past_key_values=cache)
        torch.testing.assert_close(out.logits, reference, atol=1e-5, rtol=1e-4)
        cache = out.to_tuple()[1]  # past_key_values or cache, depending on Transformers
        assert cache.get_seq_length() == n
        assert all(s["window_kv"].shape == (2, window, 8) for s in cache.layers.values())
        assert cache.layers[1]["engram_tail"].shape == (2, 2)
        assert ("partial" in cache.layers[1]) == bool(n % 2)
        assert "compressed_kv" not in cache.layers[2]  # consumes layer 1's keys in place
        assert "index_key" not in cache.layers[4]  # new query indexer, shared layer 3 keys
        start = n
    assert sum(lengths.pop(layer.self_attn.indexer.wk)) == ids.size(1) // 2
    for calls in lengths.values():
        assert calls == [prompt] + [1] * (ids.size(1) - prompt)


@torch.inference_mode()
def test_generate_decodes_one_token_per_step_and_restarts():
    model = _model(**ENGRAM)
    ids = torch.tensor([[4, 8, 7, 3, 2]])
    kwargs = dict(max_new_tokens=4, suppress_tokens=[39], do_sample=False)
    reference = model.generate(ids, use_cache=False, **kwargs)
    lengths = []
    model.model.embed_tokens.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
    for _ in range(2):
        torch.testing.assert_close(model.generate(ids, **kwargs), reference)
    assert lengths == [5, 1, 1, 1] * 2


def test_pp_mirrors_only_newly_completed_groups():
    from accuracy_checker.deepseek_v41 import _Context
    context, slot = _Context(), {}
    attn = _model().model.layers[2].self_attn
    # An indexed CPU target exercises the device change path on CPU-only CI.
    target = torch.device("cpu:1")
    history = torch.randn(2, 6, 8)
    for start, end in [(0, 5), (5, 6), (6, 7), (7, 8)]:
        rows = history[:, :end // 2]
        context.tensors = {"compressed_kv": rows, "index_key": rows + 1,
                           "index_ids": torch.zeros(2, end - start, 2, dtype=torch.int32)}
        view = context.for_layer(attn, target, slot, start)
        torch.testing.assert_close(view["compressed_kv"], rows)
        torch.testing.assert_close(view["index_key"], rows + 1)
        assert view["index_ids"].size(1) == end - start
        assert set(slot) == {"compressed_kv", "index_key"}


def test_moe_gate_bias_selects_only_and_weight_inside_swiglu():
    m = _model().model.layers[1].mlp
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        m.gate.e_score_correction_bias.copy_(torch.tensor([5., -5., 4., -4.]))
    expected = []
    for h in x.flatten(0, 1):
        chosen = F.softplus(m.gate.weight[[0, 2]] @ h).sqrt()
        p = chosen / chosen.sum() * m.config.routed_scaling_factor
        result = m.shared_experts(h)
        for i, weight in zip((0, 2), p):
            e = m.routed[i]
            z = F.silu((e.gate_proj.weight @ h).clamp_max(10)) * (e.up_proj.weight @ h).clamp(-10, 10)
            result = result + e.down_proj.weight @ (weight * z)
        expected.append(result)
    torch.testing.assert_close(m(x), torch.stack(expected).view_as(x))


def test_ondemand_expert_native_keys_and_fp4(tmp_path):
    base = "layers.2.ffn.experts.1.w1"
    # Low nibble 2 (1.0), high nibble 3 (1.5), per-row UE8M0 scale 2.
    save_file({base+".weight": torch.full((8, 16), 0x32, dtype=torch.int8),
               base+".scale": torch.full((8, 1), 128, dtype=torch.uint8)}, tmp_path / "model.safetensors")
    store = _Store(tmp_path)
    weight, scheme, key = store.projection(2, 1, "gate_proj", (8, 32), torch.zeros(1))
    assert scheme == "DEEPSEEK_FP4" and key == base + ".weight"
    torch.testing.assert_close(weight, torch.tensor([[2., 3.]]).repeat(8, 16))
    with pytest.raises(ValueError, match="Missing"):
        store.projection(2, 3, "gate_proj", (8, 32), torch.zeros(1))


def test_lazy_checkpoint_matches_materialized_tiny(tmp_path):
    model = _model()
    ids = torch.tensor([[0, 1, 3, 8, 9]])
    expected = model(ids).logits
    sd = dict(model.state_dict())
    save_file(sd, tmp_path / "model.safetensors")
    config = tiny_config()
    config._name_or_path = str(tmp_path)
    lazy = DeepseekV41ForCausalLM(config)
    lazy.load_state_dict({k:v for k,v in sd.items() if ".routed." not in k})
    torch.testing.assert_close(lazy(ids).logits, expected)



def test_native_layout_and_lazy_indexed_skeleton(tmp_path):
    import json
    from tokenizers import Tokenizer, models
    from accuracy_checker.model_loader import (
        ShardWeightReader, build_weight_index, create_model_skeleton, load_layer_weights_indexed,
    )
    # A tiny unquantized package in the published namespace, including
    # auxiliary tensors which must be excluded from the main decoder.
    model = _model(**ENGRAM)
    backend = Tokenizer(models.WordLevel(vocab={str(i): i for i in range(40)}))
    backend.save(str(tmp_path / "tokenizer.json"))
    desc = {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"],
            "text_config": {**model.config.to_dict(), "model_type": "deepseek_v41_text"}}
    (tmp_path / "config.json").write_text(json.dumps(desc))
    ckpt = {"vision.unused.weight": torch.tensor([0.]), "mtp.0.unused.weight": torch.tensor([0.])}
    for name, value in model.state_dict().items():
        name = name.removeprefix("model.")
        for old, new in (
            ("embed_tokens.weight", "embed.weight"), ("lm_head.weight", "head.weight"),
            (".attn_hc.", ".hc_attn_"), (".ffn_hc.", ".hc_ffn_"),
            (".input_layernorm.", ".attn_norm."), (".post_attention_layernorm.", ".ffn_norm."),
            (".self_attn.", ".attn."), (".sinks", ".attn_sink"), (".q_a_proj.", ".wq_a."),
            (".q_b_proj.", ".wq_b."), (".q_a_norm.", ".q_norm."), (".kv_proj.", ".wkv."),
            (".o_a_proj.", ".wo_a."), (".o_b_proj.", ".wo_b."),
            (".compressor.kv_norm.", ".compressor.norm."), (".compressor.gate_proj.", ".compressor.wgate."),
            (".mlp.", ".ffn."), (".routed.", ".experts."), (".gate_proj.", ".w1."),
            (".up_proj.", ".w3."), (".down_proj.", ".w2."), (".gate.e_score_correction_bias", ".gate.bias"),
        ):
            name = name.replace(old, new)
        ckpt[name] = value
    save_file(ckpt, tmp_path / "model.safetensors")
    lazy = create_model_skeleton(str(tmp_path), dtype=torch.float32, verbose=False)
    assert all(p.is_meta for p in lazy.parameters())
    index = build_weight_index(str(tmp_path))
    reader = ShardWeightReader(str(tmp_path), index)
    for shard in ([], [0, 1, 2], [3, 4], [-1]):
        load_layer_weights_indexed(lazy, str(tmp_path), shard, "cpu", torch.float32,
                                   index, reader, skip_routed_experts=True, verbose=False)
    assert all(not p.is_meta for p in lazy.parameters())
    ids = torch.tensor([[1, 2, 17, 24]])
    torch.testing.assert_close(lazy(ids).logits, model(ids).logits)
    prefix = lazy(ids[:, :3], use_cache=True)
    step = lazy(ids[:, 3:], use_cache=True, past_key_values=prefix.to_tuple()[1])
    torch.testing.assert_close(step.logits, model(ids).logits[:, -1:], atol=1e-5, rtol=1e-4)


def test_streamed_descriptor_activation_qdq_and_shared_path(tmp_path):
    import json
    from accuracy_checker.deepseek_v41 import _MoE
    c = tiny_config()
    state, descriptor = {}, {}
    for key, shape in [("w1", (8, 16)), ("w2", (16, 8)), ("w3", (8, 16))]:
        base = "layers.1.ffn.experts.0." + key
        state[base + ".weight"] = torch.ones(shape, dtype=torch.int8)
        state[base + ".weight_scale"] = torch.full((shape[0], 1), .125)
        descriptor[base + ".weight"] = "W8A8_DYNAMIC"
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "quant_model_description.json").write_text(json.dumps(descriptor))
    moe = _MoE(c, 1, _Store(tmp_path))
    events = []

    def qdq(x, scheme, key):
        events.append((scheme, key))
        return x / 2.

    moe.activation_qdq = qdq
    x = torch.full((3, 16), .5)
    route = torch.tensor([.1, .25, .9])
    actual = moe._stream(0, x, route)
    assert events == [("W8A8_DYNAMIC", "layers.1.ffn.experts.0." + stage + ".weight")
                      for stage in ("w1", "w3", "w2")]
    value = F.silu(torch.tensor(.5)) * .5 * route / 2.
    torch.testing.assert_close(actual, value[:, None].expand_as(x))
