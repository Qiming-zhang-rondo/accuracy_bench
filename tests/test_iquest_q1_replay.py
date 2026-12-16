from copy import deepcopy

import pytest
import torch
from safetensors.torch import save_file

from accuracy_checker.iquest_experts import load_iquest_expert
from accuracy_checker.iquest_q1 import IQuestQ1Config, IQuestQ1DecoderLayer
from accuracy_checker.layer1_block_compare import ShardedBlockComparator
from accuracy_checker.model_loader import ShardWeightReader
from accuracy_checker.model_structure import build_replay_attention_mask, validate_iquest_pair_configs
from accuracy_checker.subgraph_locate import (
    _capture_subgraph_outputs, _compute_flip_rates, _patch_subgraph, detect_model_type, get_subgraph_names,
)


def tiny_config():
    return IQuestQ1Config(
        hidden_size=8, head_dim=4, rotary_dim=2, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=2, first_layers_types=["full_attention"], last_layers_types=["sliding_attention"],
        num_hybrid_layers_block=0, sliding_window=2, num_experts=3, num_experts_per_tok=2,
        vocab_size=16, intermediate_size=3, dense_intermediate_size=8,
    )


@pytest.mark.parametrize("quantized", [False, True])
def test_iquest_streaming_selected_experts_match_eager(tmp_path, quantized):
    torch.manual_seed(17)
    layer = IQuestQ1DecoderLayer(tiny_config(), 1)
    x = torch.randn(2, 5, 8)
    prefix = "model.layers.1.mlp.experts"
    rows = (layer.mlp.experts.fc, layer.mlp.experts.proj)
    weights, descriptor = {}, {}
    for name, fused, param in zip(("fc", "proj"), ("w13_weight", "w2_weight"), rows):
        if quantized:
            key = f"{prefix}.routed_experts.{fused}"
            weights[key] = torch.randint(-8, 8, param.shape, dtype=torch.int8)
            weights[key + "_scale"] = torch.rand(*param.shape[:2], 1)
            descriptor[key] = "W8A8_DYNAMIC"
            with torch.no_grad():
                param.copy_(weights[key].float() * weights[key + "_scale"])
        else:
            with torch.no_grad():
                param.normal_()
            weights[f"{prefix}.{name}"] = param.detach().clone()
    save_file(weights, tmp_path / "shard.safetensors")
    reader = ShardWeightReader(str(tmp_path), dict.fromkeys(weights, "shard.safetensors"))
    checker = object.__new__(ShardedBlockComparator)
    checker.dtype, checker.activation_quant = torch.float32, False
    try:
        expected = layer.mlp(x)
        actual = checker._moe_forward_chunked(
            layer, x, ["cpu"], 1, 1, reader, descriptor or None, quantized,
        )
        torch.testing.assert_close(actual, expected)
        if quantized:
            with pytest.raises(ValueError, match="missing quantization descriptor"):
                load_iquest_expert(reader, prefix, 0, {}, torch.float32, num_experts=3)
    finally:
        reader.close()


def test_iquest_replay_patch_boundaries_and_semantic_config():
    config = tiny_config()
    quant = deepcopy(config)
    quant.sliding_window += 1
    with pytest.raises(ValueError, match="sliding_window"):
        validate_iquest_pair_configs(config, quant)
    validate_iquest_pair_configs(config, deepcopy(config))
    h = torch.randn(1, 7, 8)
    for i in range(2):
        layer = IQuestQ1DecoderLayer(config, i)
        for param in layer.parameters():
            torch.nn.init.normal_(param, std=0.2)
        assert detect_model_type(layer) == "iquest_q1"
        assert build_replay_attention_mask(layer, h) is None
        names = get_subgraph_names("iquest_q1", layer)
        kwargs = {"position_ids": torch.arange(h.shape[1]).unsqueeze(0)}
        ref = _capture_subgraph_outputs(layer, h, names, kwargs)
        assert all(key in ref for key in names)
        for name in names:
            actual = _patch_subgraph(layer, h, name, ref[name], kwargs)
            torch.testing.assert_close(actual, layer(h, **kwargs))
        if i == 1:
            assert ref["mlp.router.__indices"].shape[-1] == config.num_experts_per_tok
            assert _compute_flip_rates(names, ref, ref) == (None, 0.0)


def test_iquest_fused_mxfp8_weights_scales_and_activation_qdq(tmp_path):
    from torch.nn import functional as F
    from accuracy_checker.mxfp8_fake_quant import mxfp8_fake_quant_per_block

    torch.manual_seed(19)
    prefix = "model.layers.1.mlp.experts"
    stem = prefix + ".routed_experts."
    desc, tensors, expected_w = {}, {}, []
    for name, rows in (("w13_weight", 64), ("w2_weight", 32)):
        key = stem + name
        payload = torch.randn(3, rows, 32).to(torch.float8_e4m3fn)
        scales = torch.randint(123, 127, (3, rows, 1), dtype=torch.uint8)
        tensors[key], tensors[key + "_scale"] = payload, scales
        desc[key] = "W8A8_MXFP8"
        expected_w.append(payload[2].float() * torch.exp2(scales[2].float() - 127.0))
    save_file(tensors, tmp_path / "mx.safetensors")
    reader = ShardWeightReader(str(tmp_path), dict.fromkeys(tensors, "mx.safetensors"))
    checker = object.__new__(ShardedBlockComparator)
    checker.dtype = torch.float32
    checker.activation_quant = True
    checker.activation_quant_type = "AUTO"
    x = torch.randn(3, 32)
    layer = IQuestQ1DecoderLayer(tiny_config(), 1)
    try:
        actual = load_iquest_expert(reader, prefix, 2, desc, torch.float32, num_experts=3)
        for projection, expected in zip(actual, expected_w):
            torch.testing.assert_close(projection, expected, rtol=0, atol=0)
        replay = checker._streaming_expert_forward(
            2, x, "cpu", prefix, reader, desc, True, False, layer.mlp, apply_activation_quant=True,
        )
        gate, up = F.linear(mxfp8_fake_quant_per_block(x), expected_w[0]).chunk(2, dim=-1)
        expected = F.linear(mxfp8_fake_quant_per_block(F.silu(gate) * up), expected_w[1])
        torch.testing.assert_close(replay, expected)
        del reader.weight_map[stem + "w13_weight_scale"]
        with pytest.raises(ValueError, match="E8M0"):
            load_iquest_expert(reader, prefix, 2, desc, torch.float32, num_experts=3)
    finally:
        reader.close()


@pytest.mark.parametrize("storage", ["e4m3", "bytes", "native_scale_inv"])
def test_iquest_linear_mxfp8_descriptor_drives_activation_qdq(tmp_path, storage):
    from torch.nn import functional as F
    from accuracy_checker.iquest_q1 import IQuestQ1ForCausalLM
    from accuracy_checker.model_loader import _load_msslim_quant_param
    from accuracy_checker.mxfp8_fake_quant import mxfp8_fake_quant_per_block

    cfg = tiny_config()
    cfg.hidden_size = 64
    cfg.save_pretrained(tmp_path)
    model = IQuestQ1ForCausalLM(cfg)
    proj = model.model.layers[0].self_attn.q_proj
    key = "model.layers.0.self_attn.q_proj.weight"
    desc = {key: "W8A8_MXFP8"}
    rng = torch.Generator().manual_seed(38)
    weight = torch.randn(proj.weight.shape, generator=rng).to(torch.float8_e4m3fn)
    scales = torch.randint(123, 129, (proj.out_features, 2), dtype=torch.uint8, generator=rng)
    tensors = {key: weight.view(torch.uint8) if storage == "bytes" else weight,
               key + "_scale": scales}
    if storage == "native_scale_inv":
        tensors[key + "_scale_inv"] = torch.tensor([[.5]])
    save_file(tensors, tmp_path / "q.safetensors")
    reader = ShardWeightReader(str(tmp_path), dict.fromkeys(tensors, "q.safetensors"))
    try:
        assert _load_msslim_quant_param(key, proj.weight, reader, desc, torch.float32, False, False)
    finally:
        reader.close()
    native = storage == "native_scale_inv"
    assert proj.weight._acc_quant_type == ("FP8_E4M3" if native else "W8A8_MXFP8")
    decoded = weight.float() * (.5 if native else torch.exp2(scales.float() - 127).repeat_interleave(32, 1))
    torch.testing.assert_close(proj.weight, decoded)
    path = str(tmp_path)
    checker = ShardedBlockComparator(path, path, None, ref_device="cpu", quant_device="cpu",
                                     activation_quant=True, verbose=False)
    checker._quant_quant_desc = desc
    checker._register_quant_activation_hooks(model, [0])
    assert len(checker._activation_hooks) == (0 if native else 1)
    x = torch.randn(4, cfg.hidden_size, generator=rng)
    torch.testing.assert_close(proj(x), F.linear(x if native else mxfp8_fake_quant_per_block(x), decoded))
