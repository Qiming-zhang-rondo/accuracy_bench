"""Main-decoder math and indexed checkpoint contract for IQuest-Q1."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from accuracy_checker.iquest_q1 import IQuestQ1Config, IQuestQ1ForCausalLM
from accuracy_checker.model_loader import (
    ShardWeightReader,
    build_weight_index,
    create_model_skeleton,
    dequantize_weight_mxfp8,
    load_layer_weights_indexed,
)


def tiny_config():
    return IQuestQ1Config(
        vocab_size=24,
        hidden_size=12,
        head_dim=6,
        rotary_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        first_layers_types=["full_attention"],
        last_layers_types=["sliding_attention"],
        num_hybrid_layers_block=0,
        num_experts=3,
        num_experts_per_tok=2,
        dense_intermediate_size=8,
        intermediate_size=7,
        sliding_window=2,
        eos_token_id=0,
        softmax_scale=0.35,
    )


def model_with_weights():
    torch.manual_seed(12)
    model = IQuestQ1ForCausalLM(tiny_config()).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.3)
    return model


@pytest.mark.parametrize("idx", [0, 1])
def test_query_dependent_sink_and_window_against_scalar_oracle(idx):
    attn = model_with_weights().model.layers[idx].self_attn
    x = torch.randn(1, 6, 12)
    pos = torch.arange(6)[None, :] + 17
    mask = torch.tensor([[False, True, True, True, True, True]])
    actual = attn(x, pos, mask)
    q = attn.q_norm(attn.q_proj(x).view(6, 4, 6))
    k = attn.k_norm(attn.k_proj(x).view(6, 2, 6))
    v = attn.v_proj(x).view(6, 2, 6)
    # Scalar complex rotations are independent of the batched implementation.
    theta = 1000000.0 if idx == 0 else 10000.0
    for t in range(6):
        for rows in (q[t], k[t]):
            for i in range(2):
                angle = (pos[0, t] / theta ** (i / 2.0)).float()
                a, b = rows[:, i].clone(), rows[:, i + 2].clone()
                rows[:, i] = a * angle.cos() - b * angle.sin()
                rows[:, i + 2] = b * angle.cos() + a * angle.sin()
    expected = torch.zeros_like(q)
    for t in range(6):
        start = max(1, t - 1) if idx == 1 else 1
        for head in range(4):
            kv_head = head // 2
            scores = k[start : t + 1, kv_head] @ q[t, head]
            sink = q[t, head] @ attn.sink_k[kv_head]
            probs = torch.cat((scores, sink[None])).mul(0.35).softmax(0)[:-1]
            expected[t, head] = probs @ v[start : t + 1, kv_head]
    torch.testing.assert_close(actual, attn.o_proj(expected.reshape_as(attn.q_proj(x))))


def test_post_first_residual_and_moe_against_expert_loop():
    model = model_with_weights()
    layer = model.model.layers[1]
    x = torch.randn(2, 5, 12)
    pos = torch.arange(5)[None, :]
    normed = layer.attention_norm(x)
    h = normed + layer.attn_out_norm(layer.self_attn(normed, pos)) * layer.attn_scale
    flat = layer.feed_forward_norm(h).reshape(-1, 12)
    expected = []
    for row in flat:
        logits = layer.mlp.router.weight @ row
        values, ids = logits.topk(2)
        result = torch.zeros_like(row)
        for expert, weight in zip(ids, values.softmax(0)):
            gate, up = (layer.mlp.experts.fc[expert] @ row).chunk(2)
            result += weight * (layer.mlp.experts.proj[expert] @ (F.silu(gate) * up))
        expected.append(result)
    torch.testing.assert_close(layer(x, pos), h + layer.ffn_scale * torch.stack(expected).reshape_as(h))


def test_padded_replay_and_shifted_label_loss():
    model = model_with_weights()
    ids = torch.tensor([[3, 6, 8, 11]])
    result = model(ids, use_cache=False, labels=ids)
    torch.testing.assert_close(result.loss, F.cross_entropy(result.logits[0, :-1], ids[0, 1:]))
    padded = torch.tensor([[0, 0, 3, 6, 8, 11], [3, 6, 8, 11, 0, 0]])
    output = model(padded, attention_mask=padded.ne(0), use_cache=False)
    torch.testing.assert_close(output.logits[0, 2:], result.logits[0])
    torch.testing.assert_close(output.logits[1, :4], result.logits[0])


def test_official_layout_roundtrip_meta_and_missing_required(tmp_path):
    m = model_with_weights()
    (tmp_path / "config.json").write_text(json.dumps(m.config.to_dict()))
    save_file(m.state_dict(), tmp_path / "model.safetensors")
    index = build_weight_index(str(tmp_path))
    reader = ShardWeightReader(str(tmp_path), index)
    model = create_model_skeleton(str(tmp_path), torch.float32, verbose=False)
    assert all(p.is_meta for p in model.parameters())
    for layers in ([], [0], [1], [-1]):
        load_layer_weights_indexed(model, str(tmp_path), layers, "cpu", torch.float32, index, reader)
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(model(ids, use_cache=False).logits, m(ids, use_cache=False).logits)
    del index["model.layers.1.self_attn.sink_k"]
    with pytest.raises(ValueError, match="sink_k"):
        load_layer_weights_indexed(model, str(tmp_path), [1], "cpu", torch.float32, index, reader)
    reader.close()


def test_mxfp8_payload_bytes_for_ordinary_attention_projection():
    payload = torch.tensor([0x38, 0xB8, 0x40, 0x00], dtype=torch.uint8).repeat(8)[None]
    scale = torch.tensor([[128]], dtype=torch.uint8)
    result = dequantize_weight_mxfp8(payload, scale, dtype=torch.float32)
    expected = torch.tensor([2.0, -2.0, 4.0, 0.0]).repeat(8)[None]
    torch.testing.assert_close(result, expected)
