"""End-to-end LM head checks with a tiny, real Qwen4 decoder and PLE."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

from accuracy_checker import cache, logits_compare
from accuracy_checker.inference_check import (
    _hf_create_skeleton, _hf_load_weights, _hf_replay_logits, distribute_model,
)
from accuracy_checker.layer1_block_compare import ShardedBlockComparator
from accuracy_checker.lm_head_quant import install_lm_head_qdq
from accuracy_checker.model_loader import _initialize_rotary_modules
from tests.test_qwen4_exp import make_checkpoint


SCHEMES = ("W8A8", "W8A8_DYNAMIC", "W8A8_MXFP8", "W4A8_MXFP")


def _encode(x, scheme, *, activation=False):
    """Independent oracle: E2M1 weights use a codebook, both MX schemes use E4M3 inputs."""
    if scheme == "W8A8" and activation:
        # Signed per-tensor quantizer with an asymmetric zero point.
        q = (x * 32 - 7).round().clamp(-128, 127)
        return q, 1 / 32, (q + 7) / 32
    if scheme in ("W8A8", "W8A8_DYNAMIC"):
        scale = x.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).eps) / 127
        q = (x / scale).round().clamp(-128, 127).to(torch.int8)
        return q, scale, q.float() * scale
    blocks = x.unflatten(-1, (-1, 32))
    fp4 = scheme == "W4A8_MXFP" and not activation
    exponent = (blocks.abs().amax(-1).log2().floor() - (2 if fp4 else 8)).clamp(-127, 127)
    scale = torch.exp2(exponent).unsqueeze(-1)
    if fp4:
        levels = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
        code = ((blocks.abs() / scale).unsqueeze(-1) - levels).abs().argmin(-1)
        decoded = levels[code].copysign(blocks) * scale
        # Even input columns go into the low nibble, odd into the high nibble.
        nibbles = (code | (blocks.signbit().long() << 3)).flatten(-2)
        packed = (nibbles[:, ::2] | (nibbles[:, 1::2] << 4)).byte()
        return packed, (exponent + 127).byte(), decoded.flatten(-2)
    q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.flatten(-2), (exponent + 127).byte(), (q.float() * scale).flatten(-2)


@torch.no_grad()
def _case(tmp_path, scheme, *, perturb_embedding=False):
    _, tiny = make_checkpoint(tmp_path)
    cfg = tiny.config
    cfg.hidden_size = 64  # two separate MX scales per input row
    torch.manual_seed(73)
    official = hf.Qwen4ExpForCausalLM._from_config(cfg, attn_implementation="eager").eval()
    ids = torch.tensor([[3, 5, 7, 8, 22, 1, 3, 5]])
    ref, quant = tmp_path / "ref", tmp_path / "quant"
    for path in (ref, quant):
        cfg.save_pretrained(path)
    state = official.state_dict()
    save_file(state, ref / "model.safetensors")
    reference = official(ids, use_cache=False).logits[0]
    if perturb_embedding:
        # Inject an upstream error that swapping the head must not remove.
        official.model.embed_tokens.weight[3].neg_()
    x = official.model(ids, use_cache=False).last_hidden_state[0]
    w = state["lm_head.weight"]
    payload, scale, wq = _encode(w, scheme)
    params = {"lm_head.weight_scale": scale}
    if scheme == "W8A8":
        params = {"lm_head.input_scale": torch.tensor([1 / 32]),
                  "lm_head.input_offset": torch.tensor([-7.]),
                  "lm_head.quant_bias": (7 * payload.sum(-1)).int(),
                  "lm_head.deq_scale": (scale.flatten() / 32).view(torch.int32).long()}
    save_file({**state, "lm_head.weight": payload, **params}, quant / "model.safetensors")
    (quant / "quant_model_description.json").write_text(json.dumps({"lm_head.weight": scheme}))
    return SimpleNamespace(ref=str(ref), quant=str(quant), ids=ids, ref_logits=reference,
                           patched=F.linear(x, w), weights=F.linear(x, wq),
                           combined=F.linear(_encode(x, scheme, activation=True)[2], wq))


def _relative(a, b):
    return float((b - a).norm() / a.norm())


def _check_metric(metric, a, b, offset):
    assert metric["rel_l2"] == pytest.approx(_relative(a, b), abs=1e-6)
    cosine = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    assert metric["cosine"] == pytest.approx(cosine, abs=1e-6)
    flips = torch.where(a.argmax(-1) != b.argmax(-1))[0]
    assert metric["top1_flips"] == len(flips)
    assert metric["first_flip_position"] == (offset + int(flips[0]) if len(flips) else None)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("decoder,head,applied,upstream", [
    (False, "auto", False, False),
    (True, "auto", True, False),
    (False, "on", True, False),
    (True, "off", False, False),
    (False, "on", True, True),
])
def test_qwen_l1_head_logits_and_patch(tmp_path, monkeypatch, scheme, decoder, head, applied, upstream):
    monkeypatch.setattr(cache, "_cache_dir_override", str(tmp_path / "cache"))
    c = _case(tmp_path, scheme, perturb_embedding=upstream)
    comparator = ShardedBlockComparator(
        c.ref, c.quant, tokenizer=SimpleNamespace(decode=lambda ids: str(ids[0])),
        ref_device="cpu", quant_device="cpu", dtype=torch.float32, use_fake_quant=False,
        compare_mode="grouped_dual", verbose=False, activation_quant=decoder,
        lm_head_activation_quant=head, logits_max_positions=6,
    )
    with patch.object(logits_compare, "compare_logits", wraps=logits_compare.compare_logits) as compare:
        report = comparator.compare_ids(c.ids, layers_per_shard=1)
    assert not report.logits_error
    expected = c.combined if applied else c.weights
    assert not torch.allclose(c.weights, c.combined)
    # The last-token summary and full vocabulary rows must include the same QDQ.
    assert report.topk_result.quant_topk_ids == expected[-1].topk(10).indices.tolist()
    assert report.topk_result.quant_entropy == pytest.approx(
        torch.distributions.Categorical(logits=expected[-1]).entropy().item(), abs=1e-6)
    ref, quant = compare.call_args.args[:2]
    assert ref.token_positions == quant.token_positions == list(range(2, 8))
    torch.testing.assert_close(ref.logits, c.ref_logits[2:], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(quant.logits, expected[2:], atol=1e-6, rtol=1e-5)
    info = report.lm_head
    assert info["weight_type"] == scheme
    assert info["activation_applied"] is applied
    assert info["calls"] == int(applied)
    probe = info["probe"]
    assert (probe["positions"], probe["first_position"], probe["last_position"]) == (6, 2, 7)
    _check_metric(probe["weights"], c.patched[2:], c.weights[2:], 2)
    _check_metric(probe["combined"], c.patched[2:], expected[2:], 2)
    if applied:
        _check_metric(probe["activation"], c.weights[2:], c.combined[2:], 2)
    else:
        assert probe["activation"] is None
    base = _relative(c.ref_logits[2:], expected[2:])
    residual = _relative(c.ref_logits[2:], c.patched[2:])
    assert probe["baseline_rel_l2"] == pytest.approx(base, abs=1e-6)
    assert probe["patch_rel_l2"] == pytest.approx(residual, abs=1e-6)
    assert probe["patch_recovery"] == pytest.approx(1 - residual / base, abs=1e-5)
    if upstream:
        assert probe["patch_recovery"] < 0.5
    else:
        assert probe["patch_recovery"] == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["dual", "grouped_dual"])
def test_qwen_topk_without_full_logits_still_applies_qdq(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(cache, "_cache_dir_override", str(tmp_path / "cache"))
    c = _case(tmp_path, "W8A8_DYNAMIC")
    comparator = ShardedBlockComparator(
        c.ref, c.quant, tokenizer=SimpleNamespace(decode=lambda ids: str(ids[0])),
        ref_device="cpu", quant_device="cpu", dtype=torch.float32, use_fake_quant=False,
        compare_mode=mode, verbose=False, lm_head_activation_quant="on", collect_full_logits=False,
    )
    report = comparator.compare_ids(c.ids, layers_per_shard=1)
    assert report.logits_data is None
    assert report.lm_head["calls"] == 1
    assert report.topk_result.quant_topk_ids == c.combined[-1].topk(10).indices.tolist()
    assert report.topk_result.quant_entropy == pytest.approx(
        torch.distributions.Categorical(logits=c.combined[-1]).entropy().item(), abs=1e-6)


@pytest.mark.parametrize("scheme", SCHEMES)
@torch.no_grad()
def test_qwen_boundary_head_replay_and_cached_decode(tmp_path, scheme):
    c = _case(tmp_path, scheme)
    model, is_quant, streaming = _hf_create_skeleton(c.quant, torch.float32, False)
    distribute_model(model, ["cpu"])
    _hf_load_weights(model, c.quant, torch.float32, ["cpu"], is_quant, False, streaming, False)
    _initialize_rotary_modules(model)
    model.eval()
    handle, info = install_lm_head_qdq(model, c.quant, mode="on")
    positions = [7, 2, 5]
    try:
        actual = _hf_replay_logits(model, c.ids, positions, "cpu", verbose=False)
        torch.testing.assert_close(actual.logits, c.combined[positions], atol=1e-6, rtol=1e-5)
        prefill = model(c.ids[:, :-1], use_cache=True)
        cache_key = "cache" if hasattr(hf, "create_compression_mask") else "past_key_values"
        step = model(c.ids[:, -1:], use_cache=True, **{cache_key: prefill[cache_key]})
        torch.testing.assert_close(prefill.logits[0], c.combined[:-1], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(step.logits[0, -1], c.combined[-1], atol=1e-6, rtol=1e-5)
        assert info["calls"] == 3
    finally:
        handle.remove()
    restored = _hf_replay_logits(model, c.ids, positions, "cpu", verbose=False)
    torch.testing.assert_close(restored.logits, c.weights[positions], atol=1e-6, rtol=1e-5)
