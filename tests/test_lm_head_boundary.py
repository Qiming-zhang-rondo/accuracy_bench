"""Boundary hook placement, quant/ref isolation and capture fidelity on CPU."""
import json

import pytest
import torch

from accuracy_checker import boundary_check as bc, inference_check as ic
from tests.test_sampling_trace import Tokenizer, model


@pytest.fixture
def loaded_head(model, tmp_path, monkeypatch):
    # Use one shared instance to make any stray quant hook observable on ref.
    # Both sides have identical dequantized weights; only the input QDQ differs.
    (tmp_path / "quant_model_description.json").write_text(
        json.dumps({"lm_head.weight": "W8A8_DYNAMIC"})
    )
    monkeypatch.setattr(ic, "_load_standard_hf_backbone", lambda *a: (model, Tokenizer()))
    monkeypatch.setattr(bc, "_boundary_check_tokenizer", lambda *a: None)
    monkeypatch.setattr(bc, "_captured_display_tokenizer", lambda *a: Tokenizer())
    with torch.no_grad():
        weight = model.lm_head.weight
        scale = weight.abs().amax(-1, keepdim=True) / 127
        model.lm_head.weight = torch.nn.Parameter((weight / scale).round() * scale)
        ids = torch.tensor([[1, 2, 3]])
        hidden = model.transformer(ids, use_cache=False).last_hidden_state
        xscale = hidden.abs().amax(-1, keepdim=True) / 127
        qdq = (hidden / xscale).round() * xscale
        expected = torch.nn.functional.linear(qdq, model.lm_head.weight)
        original = model(ids, use_cache=False).logits
    assert (expected - original).abs().max() > 1e-5
    return model, ids, original, expected


def test_generation_traces_qdq_once_per_step_and_keeps_ref_unmodified(loaded_head, tmp_path):
    model, _, original, expected = loaded_head
    result = bc.run_boundary(
        str(tmp_path), ref_model_path=str(tmp_path), prompt="hello", devices="cpu",
        dtype="float32", num_runs=3, concurrency=2, max_new_tokens=2, sampling_trace_steps=2,
        lm_head_activation_quant="on", activation_quant_backend="torch",
    )
    assert result.boundary_result != bc.INVALID_RUN, result.limitations
    info = result.evidence["lm_head"]
    assert info["activation_applied"] and info["activation_type"] == "W8A8_DYNAMIC"
    assert info["calls"] == 4  # two batches, each prefill + one decode
    for side, scores in (("ref", original), ("quant", expected)):
        runs = result.evidence["transformers_run"][side]["runs"]
        assert len(runs) == 3
        for run in runs:
            step = run["sampling_trace"]["steps"][0]
            assert step["lm_head_vs_model_logits"]["equal"]
            for row in step["stages"]["lm_head"]["top"]:
                assert row["logit"] == pytest.approx(scores[0, -1, row["id"]].item(), abs=1e-6)
    assert not model.lm_head._forward_pre_hooks
    json.dumps(result.evidence, allow_nan=False)


@pytest.mark.parametrize("mode", ["auto", "off", "on"])
def test_intermittent_compares_exact_pre_sampler_logits(loaded_head, tmp_path, mode):
    model, ids, original, expected = loaded_head
    positions = [2, 0]
    target = expected if mode == "on" else original
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps({
        "input_ids": ids.tolist(), "token_positions": positions,
        "logits": target[0, positions].tolist(),
    }))
    result = bc.run_boundary(
        str(tmp_path), devices="cpu", dtype="float32", boundary_issue_mode="intermittent",
        captured_logits_json=str(capture), lm_head_activation_quant=mode,
    )
    assert result.boundary_result == bc.INTERMITTENT_LOGITS_ALIGNED, result.limitations
    replay = result.evidence["captured_logits_replay"]
    assert replay["compared_positions"] == positions
    assert replay["max_abs_diff"] < 1e-6
    info = result.evidence["lm_head"]
    assert info["activation_applied"] == (mode == "on")
    assert info["calls"] == int(mode == "on")
    assert not model.lm_head._forward_pre_hooks
    json.dumps(result.evidence, allow_nan=False)


@pytest.mark.parametrize("bypass", [False, True])
def test_invalid_or_bypassed_head_never_claims_success(loaded_head, tmp_path, monkeypatch, bypass):
    model = loaded_head[0]
    if bypass:
        # Simulate a backend that directly reads the weight instead of calling the module.
        monkeypatch.setattr(ic, "_hf_run_generation", lambda *a, **kw: [])
    else:
        (tmp_path / "quant_model_description.json").write_text('{"lm_head.weight": "FLOAT"}')
    result = bc.run_boundary(str(tmp_path), devices="cpu", prompt="test", lm_head_activation_quant="on")
    assert result.boundary_result == bc.INVALID_RUN
    assert "LM Head" in result.evidence["error"]
    assert not result.evidence["lm_head"]["activation_applied"]
    assert not model.lm_head._forward_pre_hooks


def test_cleanup_after_replay_failure(loaded_head, tmp_path):
    model = loaded_head[0]
    with pytest.raises(ValueError, match="position outside"):
        ic.hf_inference_check(str(tmp_path), devices="cpu", replay_input_ids=[1, 2],
                              replay_positions=[4], lm_head_activation_quant="on")
    assert not model.lm_head._forward_pre_hooks
