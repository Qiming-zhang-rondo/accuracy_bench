"""LM Head negative controls and L1-to-L2 run provenance."""
import json

import pytest
import torch
from safetensors.torch import save_file

from accuracy_checker import cache
from accuracy_checker.lm_head_quant import install_lm_head_qdq, probe_lm_head, resolve_lm_head


def _model():
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 2, bias=False)
    model.lm_head.weight.data.copy_(torch.eye(2))
    return model


@pytest.mark.parametrize("scale,offset", [([0.], [0.]), ([float("nan")], [1.]),
                                          ([.25, .25], [0.]), ([.25], [.5]), ([.25], None)])
def test_missing_or_invalid_static_params_never_become_dynamic(tmp_path, scale, offset):
    state = {"lm_head.input_scale": torch.tensor(scale)}
    if offset is not None:
        state["lm_head.input_offset"] = torch.tensor(offset)
    save_file(state, tmp_path / "model.safetensors")
    desc = {"lm_head.weight": "W8A8"}
    with pytest.raises(ValueError, match="input_scale|input_offset"):
        resolve_lm_head(_model(), desc, mode="on", model_path=tmp_path)
    info = resolve_lm_head(_model(), desc, enabled=True, model_path=tmp_path)
    assert info["activation_type"] is None
    assert "input_offset" in info["reason"]


def test_static_offset_round_and_clip(tmp_path):
    model = _model()
    (tmp_path / "quant_model_description.json").write_text(json.dumps({"lm_head.weight": "W8A8"}))
    save_file({"lm_head.input_scale": torch.tensor(.25), "lm_head.input_offset": torch.tensor(3.)},
              tmp_path / "model.safetensors")
    handle, info = install_lm_head_qdq(model, tmp_path, mode="on")
    x = torch.tensor([[1000., -1000.], [.125, -.125]])
    try:
        y = model.lm_head(input=x)
    finally:
        handle.remove()
    torch.testing.assert_close(y, torch.tensor([[31., -32.75], [.25, -.25]]))
    assert info["activation_type"] == "W8A8_STATIC"
    torch.testing.assert_close(model.lm_head(x), x)


@pytest.mark.parametrize("desc", [{}, {"lm_head.weight": "FLOAT"}, {"lm_head.weight": "W8A16"},
                                  {"embed_tokens.weight": "W8A8_DYNAMIC"}])
def test_no_activation_inference_from_embedding_or_weight_only(desc):
    assert resolve_lm_head(_model(), desc, enabled=True)["activation_type"] is None
    with pytest.raises(ValueError, match="LM Head"):
        resolve_lm_head(_model(), desc, mode="on")


def test_probe_rotation_and_zero_baseline():
    x, w = torch.tensor([[[1., -1.]]]), torch.eye(2)
    info = probe_lm_head(x, w, w, x, x, first_position=9, activation_applied=False)
    assert info["patch_recovery"] is None
    info = probe_lm_head(x, w, w, x, -x, first_position=9, activation_applied=True, rotated=True)
    assert "patch_recovery" not in info and "weights" not in info
    assert info["skipped_reason"] and info["activation"]["first_flip_position"] == 9
    info = probe_lm_head(x, -w, w, x, x / 2, first_position=9, activation_applied=True)
    assert info["patch_recovery"] == pytest.approx(-3.)


def test_cached_head_requires_same_l1_run_and_layer(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_cache_dir_override", str(tmp_path))
    key = ("ref", "quant", "prompt", "dequantize")
    row = {"cache_run_id": "A", "layer_idx": 5}
    head = {"probe": {"patch_recovery": .8}}
    cache.save_latest_l1_cache_manifest(*key, [5], run_id="A", lm_head=head)
    assert cache.cached_lm_head(*key, [row]) == dict(head, source="l1_cache", run_id="A")
    assert cache.cached_lm_head(*key, [row, dict(row, layer_idx=4)]) is None
    assert cache.cached_lm_head(*key, [dict(row, cache_run_id=None)]) is None
    cache.save_latest_l1_cache_manifest(*key, [5], run_id="B", lm_head=head)
    assert cache.cached_lm_head(*key, [row]) is None
    cache.save_latest_l1_cache_manifest(*key, [5])
    assert cache.cached_lm_head(*key, [row]) is None
