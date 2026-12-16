import pytest
import torch

from accuracy_checker.subgraph_locate import _resolve_l2_activation_config


def test_l2_inherits_l1_activation_settings_and_rejects_conflicts():
    cache = {"replay_config": {
        "activation_quant": True,
        "activation_quant_type": "AUTO",
        "activation_quant_backend": "auto",
        "activation_quant_group_size": 128,
        "device_type": "npu",
        "dtype": "torch.bfloat16",
    }}
    resolve = _resolve_l2_activation_config
    assert resolve(cache, None, "AUTO", "auto", 128, torch.bfloat16, "npu:1") == (True, "AUTO", "auto", 128)
    with pytest.raises(ValueError, match="device types"):
        resolve(cache, None, "AUTO", "auto", 128, torch.bfloat16, "cpu")
    with pytest.raises(ValueError, match="settings differ"):
        resolve(cache, True, "AUTO", "torch", 128, torch.bfloat16, "npu:1")
    with pytest.raises(ValueError, match="dtype mismatch"):
        resolve(cache, None, "AUTO", "auto", 128, torch.float32, "npu:1")


def test_l2_legacy_cache_requires_explicit_activation_setting(caplog):
    with pytest.raises(ValueError, match="specify --l2_activation_quant"):
        _resolve_l2_activation_config({}, None, "AUTO", "auto", 128, torch.float32, "cpu")
    result = _resolve_l2_activation_config({}, True, "AUTO", "torch", 128, torch.float32, "cpu")
    assert result == (True, "AUTO", "torch", 128)
    assert "cannot be verified" in caplog.text


def test_l2_rejects_activation_for_unquantized_cache():
    cache = {"replay_config": {"activation_quant": False, "dtype": "torch.float32"}}
    with pytest.raises(ValueError, match="does not match"):
        _resolve_l2_activation_config(cache, True, "AUTO", "auto", 128, torch.float32, "cpu")


def test_ambiguous_exact_cache_does_not_choose_arbitrary_input(tmp_path):
    from accuracy_checker.subgraph_locate import _try_cache_match

    for sequence in (4, 8):
        path = tmp_path / f"model_prompt_s{sequence}_L3_ref_4_2_dequantize.pt"
        torch.save(torch.randn(1, sequence, 2), path)
    with pytest.raises(ValueError, match="Ambiguous L1 caches"):
        _try_cache_match(str(tmp_path) + "/", "model", "prompt", 3, "ref", "dequantize", "cpu")


def test_non_iquest_dense_l2_activation_installs_and_cleans_hooks(monkeypatch):
    from types import SimpleNamespace
    from accuracy_checker import layer1_block_compare
    from accuracy_checker.replay_provider import ReplayProvider

    events = []
    class Comparator:
        def __init__(self, *args, **kwargs):
            pass
        def _register_quant_activation_hooks(self, model, layers):
            events.append(("register", layers))
        def _clear_activation_quant_hooks(self):
            events.append(("cleanup",))

    monkeypatch.setattr(layer1_block_compare, "ShardedBlockComparator", Comparator)
    provider = object.__new__(ReplayProvider)
    provider.ref_model_path = provider.quant_model_path = "unused"
    provider.dtype = torch.float32
    provider.verbose = False
    provider.quant_layers = [torch.nn.Linear(2, 2)]
    provider.ref_layers = [torch.nn.Linear(2, 2)]
    provider.quant_model = torch.nn.Sequential(provider.quant_layers[0])
    provider.quant_desc = {}
    provider.quant_reader = provider.ref_reader = SimpleNamespace()
    provider.ref_quant_desc = None
    provider.ref_is_quant = provider.ref_is_ct = provider.is_quant = provider.is_ct = False
    cleanup = provider.install_activation_quant(0, "cpu", "cpu", "AUTO", "torch", 128)
    cleanup()
    assert events == [("register", [0]), ("cleanup",)]
