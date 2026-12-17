"""Check Qwen4 PLE diagnostics through the same cached entry point as --mode l2."""
import json
from shutil import copyfile
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
from tests.test_qwen4_exp import checkpoint
from accuracy_checker import cache
from accuracy_checker.layer1_block_compare import ShardedBlockComparator
from accuracy_checker.subgraph_locate import (
    _classify_subgraph_quant_type, _rotate_subgraph_output, diagnose_layers,
    get_subgraph_names,
)


@pytest.mark.parametrize("base, suffix, scheme", [
    ("model.language_model.layers.1", ".shard_0.quant_type", "INT8_SYM"),
    ("model.layers.1", ".quant_type", "INT8_SYM"),
    ("model.language_model.layers.1", ".shard_1.weight", "W8A8_MXFP8"),
    ("model.layers.1", ".weight", "FLOAT"),
    ("model.layers.1", ".weight", "FP8"),
])
def test_ple_quant_type_ignores_other_layers_and_scale_tensors(base, suffix, scheme):
    table = base + ".ple.ple_embedding.ngram_embedding"
    desc = {
        table + suffix: scheme,
        table + ".weight_scale": "FLOAT",
        table.replace("layers.1.", "layers.10.") + ".weight": "W8A8_DYNAMIC",
        base + ".ple.value_proj.weight": "FLOAT",
    }
    assert _classify_subgraph_quant_type(desc, 1, "ple.ple_embedding") == scheme
    assert _classify_subgraph_quant_type(desc, 1, "ple") == scheme
    assert _classify_subgraph_quant_type(desc, 0, "ple") == "UNKNOWN"


def test_ple_lookup_is_fine_only_and_uses_embedding_space(checkpoint):
    _, official = checkpoint
    layer = official.model.layers[0]
    assert "ple.ple_embedding" not in get_subgraph_names("qwen4_exp", layer)
    assert "ple" not in get_subgraph_names("qwen4_exp", official.model.layers[1], mla_fine=True)
    # Same embedding width as the model's residual rotation is coincidental.
    features = torch.randn(1, 2, 16)
    actual, patchable = _rotate_subgraph_output(features, "ple.ple_embedding", None, -torch.eye(16))
    assert patchable
    torch.testing.assert_close(actual, features)


def _split_experts(state):
    for key in list(state):
        if key.endswith(("experts.gate_up_proj", "experts.down_proj")):
            base, kind = key.rsplit(".", 1)
            names = ["gate_proj", "up_proj"] if kind == "gate_up_proj" else ["down_proj"]
            for idx, expert in enumerate(state.pop(key)):
                for name, weight in zip(names, expert.chunk(len(names))):
                    state[f"{base}.{idx}.{name}.weight"] = weight.contiguous()


@pytest.mark.parametrize("layout", ["split", "packed", "metadata_only"])
def test_l1_to_l2_ple_patch_rescues_table_only_error(checkpoint, monkeypatch, layout):
    path, _ = checkpoint
    monkeypatch.setattr(cache, "_cache_dir_override", str(path / "cache"))
    quant = path / "quant"
    quant.mkdir()
    copyfile(path / "config.json", quant / "config.json")
    state = load_file(str(path / "model.safetensors"))
    desc = {}
    if layout == "split":
        _split_experts(state)
    for key in list(state):
        if ".ple_embedding.ngram_embedding." not in key:
            continue
        base = key.removesuffix(".weight")
        groups = state[key].unflatten(-1, (-1, 4))
        scale = groups.abs().amax(-1).clamp_min(1e-8) / 127
        state[key] = (groups / scale.unsqueeze(-1)).round().to(torch.int8).flatten(-2)
        state[base + ".scale"] = scale
        desc[base + ".quant_type"] = "INT8_SYM"
    save_file(state, str(quant / "model.safetensors"))
    if layout != "metadata_only":
        (quant / "quant_model_description.json").write_text(json.dumps(desc))

    comparator = ShardedBlockComparator(
        str(path), str(quant), tokenizer=SimpleNamespace(decode=lambda ids: str(ids[0])),
        ref_device="cpu", quant_device="cpu", dtype=torch.float32, compare_mode="grouped_dual",
        use_fake_quant=False, cache_top_k=2, verbose=False,
    )
    ids = torch.tensor([[3, 4, 7, 8, 9]])
    comparator.compare_ids(ids, cache_prompt="test", layers_per_shard=1)
    # L1 saves all four streams, so the cache width is 64 rather than 16.
    row, = diagnose_layers(str(path), str(quant), [0], prompt="test", ref_device="cpu",
                           quant_device="cpu", dtype=torch.float32, mla_fine=True)
    assert row["baseline_l2"] > 0
    for name in ("ple", "ple.ple_embedding"):
        assert row["subgraph_quant_types"][name] == "INT8_SYM"
        assert row["subgraphs"][name] == pytest.approx(1.0)
    assert row["subgraph_rotberr"]["ple.ple_embedding"] > 0
