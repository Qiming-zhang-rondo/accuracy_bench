"""Verify checkpoint loading, streaming and cross-shard state with real tiny models."""
import json

import pytest
import torch
from safetensors.torch import save_file

from accuracy_checker import cache
from accuracy_checker.inference_check import hf_inference_check
from accuracy_checker.layer1_block_compare import ShardedBlockComparator
from accuracy_checker.model_evidence import describe_checkpoint
from accuracy_checker.subgraph_locate import diagnose_layer
from accuracy_checker.model_structure import get_model_components
from accuracy_checker.replay_provider import ReplayProvider
from accuracy_checker.text_adapters import K31, V41, load_text_backbone, validate_pair
from tests.test_deepseek_v41 import _model as tiny_v41
from tests.test_kimi_k31 import _tiny as tiny_k31, tiny_raw


class _Tokenizer:
    def decode(self, ids, **kwargs):
        return str(ids)

    def convert_ids_to_tokens(self, ids):
        return str(ids)


def _checkpoint(tmp_path, family):
    if family == V41:
        model = tiny_v41()
        raw = {"model_type": V41, "architectures": ["DeepseekV41ForCausalLM"],
               "text_config": {**model.config.to_dict(), "model_type": "deepseek_v41_text"}}
    else:
        model = tiny_k31()
        raw = tiny_raw()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    return model


@pytest.mark.parametrize("family", [K31, V41])
@torch.no_grad()
def test_streaming_l1_and_l2_preserve_decoder_state(family, tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_cache_dir_override", str(tmp_path / "cache"))
    path = str(tmp_path)
    original = _checkpoint(tmp_path, family)
    ids = torch.tensor([[3, 7, 2, 4, 5, 9, 8]])
    layers = get_model_components(original).layers
    outputs = []
    def record(module, args, output):
        outputs.append(output[0] if isinstance(output, tuple) else output)
    for layer in layers:
        layer.register_forward_hook(record)
    expected = original(ids).logits
    comp = ShardedBlockComparator(
        path, path, _Tokenizer(), ref_device="cpu", quant_device="cpu", dtype=torch.float32,
        cache_top_k=len(layers), use_fake_quant=False, compare_mode="grouped_dual", verbose=False,
    )
    report = comp.compare_ids(ids, layers_per_shard=1, activation_profile=True)
    assert len(report.results) == len(layers) + 1
    assert report.logits_data is not None, report.logits_error
    assert all(row.activation_profile for row in report.results[1:])
    assert report.logits_data.token_positions == list(range(ids.size(1)))
    assert [row[0].token_id for row in report.logits_data.ref_topk] == expected[0].argmax(-1).tolist()
    prob = expected[0].softmax(-1)
    for i, row in enumerate(report.logits_data.ref_topk):
        for item in row:
            assert item.ref_prob == pytest.approx(prob[i, item.token_id].item(), abs=1e-6)
    provider = ReplayProvider(path, path, dtype=torch.float32, verbose=False)
    for i in (1, len(layers) - 1):
        ref, quant = [torch.load(f, weights_only=True) for f in comp._cache_entries_this_run[i]]
        handle = provider.get_layer_handle(
            i, "cpu", "cpu", ref_hidden_override=ref["hidden_states"],
            quant_hidden_override=quant["hidden_states"], input_ids_override=ids,
            ref_layer_state_override=ref["layer_state"], quant_layer_state_override=quant["layer_state"],
        )
        for _ in range(2):
            torch.testing.assert_close(handle.forward_ref(handle.ref_hidden), outputs[i])
            torch.testing.assert_close(handle.forward_quant(handle.quant_hidden), outputs[i])
        # Force nonzero upstream error even though the two checkpoints match.
        handle.quant_hidden = handle.quant_hidden + 0.07
        result = diagnose_layer(handle)
        assert result["model_type"] == family
        assert result["baseline_l2"] > 0
        assert result["input_recovery"] == pytest.approx(1, abs=1e-4)
        assert result["subgraphs"]["self_attn"] is not None
        assert result["subgraphs"]["mlp" if family == V41 else "block_sparse_moe"] is not None
        handle.cleanup()
    provider.close()


@pytest.mark.parametrize("family", [K31, V41])
@torch.no_grad()
def test_sparse_boundary_and_generation(family, tmp_path):
    model = _checkpoint(tmp_path, family)
    ids = torch.tensor([[3, 7, 2, 4, 5, 9, 8]])
    positions = [6, 1, 4]
    result = hf_inference_check(
        str(tmp_path), devices="cpu", dtype="float32", verbose=False,
        replay_input_ids=ids, replay_positions=positions,
    )
    assert result.token_positions == positions
    torch.testing.assert_close(result.logits, model(ids).logits[0, positions])
    loaded = load_text_backbone(str(tmp_path), torch.float32, ["cpu"], verbose=False)
    settings = dict(max_new_tokens=2, use_cache=False, do_sample=False)
    assert torch.equal(loaded.generate(ids, **settings), model.generate(ids, **settings))


def test_version_and_schedule_guard():
    with pytest.raises(ValueError, match="主干"):
        validate_pair({"model_type": "deepseek_v4"}, {"model_type": V41})
    changed = tiny_raw()
    changed["text_config"]["dsa_config"]["index_topk"] += 1
    with pytest.raises(ValueError, match="dsa_config"):
        validate_pair(tiny_raw(), changed)


def test_evidence_follows_text_schedule_and_excludes_draft_layers(tmp_path):
    _checkpoint(tmp_path, V41)
    ds = describe_checkpoint(str(tmp_path), "quant")
    assert ds["model_type"] == V41 and ds["text_model_type"] == "deepseek_v41_text"
    assert ds["attention"] == ["sliding_attention", "csa_ratio_2", "csa_ratio_2",
                               "csa_ratio_1", "csa_ratio_1"]
    assert ds["index_source_layer_ids"] == [1, 3, 4]
    assert ds["candidate_source_layer_id"] == 3 and ds["hc_mult"] == 2
    raw = tiny_raw()
    for kind, full in [(K31, "gated_dsa"), ("kimi_k3", "gated_mla")]:
        raw["model_type"] = kind
        if kind == "kimi_k3":
            raw.pop("architectures")
            raw["text_config"].pop("dsa_config")
        (tmp_path / "config.json").write_text(json.dumps(raw))
        k = describe_checkpoint(str(tmp_path), "ref")
        assert k["model_type"] == kind and k["text_model_type"] == "kimi_linear"
        assert k["attention"] == ["kda", full, "kda"]
        assert k["ffn"] == ["dense", "moe", "moe"]
        assert k["num_experts_per_tok"] == 2
