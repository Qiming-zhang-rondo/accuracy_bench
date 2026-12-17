"""Small, real safetensors checkpoints for Qwen PLE table quantization."""
import json
from shutil import copyfile

import pytest
import torch
from safetensors.torch import load_file, save_file

from accuracy_checker.model_loader import ShardWeightReader, build_weight_index
from accuracy_checker.qwen4_exp import MMapNGramEmbedding


NAME = "model.layers.0.ple.ple_embedding.ngram_embedding"
MM_NAME = NAME.replace("model.", "model.language_model.")


def _encode(base, source, mode, group=16):
    group = group if mode == "INT8_SYM" else 32
    blocks = source.float().unflatten(-1, (-1, group))
    peak = blocks.abs().amax(-1)
    if mode == "INT8_SYM":
        scale = (peak / 127).clamp_min(1e-12)
        q = (blocks / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
        desc = {base + ".quant_type": mode}
        params = {base + ".scale": scale}
    else:
        exponent = (torch.floor(torch.log2(peak)) - 8).clamp(-127, 127)
        scale = torch.pow(2., exponent)
        q = (blocks / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        desc = {base + ".weight": mode, base + ".weight_scale": mode}
        params = {base + ".weight_scale": (exponent + 127).byte()}
    payload = q.flatten(1)
    return payload, params, desc, payload.float() * scale.repeat_interleave(group, dim=1)


def _table(path, rows, dtype=torch.float32):
    reader = ShardWeightReader(str(path), build_weight_index(str(path)))
    return MMapNGramEmbedding(reader, NAME, (rows, 64), dtype)


@pytest.mark.parametrize("mode", ["INT8_SYM", "W8A8_MXFP8"])
@pytest.mark.parametrize("sharded", [True, False])
def test_ple_gathers_matching_scale_rows_only(tmp_path, monkeypatch, sharded, mode):
    source = torch.randn(13, 64, generator=torch.Generator().manual_seed(12))
    source[0] = 0
    source[4, :32] *= 100
    data, scales, desc, expected = {}, {}, {}, []
    for i, source_part in enumerate(source.split([3, 6, 4]) if sharded else [source]):
        base = MM_NAME + (f".shard_{i}" if sharded else "")
        data[base + ".weight"], params, markers, decoded = _encode(base, source_part, mode)
        scales.update(params)
        desc.update(markers)
        expected.append(decoded)
    save_file(data, tmp_path / "part-weights.safetensors")
    save_file(scales, tmp_path / "part-scales.safetensors")
    if sharded:
        (tmp_path / "quant_model_description.json").write_text(json.dumps(desc))

    def forbid_full_table(*args):
        pytest.fail("Lookup must never use reader.get_tensor on the entire PLE table or grouped scales")
    monkeypatch.setattr(ShardWeightReader, "get_tensor", forbid_full_table)
    table = _table(tmp_path, 13, torch.bfloat16)
    assert table.quant_type == mode
    assert table.group_size == (16 if mode == "INT8_SYM" else 32)
    assert [part.scale_file for part in table.parts] == ["part-scales.safetensors"] * len(expected)
    ids = torch.tensor([[12, 3, 2, 8, 9], [0, 9, 3, 4, 12]]).T
    dense = torch.cat(expected)
    torch.testing.assert_close(table(ids), dense.bfloat16()[ids], rtol=0, atol=0)
    torch.testing.assert_close(table.lookup(ids, torch.float32), dense[ids], rtol=0, atol=0)
    assert table(ids[:0]).shape == (0, 2, 64)
    table.to_empty(device="meta")
    assert table.weight.device.type == "cpu"
    assert not table.state_dict()
    with pytest.raises(IndexError):
        table(torch.tensor([-1]))
    table.reader.close()


def test_shared_fp8_scalar_differs_from_mx(tmp_path):
    q = torch.arange(4 * 64).reshape(4, 64).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.003], dtype=torch.float32)
    save_file({NAME + ".shard_0.weight": q[:1], NAME + ".shard_1.weight": q[1:],
               NAME + ".weight_scale": scale}, tmp_path / "model.safetensors")
    table = _table(tmp_path, 4, torch.bfloat16)
    assert table.quant_type == "FP8" and table.group_size is None
    ids = torch.tensor([1, 0, 3])
    torch.testing.assert_close(table(ids), q.bfloat16()[ids] * scale.bfloat16(), rtol=0, atol=0)
    table.reader.close()


@pytest.mark.parametrize("bad", ["missing", "rows", "groups", "offset", "conflict", "mx_dtype", "mx_group"])
def test_invalid_ple_table_fails_before_decoder(tmp_path, bad):
    data = {NAME + ".weight": torch.ones(5, 64, dtype=torch.int8)}
    if bad != "missing":
        data[NAME + ".scale"] = torch.ones(4 if bad == "rows" else 5, 3 if bad == "groups" else 2)
    if bad == "offset":
        data[NAME + ".weight_offset"] = torch.zeros(5, 2)
    if bad == "conflict":
        (tmp_path / "quant_model_description.json").write_text(json.dumps({NAME + ".weight": "FLOAT"}))
    if bad.startswith("mx"):
        data = {NAME + ".weight": torch.ones(5, 64).to(torch.float8_e4m3fn),
                NAME + ".weight_scale": torch.ones(5, 2) if bad == "mx_dtype" else torch.ones(5, 4).byte()}
    save_file(data, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="PLE"):
        _table(tmp_path, 5)


@pytest.mark.parametrize("mode,bad", [("INT8_SYM", 0.), ("INT8_SYM", float("nan")), ("W8A8_MXFP8", 255)])
def test_bad_scale_in_unrequested_row_is_not_read(tmp_path, mode, bad):
    weight, params, _, _ = _encode(NAME, torch.ones(5, 64), mode)
    next(iter(params.values()))[3, 0] = bad
    save_file({NAME + ".weight": weight, **params}, tmp_path / "model.safetensors")
    table = _table(tmp_path, 5)
    assert torch.isfinite(table(torch.tensor([1, 4]))).all()
    with pytest.raises(ValueError, match="PLE"):
        table(torch.tensor([3]))
    table.reader.close()


@pytest.mark.parametrize("mode", ["INT8_SYM", "W8A8_MXFP8"])
@torch.no_grad()
def test_quantized_ple_boundary_logits_decode_and_export_probe(tmp_path, mode):
    from tests.test_qwen4_exp import make_checkpoint
    from accuracy_checker.inference_check import (
        _hf_create_skeleton, _hf_load_weights, _hf_replay_logits, distribute_model,
    )
    from accuracy_checker.model_loader import _initialize_rotary_modules
    from accuracy_checker.qwen4_ple_diagnostics import inspect_checkpoint, diagnose_pair

    ref, official = make_checkpoint(tmp_path, ple_embed_dim=128)
    quant = tmp_path / "quant"
    quant.mkdir()
    copyfile(ref / "config.json", quant / "config.json")
    state = load_file(ref / "model.safetensors")
    desc, rows = {}, []
    for i in range(2):
        base = MM_NAME + f".shard_{i}"
        key = base + ".weight"
        state[key], scales, markers, decoded = _encode(base, state[key], mode)
        state.update(scales)
        desc.update(markers)
        rows.append(decoded)
    save_file(state, quant / "model.safetensors")
    (quant / "quant_model_description.json").write_text(json.dumps(desc))
    official.model.layers[0].ple.ple_embedding.ngram_embedding.weight.copy_(torch.cat(rows))
    ids = torch.tensor([[2, 5, 7, 4, 6, 3, 9]])
    model, is_quant, streaming = _hf_create_skeleton(str(quant), torch.float32, False)
    distribute_model(model, ["cpu"])
    _hf_load_weights(model, str(quant), torch.float32, ["cpu"], is_quant, False, streaming, False)
    _initialize_rotary_modules(model)
    model.eval()
    actual = _hf_replay_logits(model, ids, [6, 1, 2], "cpu", verbose=False)
    expected = official(ids, use_cache=False).logits
    torch.testing.assert_close(actual.logits, expected[0, [6, 1, 2]], rtol=1e-4, atol=1e-6)
    prefix = model(ids[:, :-1], use_cache=True)
    step = model(ids[:, -1:], use_cache=True, past_key_values=prefix.past_key_values)
    torch.testing.assert_close(step.logits[:, -1], expected[:, -1], rtol=1e-4, atol=1e-5)
    a, b = (inspect_checkpoint(str(path), 0) for path in (ref, quant))
    try:
        result = diagnose_pair(a, b, ids)
        assert result["status"] == "SAMPLED_QUANTIZATION_MATCH", result["findings"]
        assert result["checks"]["quant_lookup_audit"]["comparison"]["equal"]
        assert result["checks"]["sampled_export_replay"]["equal"]
        assert result["checks"]["sampled_lookup_outputs"]["rel_l2"] > 0
        assert result["checkpoints"]["quant"]["table_quant_type"] == mode
        json.dumps(result, allow_nan=False)
    finally:
        a.close()
        b.close()


def test_raw_u8_payload_requires_explicit_mxfp8_type(tmp_path):
    payload, scales, desc, expected = _encode(NAME, torch.randn(3, 64), "W8A8_MXFP8")
    save_file({NAME + ".weight": payload.view(torch.uint8), **scales}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Ambiguous PLE U8"):
        _table(tmp_path, 3)
    (tmp_path / "quant_model_description.json").write_text(json.dumps(desc))
    table = _table(tmp_path, 3)
    ids = torch.tensor([0, 2, 0])
    torch.testing.assert_close(table(ids), expected[ids], rtol=0, atol=0)
    table.reader.close()


@pytest.mark.parametrize("mode", ["INT8_SYM", "W8A8_MXFP8"])
def test_ple_preflight_checks_resharded_tables_without_full_reads(tmp_path, monkeypatch, mode):
    from accuracy_checker import l0_sanity as l0
    ref, quant = tmp_path / "ref", tmp_path / "quant"
    other = {k + ".weight": torch.ones(2, 2) for k in ("model.embed_tokens", "model.norm", "lm_head")}
    for path in (ref, quant):
        path.mkdir()
        (path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
    source = torch.randn(11, 64)
    save_file({NAME + ".weight": source, **other}, ref / "model.safetensors")
    data, desc = {}, {}
    for i, rows in enumerate(source.split([1, 10])):
        base = MM_NAME + f".shard_{i}"
        payload, scales, markers, _ = _encode(base, rows, mode)
        data[base + ".weight"] = payload
        data.update(scales)
        desc.update(markers)
    (quant / "quant_model_description.json").write_text(json.dumps(desc))
    save_file({**data, **other}, quant / "model.safetensors")
    original = l0._read_tensor

    def read_small(path, filename, key):
        assert ".ngram_embedding." not in key
        return original(path, filename, key)
    monkeypatch.setattr(l0, "_read_tensor", read_small)
    checks = {c.name: c for c in l0.run_l0_sanity(str(ref), str(quant)).checks}
    for name in ("qwen4_ple_tables", "weight_key_completeness", "quantization_config_consistency"):
        assert checks[name].status == "PASS", checks[name]
    # Corrupt the last scale of the last shard. L0 must fail on its edge probe.
    data[next(iter(scales))][-1, -1] = 0 if mode == "INT8_SYM" else 255
    save_file({**data, **other}, quant / "model.safetensors")
    checks = {c.name: c for c in l0.run_l0_sanity(str(ref), str(quant)).checks}
    assert checks["qwen4_ple_tables"].status == "FAIL"


@pytest.mark.parametrize("mode", ["INT8_SYM", "W8A8_MXFP8"])
def test_export_replay_detects_wrong_but_finite_scales(tmp_path, mode):
    from tests.test_qwen4_exp import make_checkpoint
    from accuracy_checker.qwen4_ple_diagnostics import inspect_checkpoint, diagnose_pair

    ref, _ = make_checkpoint(tmp_path, ple_embed_dim=128)
    quant = tmp_path / "quant"
    quant.mkdir()
    copyfile(ref / "config.json", quant / "config.json")
    data = load_file(ref / "model.safetensors")
    for i in range(2):
        base = MM_NAME + f".shard_{i}"
        key = base + ".weight"
        data[key], scales, _, _ = _encode(base, data[key], mode)
        for k, scale in scales.items():
            data[k] = scale * 2 if mode == "INT8_SYM" else scale + 1
    save_file(data, quant / "model.safetensors")
    a, b = (inspect_checkpoint(str(path), 0) for path in (ref, quant))
    try:
        result = diagnose_pair(a, b, torch.tensor([[3, 7, 9, 12]]))
        assert result["checks"]["quant_lookup_audit"]["comparison"]["equal"]
        assert not result["checks"]["sampled_export_replay"]["equal"]
        assert result["status"] == "NEEDS_REVIEW"
        assert any(x["code"] == "PLE_EXPORT_DIFFERENCE" for x in result["findings"])
    finally:
        a.close()
        b.close()
