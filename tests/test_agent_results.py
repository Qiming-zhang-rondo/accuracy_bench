import json

import pytest

from accuracy_checker import agent_results
from accuracy_checker.agent_results import read_result


def _report(path, data, name="report_data.json"):
    (path / name).write_text(json.dumps(data), encoding="utf-8")


def _read(path):
    result = read_result(path)
    encoded = json.dumps(result, allow_nan=False, ensure_ascii=False)
    assert "PRIVATE" not in encoded
    assert len(encoded) < 12000
    return result


def test_full_distinguishes_candidates_and_measured_patches(tmp_path):
    _report(tmp_path, {
        "run_mode": "full", "run_status": "PARTIAL",
        "overview": {"prompt": "PRIVATE", "ref_model_path": "/PRIVATE",
                     "first_divergence_layer": 0, "comparison_scope": "weight_only"},
        "model_evidence": {"input": {"token_count": 17}, "execution": {
            "l2_tokens_verified": True, "limitations": ["PRIVATE"]}},
        "l1_layers": [{"layer_idx": -1, "cos_sim": 1}, {"layer_idx": 0, "cos_sim": .99},
                      {"layer_idx": 1, "cos_sim": .8, "rel_l2": .4, "snr": float("inf")}],
        "l2_results": [{"layer_idx": 1, "base_l2": .2, "input_recovery": .86,
                        "subgraphs": [{"name": "mlp.experts", "patch_recovery": .03},
                                      {"name": "self_attn", "patch_recovery": -.01},
                                      {"name": "self_attn.q_a_proj", "self_rot_err": .1}],
                        "root_suspect": "self_attn.q_a_proj", "impact_boundary": "mlp.experts"},
                       {"layer_idx": 2, "base_l2": 0, "input_recovery": 1}],
    })
    r = _read(tmp_path)
    assert r["valid"] and r["token_count"] == 17 and r["l2_tokens_verified"]
    assert [c["layer_idx"] for c in r["l1"]["candidates"]] == [0, 1]
    assert r["l1"]["candidates"][1]["cos_sim"] == .8 and "cached_layers" not in r
    assert r["l2"]["usable_baselines"] == 1
    layer = r["l2"]["experiments"][0]
    assert layer["tested_patches"] == 2 and layer["input_recovery"] == .86
    assert layer["subgraphs"][1]["patch_recovery"] == -.01
    assert "上游" in r["next_steps"][0]["label"]


def test_lm_head_summary_preserves_measured_fields_only(tmp_path):
    stats = {"rel_l2": .02, "cosine": float("inf"), "top1_flips": 1,
             "first_flip_position": 0, "logits": ["PRIVATE"] * 1000}
    _report(tmp_path, {"run_mode": "l1", "l1_layers": [{"layer_idx": 1, "cos_sim": .97}],
                       "model_evidence": {"execution": {"lm_head": {
                           "activation_applied": True, "calls": 1, "reason": "PRIVATE",
                           "probe": {"positions": 4, "patch_recovery": -.1, "weights": stats,
                                     "combined": stats, "activation": stats, "skipped_reason": "PRIVATE"}}}}})
    head = _read(tmp_path)["lm_head"]
    assert head["activation_applied"] is True and head["calls"] == 1
    assert head["probe"]["patch_recovery"] == -.1
    for source in ("weights", "activation", "combined"):
        assert head["probe"][source] == {"rel_l2": .02, "top1_flips": 1, "first_flip_position": 0}


def test_lm_head_boundary_archive_fallback(tmp_path):
    _report(tmp_path, {"boundary_result": "INCONCLUSIVE", "evidence": {"lm_head": {
        "activation_applied": False, "calls": 0, "weight_key": "PRIVATE"}}}, "boundary_result.json")
    assert _read(tmp_path)["lm_head"] == {"activation_applied": False, "calls": 0}


def test_activation_coverage_is_measured_and_bounded(tmp_path):
    def layer(i):
        return {"layer_idx": i, "cos_sim": .9, "activation_profile": {
            "attention_input": {
                "ref": {"module": "self_attn.q_proj", "space": "ref_native", "tokens": 10,
                        "peak_abs": i, "peak_channel": 349, "peak_token": 2, "heatmap": ["PRIVATE"]},
                "quant": {"error": "PRIVATE"}}}}
    _report(tmp_path, {"run_mode": "l1", "l1_layers": [layer(i) for i in range(100)]})
    r = _read(tmp_path)
    profile, = r["activations"]
    assert profile["peak_layer"] == 99 and profile["peak_channel"] == 349
    assert profile["measured_layers"] == 100 and profile["space"] == "ref_native"
    assert len(r["l1"]["candidates"]) < 5


def test_reproducible_supplements_summary_with_counts_not_text(tmp_path):
    _report(tmp_path, {
        "run_mode": "boundary", "overview": {"boundary_result": "INFERENCE_FRAMEWORK"},
        "sampling_trace_count": 10, "sampling_traces": [{"trace": {"steps": [
            {"token_id": 123, "lm_head_vs_pre_temperature": {"equal": False},
             "model_logits_vs_pre_temperature": {"equal": False}, "text": "PRIVATE"}]}}],
    })
    _report(tmp_path, {"framework_badcase_reproduced": True,
                       "transformers_badcase_reproduced": False,
                       "evidence": {"error": "PRIVATE", "transformers_run": {"quant": {
                           "completed_runs": 10, "badcase_runs": 0, "output_full": "PRIVATE",
                           "runs": [{"answer": "PRIVATE"}]}}}}, "boundary_result.json")
    r = _read(tmp_path)
    assert r["sampling"]["changed"] == r["sampling"]["processor_changes"] == 1
    assert r["sampling"]["sampling_trace_count"] == 10
    assert r["boundary"]["quant_runs"]["completed_runs"] == 10
    assert r["boundary"]["transformers_badcase_reproduced"] is False


def test_intermittent_topk_only_no_kl_or_full_table(tmp_path):
    _report(tmp_path, {
        "run_mode": "boundary", "overview": {
            "boundary_result": "INTERMITTENT_LOGITS_MISMATCH",
            "captured_replay": {"has_full_logits": False, "first_mismatch_position": 0,
                                "compared_position_count": 65000, "top1_total": 65000,
                                "top1_match_count": 64000, "max_kl": 123}},
        "logits": {"token_positions": [0], "input_ids": [["PRIVATE"]], "display_sampled": True,
                   "token_wise_kl": [.5], "token_wise_top1_match": [False]},
    })
    (tmp_path / "boundary_result.json").write_text("corrupt archive")
    r = _read(tmp_path)
    assert r["valid"] and r["boundary"]["issue_mode"] == "intermittent"
    assert r["boundary"]["replay"]["first_mismatch_position"] == 0
    assert r["logits"]["flips"] == 1000
    assert "max_kl" not in r["boundary"]["replay"] and "mean_kl" not in r["logits"]
    assert all("boundary_result" not in s for s in r["limitations"])


def test_archive_only_and_oversize(tmp_path, monkeypatch):
    _report(tmp_path, {"boundary_result": "INTERMITTENT_LOGITS_ALIGNED", "evidence": {
        "captured_logits_replay": {"has_full_logits": True, "max_kl": .0003,
                                   "logits_data": {"input_ids": ["PRIVATE"]}}}},
        "boundary_result.json")
    assert _read(tmp_path)["boundary"]["replay"]["max_kl"] == .0003
    monkeypatch.setattr(agent_results, "_ARCHIVE_LIMIT", 1)
    r = _read(tmp_path)
    assert r["valid"] is None and "已跳过" in r["limitations"][0]


@pytest.mark.parametrize("invalid", [
    {"run_status": "FAILED"},
    {"model_evidence": {"input": {"mismatch": True}}},
    {"overview": {"boundary_result": "INVALID_RUN"}},
    {"l1_layers": [{"layer_idx": 0, "cos_sim": float("nan")}]},
])
def test_invalid_no_blame(tmp_path, invalid):
    _report(tmp_path, invalid)
    r = _read(tmp_path)
    assert r["valid"] is False and "l1" not in r and "l2" not in r


def test_reject_links(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (tmp_path / "link").symlink_to(run, target_is_directory=True)
    with pytest.raises(ValueError):
        read_result(tmp_path / "link")
    for name in ("report_data.json", "boundary_result.json"):
        (run / name).symlink_to(tmp_path / "external")
        with pytest.raises(ValueError):
            read_result(run)
        (run / name).unlink()


def test_compact_saved_summary_does_not_expose_unknown_fields(tmp_path):
    _report(tmp_path, {
        "run_mode": "boundary", "overview": {"boundary_issue_mode": "intermittent",
        "captured_replay": {"has_full_logits": True, "logits_insights": {
            "count": 42, "compared": 42, "flips": 2, "focus_position": 5,
            "focus_kl": .03, "focus_overlap": .4, "kl_count": 42, "mean_kl": .02,
            "last_match": False, "extra": ["PRIVATE"], "raw": "PRIVATE"}}},
        "logits": {"position_mode": "captured_replay", "total_positions": 42,
                   "display_sampled": True, "token_positions": [5]},
    })
    r = _read(tmp_path)
    assert r["logits"]["mean_kl"] == .02 and r["next_steps"][0]["position"] == 5


def test_small_archive_only_keeps_sampling_counts(tmp_path):
    _report(tmp_path, {"boundary_result": "INCONCLUSIVE", "evidence": {"transformers_run": {
        "quant": {"runs": [{"output_full": "PRIVATE", "sampling_trace": {"steps": [
            {"lm_head_vs_pre_temperature": {"equal": True}}]}}]}}}}, "boundary_result.json")
    r = _read(tmp_path)
    assert r["valid"] is None and r["sampling"]["compared"] == 1
