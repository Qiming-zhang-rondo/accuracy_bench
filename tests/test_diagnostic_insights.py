"""Report evidence is derived, not a new quality verdict."""
import copy
import json

import pytest

from accuracy_checker.diagnostic_insights import build_diagnostic_insights as insights


def test_middle_layer_peak_and_partial_recovery():
    report = {
        "run_mode": "l1", "run_status": "PARTIAL",
        "overview": {"first_divergence_layer": 0, "comparison_scope": "weight_plus_activation_qdq"},
        "l1_layers": [
            {"layer_idx": -1, "cos_sim": 1., "rel_l2": 10.},
            {"layer_idx": 0, "cos_sim": .99, "rel_l2": .11},
            {"layer_idx": 1, "cos_sim": .90, "rel_l2": .32},
            {"layer_idx": 2, "cos_sim": .98, "rel_l2": .18},
        ],
    }
    saved = copy.deepcopy(report)
    result = insights(report)
    assert report == saved
    assert result["layers"]["count"] == 3
    assert result["layers"]["drop_layer"] == result["layers"]["peak_layer"] == 1
    assert result["layers"]["delta_cos"] == pytest.approx(-.09)
    assert "回落至 18.00%" in result["summary"]
    # The pre-existing first divergence candidate takes precedence for L2.
    assert result["actions"][0]["layer"] == 0
    assert any("C8" in s for s in result["limits"])
    assert any("logits" in s for s in result["limits"])


def test_no_deltas_across_missing_layers_no_nonfinite_json():
    result = insights({"l1_layers": [
        {"layer_idx": 0, "cos_sim": .99}, {"layer_idx": 2, "cos_sim": .80},
        {"layer_idx": 3, "cos_sim": float("nan")}, {"layer_idx": 4, "cos_sim": .5},
    ]})
    assert result["layers"]["drop_layer"] is None
    assert result["layers"]["valid"] == 3
    assert result["tone"] == "warn"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("data", [
    {"run_status": "INVALID_RUN"}, {"overview": {"boundary_result": "INVALID_RUN"}},
    {"l1_layers": [{"layer_idx": 1, "cos_sim": None}]},
    {"overview": {"captured_replay": {"nonfinite_count": 1}}},
    {"inference_compare": {"logits_nan_inf": True}},
])
def test_no_root_attribution_on_invalid_data(data):
    result = insights(data)
    assert result["tone"] == "invalid" and not result["actions"]


def test_same_top1_does_not_hide_kl_peak_and_absolute_position():
    result = insights({"logits": {
        "position_mode": "prompt_prefill", "token_positions": [70, 71, 72],
        "token_wise_top1_match": [False, None, True], "token_wise_kl": [.2, None, 2.],
        "ref_top1_margin": [0., 0., 3.], "quant_top1_margin": [0., .1, 2.],
        "token_wise_topk_overlap": [.9, None, .4],
    }})
    m = result["logits"]
    assert (m["count"], m["compared"], m["flips"], m["first_flip"]) == (3, 2, 1, 70)
    assert m["kl_direction"] == "Ref ‖ Quant"
    assert (m["kl_count"], m["mean_kl"], m["max_kl_position"]) == (2, 1.1, 72)
    assert (m["focus_position"], m["focus_margin"], m["focus_overlap"]) == (72, 3., .4)
    assert result["actions"][0]["position"] == 72
    assert "Top-1 一致" in result["actions"][0]["detail"]


def test_candidate_only_replay_keeps_zero_index_and_omits_mixed_unit_metrics():
    result = insights({
        "overview": {"captured_replay": {"has_full_logits": False, "low_margin_flip_count": 1}},
        "logits": {"token_positions": [0, 7], "token_wise_top1_match": [False, True],
                   "token_wise_topk_overlap": [0., 1.], "ref_top1_margin": [.1, .3],
                   "token_wise_kl": [1., 1.]},
    })
    m = result["logits"]
    assert m["max_kl"] is m["mean_kl"] is m["focus_margin"] is None
    assert m["first_flip"] == m["focus_position"] == m["focus_overlap"] == 0
    assert m["low_margin_flips"] == 1
    assert "前 1 个输入 ID" in result["actions"][0]["detail"]


def test_compressed_history_never_recomputes_means_from_selected_outliers():
    n = 65990
    full = {"position_mode": "captured_replay", "token_positions": list(range(n)),
            "token_wise_kl": [.0] * (n - 1) + [1.], "token_wise_top1_match": [True] * (n - 1) + [False]}
    agg = insights({"logits": full})["logits"]
    assert agg["kl_direction"] == "vLLM ‖ Replay" and agg["mean_kl"] == 1 / n
    assert agg["focus_position"] == n - 1
    compact = {"logits": {"token_positions": [0, n - 1], "position_mode": "captured_replay",
                          "total_positions": n, "full_top1_total": n, "full_top1_match_count": n - 1,
                          "token_wise_kl": [0., 1.], "token_wise_top1_match": [True, False]}}
    old = insights(compact)["logits"]
    assert old["mean_kl"] is None and old["compared"] == n and old["flips"] == 1
    compact["overview"] = {"captured_replay": {"logits_insights": agg}}
    assert insights(compact)["logits"] == agg


@pytest.mark.parametrize("inp,rec,expected", [
    (.85, .04, "向前"), (.15, .85, "固定专家 ID"), (None, -.01, "均未降低"),
])
def test_layer_specific_patch_and_counterfactuals(inp, rec, expected):
    report = {"overview": {"first_divergence_layer": 74}, "l2_results": [
        {"layer_idx": 2, "base_l2": .2, "input_recovery": .95},
        {"layer_idx": 74, "base_l2": .1, "input_recovery": inp,
         "flip_rates": {"experts": .05}, "subgraphs": [
             {"name": "gate", "patch_recovery": None},
             {"name": "mlp.experts", "patch_recovery": rec},
         ]},
    ]}
    result = insights(report)
    assert result["patch"]["layer"] == 74 and result["patch"]["recovery"] == rec
    assert result["patch"]["experts_flip"] == .05
    assert expected in result["actions"][0]["detail"]
    assert any("不能单独" in s for s in result["limits"])


def test_degenerate_baseline_and_no_data():
    assert insights({})["actions"] == []
    assert not insights({"l2_results": [{"layer_idx": 1, "base_l2": 0., "input_recovery": .9}]})["patch"]


def test_trace_is_limited_to_observable_steps():
    report = {"run_mode": "boundary", "overview": {"boundary_result": "INCONCLUSIVE"},
              "sampling_traces": [{"trace": {"steps": [
                  {"lm_head_vs_pre_temperature": None},
                  {"lm_head_vs_pre_temperature": {"equal": False},
                   "lm_head_vs_model_logits": {"equal": False}},
                  {"lm_head_vs_pre_temperature": {"equal": True}},
              ]}}]}
    result = insights(report)
    assert result["trace"]["changed"] == 1 and result["trace"]["compared"] == 2
    assert result["tone"] == "warn" and "soft cap" in result["actions"][0]["detail"]


def test_tail_only_prefill_does_not_claim_all_prompt_positions():
    result = insights({
        "model_evidence": {"input": {"token_count": 100}},
        "logits": {"position_mode": "prompt_prefill", "token_positions": [98, 99],
                   "token_wise_top1_match": [False, True], "token_wise_kl": [1., .1]},
    })
    assert "提示词内预测" in result["actions"][0]["detail"]
    assert any("2/100" in s for s in result["limits"])


def test_greedy_replay_prioritizes_first_flip_over_later_kl_peaks():
    result = insights({"logits": {
        "position_mode": "generation", "token_positions": [0, 1, 2],
        "token_wise_top1_match": [True, False, False], "token_wise_kl": [.0, .1, 7.],
    }})
    assert result["logits"]["focus_position"] == 1
    assert result["logits"]["focus_kl"] == .1
    assert result["logits"]["max_kl_position"] == 2
    assert "首次翻转" in result["actions"][0]["detail"]


def test_first_resolve_token_or_config_mismatch():
    report = {"model_evidence": {"input": {"mismatch": True},
                                 "disagreements": ["final_logit_softcapping"]}}
    result = insights(report)
    assert result["tone"] == "invalid" and result["actions"][0]["target"] == "evidence"
    report["model_evidence"]["input"] = {}
    result = insights(report)
    assert result["tone"] == "warn" and "final_logit_softcapping" in result["actions"][0]["detail"]


def test_boundary_archive_roundtrip_retains_full_kl_and_clickable_peak():
    from accuracy_checker.html_report import compact_report_for_html
    from accuracy_checker.report_schema import ReportData

    n = 2000
    positions = list(range(4000, 4000 + n))
    rows = {
        "run_mode": "boundary",
        "overview": {"boundary_issue_mode": "intermittent",
                     "captured_replay": {"compared_positions": positions, "has_full_logits": True}},
        "logits": {"token_positions": positions, "position_mode": "captured_replay",
                   "token_wise_top1_match": [True] * n, "token_wise_kl": [.2] * n},
    }
    rows["logits"]["token_wise_kl"][413] = 7.
    small = compact_report_for_html(rows)
    assert len(small["logits"]["token_positions"]) < n
    assert 4413 in small["logits"]["token_positions"]
    loaded = ReportData.from_dict(small).to_dict()
    refreshed = compact_report_for_html(loaded)["insights"]["logits"]
    assert refreshed["max_kl_position"] == 4413
    assert refreshed["kl_count"] == n
    assert refreshed["mean_kl"] == pytest.approx((7. + .2 * (n - 1)) / n)

def test_window_coverage_uses_absolute_positions_before_compaction():
    from accuracy_checker.html_report import _compact_report_for_html
    from accuracy_checker.report_schema import ReportData
    raw = {
        "model_evidence": {"quant": {"attention": ["full_attention", "sliding_attention"],
                                     "sliding_window": 4096}, "input": {"token_count": 5000}},
        "overview": {"boundary_issue_mode": "intermittent",
                     "captured_replay": {"has_full_logits": True}},
        "logits": {"position_mode": "captured_replay",
                   "token_positions": list(range(4095, 4500)),
                   "token_wise_kl": [1., 0., None] + [.2] * 402,
                   "token_wise_top1_match": [True, False, None] + [True] * 402},
    }
    small = _compact_report_for_html(raw, limit=20)
    report = ReportData.from_dict(small).to_dict()
    w = insights(report)["coverage"]
    assert w["before"]["mean_kl"] == 1.
    assert w["after"]["count"] == 404
    assert w["after"]["compared"] == w["after"]["kl_count"] == 403
    assert w["after"]["flips"] == 1
    assert w["after"]["mean_kl"] == pytest.approx(.2 * 402 / 403)
    raw["model_evidence"]["quant"]["attention"] = ["full_attention"]
    assert not insights(raw)["coverage"]


def test_suspicious_softcap_is_review_not_deployment_verdict():
    r = insights({"run_mode": "boundary", "sampling_traces": [
        {"trace": {"steps": [{"softcap": {"status": "unchanged"}},
                             {"softcap": {"status": "indeterminate"}}]}}
    ]})
    assert r["tone"] == "warn" and r["trace"]["cap_flags"] == 1
    assert r["actions"][0]["target"] == "logits"
    assert "soft cap" in r["headline"]
