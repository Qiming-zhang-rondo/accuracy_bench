"""CLI → real tiny checkpoint → portable JSON/HTML, plus historical reports."""
import json
import sys

import pytest

import run_accuracy_check as cli
from accuracy_checker import ReportData, assemble_report, html_report


@pytest.mark.parametrize("args", [
    ["--mode", "l1", "--sampling_trace_steps", "2"],
    ["--boundary", "--sampling_trace_steps", "-1"],
    ["--boundary", "--sampling_trace_steps", "257"],
    ["--boundary", "--boundary_issue_mode", "intermittent", "--sampling_trace_steps", "1"],
    ["--mode", "l2", "--activation_profile"],
])
def test_incompatible_flags_fail_before_loading(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["bench", *args])
    with pytest.raises(SystemExit) as error:
        cli.parse_args()
    assert error.value.code == 2


def test_optional_data_and_bounded_history():
    old = ReportData.from_dict({"l1_layers": [{"layer_idx": 0}]})
    assert not old.sampling_traces and old.l1_layers[0].activation_profile is None
    runs = [
        {"run_index": i, "model_kind": side, "detect": {"reproduced": i == 9},
         "sampling_trace": {"steps": [{"step": n} for n in range(128)]}}
        for side in ("ref", "quant") for i in range(1, 10)
    ]
    report = assemble_report(boundary_result=runs)
    assert report.sampling_trace_count == 18
    assert [(r["model_kind"], r["run_index"]) for r in report.sampling_traces] == [
        ("quant", 9), ("quant", 1), ("ref", 9), ("ref", 1),
    ]
    assert all(len(r["trace"]["steps"]) == 128 for r in report.sampling_traces)
    assert [r["run_index"] for r in runs[:9]] == list(range(1, 10))


def test_end_to_end_cli_flow(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from tests.test_iquest_boundary import _write_checkpoint

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(html_report, "_update_latest_report_link", lambda path: None)
    for kind in ("quant", "ref"):
        path = tmp_path / kind
        path.mkdir()
        _write_checkpoint(path, quantized=kind == "quant")
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
            WordLevel({str(i): i for i in range(32)}, unk_token="0")), unk_token="0",
            chat_template="{{ messages[0]['content'] }}")
        tokenizer.save_pretrained(path)

    def run(mode, *args):
        target = tmp_path / "reports" / mode
        monkeypatch.setattr(sys, "argv", [
            "run_accuracy_check.py", "--mode", mode, "--ref_model", str(tmp_path / "ref"),
            "--quant_model", str(tmp_path / "quant"), "--dtype", "float32",
            "--device", "cpu", "--output_dir", str(target), *args,
        ])
        cli.main()
        data = json.loads((target / "report_data.json").read_text())
        assert ReportData.from_dict(data).to_dict() == data
        return data, (target / "product_report.html").read_text()

    l1, page = run("l1", "--compare_mode", "grouped_dual", "--layers_per_shard", "1",
                   "--prompt", "7", "--activation_profile")
    assert not l1["sampling_traces"]
    assert l1["logits"]["position_mode"] == "prompt_prefill"
    assert l1["logits"]["input_ids"] == [[7]]
    for layer in l1["l1_layers"][1:]:
        profile = layer["activation_profile"]
        assert profile["attention_input"]["quant"]["tokens"] == 1
        assert profile["block_output"]["ref"]["heatmap"]
        assert profile["ffn_input"]["quant"]["channels"] == 16
    assert 'id="layer-flow"' in page
    request = {"messages": [{"role": "user", "content": "7"}], "temperature": .7,
               "top_k": 7, "top_p": .85, "max_tokens": 5, "repetition_penalty": 1.15}
    boundary, page = run("boundary", "--devices", "cpu", "--num_runs", "2", "--concurrency", "2",
                         "--request_json", json.dumps(request), "--sampling_trace_steps", "3")
    assert boundary["sampling_trace_count"] == 4
    assert "renderSamplingFlow" in page
    archived = (tmp_path / "reports/boundary/boundary_runs.jsonl").read_text().splitlines()
    assert len(archived) == 4
    for line in archived:
        record = json.loads(line)
        [row] = [x for x in boundary["sampling_traces"]
                 if (x["model_kind"], x["run_index"]) == (record["model_kind"], record["run_index"])]
        assert row["trace"] == record["sampling_trace"]
        steps = row["trace"]["steps"]
        assert 0 < len(steps) <= 3
        assert steps[0]["lm_head_vs_model_logits"]["equal"]
        assert steps[0]["lm_head_vs_pre_temperature"]["example"]["id"] == 7
    history = (tmp_path / "reports/index.html").read_text()
    assert "renderLayerFlow" in history and "renderSamplingFlow" in history
