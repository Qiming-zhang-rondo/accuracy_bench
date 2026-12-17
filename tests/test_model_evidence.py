"""Architecture evidence must preserve unknowns and the actual single-token sequence."""
import hashlib
import json
import struct
from types import SimpleNamespace

import pytest
import torch

from accuracy_checker.model_evidence import (
    build_model_evidence, describe_checkpoint, descriptor_formats, input_evidence,
)
from accuracy_checker.report_schema import ReportData


def _checkpoint(path, **cfg):
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps(cfg))
    return path


def test_config_evidence_does_not_assume_m2_architecture_or_c8_from_name(tmp_path):
    ref = _checkpoint(tmp_path / "base", model_type="customer_m2", hidden_size=2048,
                      final_logit_softcapping=0.0, num_hidden_layers=8, num_experts=32)
    quant = _checkpoint(tmp_path / "M2-W8A8C8", model_type="customer_m2", hidden_size=2048,
                        final_logit_softcapping=20, num_hidden_layers=8, sliding_window=4096)
    evidence = build_model_evidence(SimpleNamespace(ref_model=ref, quant_model=quant), "l1")
    assert evidence["ref"]["final_logit_softcapping"] == 0.0
    assert "sliding_window" not in evidence["ref"]
    assert evidence["quant"]["source"] == "quant/config.json"
    assert evidence["disagreements"] == ["final_logit_softcapping"]
    for key in ("attention", "ffn", "quant_formats", "quant_method"):
        assert key not in evidence["quant"] and key not in evidence["ref"]
    assert not evidence["execution"]["kv_cache_quant_verified"]
    assert ReportData.from_dict({}).model_evidence == {}
    rd = ReportData(model_evidence=evidence)
    assert ReportData.from_dict(json.loads(rd.to_json())).model_evidence == evidence


def test_iquest_full_swa_dense_moe_and_mixed_descriptors(tmp_path):
    cfg = dict(model_type="iquest_q1", num_hidden_layers=88,
               first_layers_types=["full_attention"], last_layers_types=["full_attention"] * 3,
               hybrid_layers_types_block=["full_attention"] + ["sliding_attention"] * 3,
               num_hybrid_layers_block=21, sliding_window=4096, num_experts=256,
               num_experts_per_tok=8, mlp_only_layers=[0])
    _checkpoint(tmp_path, **cfg)
    (tmp_path / "quant_model_description.json").write_text(json.dumps({
        "model.layers.1.q_proj.weight": "W8A8_MXFP8",
        "model.layers.1.router.weight": "FLOAT",
        "model.layers.1.experts.2.down_proj.weight": "W4A8_DYNAMIC",
        "model_name": "private model name",
    }))
    c = describe_checkpoint(tmp_path, "quant")
    assert c["attention"].count("sliding_attention") == 63
    assert c["attention"][61:65] == ["full_attention"] + ["sliding_attention"] * 3
    assert c["ffn"] == ["dense"] + ["moe"] * 87
    assert c["quant_formats"] == ["FLOAT", "W4A8_DYNAMIC", "W8A8_MXFP8"]
    assert c["quant_formats_source"] == "quant_model_description.json"
    _checkpoint(tmp_path, **cfg, use_sliding_window=False)
    assert describe_checkpoint(tmp_path, "quant")["attention"] == ["full_attention"] * 88


def test_nested_qwen4_text_config_and_ple(tmp_path):
    cfg = dict(model_type="qwen4_exp_text", hidden_size=8, num_hidden_layers=2,
               num_experts=10, layer_types=["linear_attention", "full_attention"],
               ple_layer_ids=[1])
    _checkpoint(tmp_path, model_type="qwen4_exp", hidden_size=512, text_config=cfg)
    (tmp_path / "quant_model_description.json").write_text(json.dumps({
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.quant_type": "INT8_SYM",
        "model.language_model.layers.0.ple.value_proj.weight": "FLOAT",
        "model.language_model.layers.0.self_attn.q_proj.weight": "W8A8_MXFP8",
    }))
    c = describe_checkpoint(tmp_path, "ref")
    assert c["ple_table_formats"] == ["INT8_SYM"]
    assert c["ple_formats_by_layer"] == {"0": ["INT8_SYM"]}
    assert "text_config" in c["source"]
    assert c["hidden_size"] == 8 and c["ple_layers"] == [0]
    assert c["attention"] == ["linear_attention", "indexed_attention"]
    assert c["ffn"] == ["moe"] * 2


def test_fp8_can_coexist_with_config_dtype(tmp_path):
    _checkpoint(tmp_path, model_type="glm_moe_dsa", num_hidden_layers=3, dtype="bfloat16",
                kv_lora_rank=512, n_routed_experts=256, first_k_dense_replace=1,
                quantization_config={"quant_method": "fp8", "fmt": "e4m3"})
    fmt = descriptor_formats({"__acc_native_fp8__": "FP8_E4M3"})
    c = describe_checkpoint(tmp_path, "ref", fmt)
    assert c["config_dtype"] == "bfloat16" and c["quant_method"] == "fp8"
    assert c["quant_formats"] == ["FP8_E4M3"] and c["quant_formats_source"] == "native_loader"
    assert c["num_experts"] == 256 and c["ffn"] == ["dense", "moe", "moe"]
    assert c["attention"] == ["mla_dsa"] * 3
    _checkpoint(tmp_path, model_type="glm_moe_dsa", num_hidden_layers=1, layer_types=["indexed_attention"])
    assert describe_checkpoint(tmp_path, "ref")["attention"] == ["mla_dsa"]


def test_ds4_legacy_compression_schedule_skips_mtp(tmp_path):
    _checkpoint(tmp_path, model_type="deepseek_v4", num_hidden_layers=3, num_hash_layers=1,
                n_routed_experts=256, compress_ratios=[0, 4, 128, 128], expert_dtype="fp4")
    c = describe_checkpoint(tmp_path, "ref")
    assert c["attention"] == ["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"]
    assert c["ffn"] == ["hash_moe", "moe", "moe"] and c["expert_dtype"] == "fp4"


@pytest.mark.parametrize("config", ["not json", "[]", "null", '{"num_hidden_layers": "10"}'])
def test_invalid_optional_metadata_never_breaks_reports(tmp_path, config):
    (tmp_path / "config.json").write_text(config)
    assert "attention" not in describe_checkpoint(tmp_path, "quant")


def test_final_id_hash_is_dtype_agnostic_and_never_flattens_batches():
    ids = [42, 8193, 100004]
    fp = input_evidence(torch.tensor([ids], dtype=torch.int32), "messages", "auto")
    assert fp["template_applied"] and fp["token_count"] == 3
    assert fp["sha256"] == hashlib.sha256(struct.pack("<3q", *ids)).hexdigest()
    captured = input_evidence(ids, "captured_input_ids")
    assert not captured["template_applied"] and captured["sha256"] == fp["sha256"]
    assert "sha256" not in input_evidence(torch.tensor([ids, ids]), "text", "auto")
    assert "sha256" not in input_evidence([1., 2.], "text", "auto")


def test_l2_mixed_id_evidence_and_legacy_cache():
    a = input_evidence([1, 2], "text", "always")
    b = input_evidence([1, 2], "l1_cache")
    c = input_evidence([1, 3], "l1_cache")
    layers = [{"input_evidence": b}, {"input_evidence": c}]
    args = SimpleNamespace(_report_input=a)
    l0 = SimpleNamespace(overall_status="INVALID_RUN", summary="failed")
    result = build_model_evidence(args, "full", l2_results=layers[:1], l0=l0)
    assert result["input"] == a and result["execution"]["l2_tokens_verified"]
    assert result["execution"]["l0_status"] == "INVALID_RUN"
    for mode in ("full", "l2"):
        bad = build_model_evidence(args, mode, l2_results=layers)
        assert bad["input"]["mismatch"] and "sha256" not in bad["input"]
        assert not bad["execution"]["l2_tokens_verified"]
    legacy = build_model_evidence(args, "l2", l2_results=[{}])
    assert "sha256" not in legacy["input"]
    assert not legacy["execution"]["l2_tokens_verified"]


def test_boundary_identity_measured_before_repetition_and_preserved_for_capture():
    from accuracy_checker.boundary_check import _summarize_transformers_runs
    from accuracy_checker.inference_check import _hf_generate_conversation_batch

    class Model:
        def generate(self, ids, **kwargs):
            assert ids.shape == (2, 3)
            return SimpleNamespace(sequences=torch.cat([ids, ids[:, :1]], dim=1))

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[3, 4, 5]])}

        def decode(self, ids, **kwargs):
            return "abc"

    args = SimpleNamespace()
    outputs = _hf_generate_conversation_batch(
        Model(), Tokenizer(), [{"role": "user", "content": "x", "_raw_prompt": True}],
        None, "none", 1, "cpu", 0, 2, 0,
    )
    _, summary = _summarize_transformers_runs(outputs, 2, 2, None)
    boundary = {"evidence": {"transformers_run": {"quant": summary}}}
    data = build_model_evidence(args, "boundary", boundary=boundary)
    assert data["input"] == input_evidence([3, 4, 5], "text", "auto")
    assert data["execution"]["quant_runs"]["completed_runs"] == 2
    assert data["execution"]["quant_generation_kwargs"]["do_sample"] is False
    boundary["evidence"]["transformers_run"]["ref"] = {
        "runs": [{"input_evidence": input_evidence([2, 3, 4], "messages", "always")}]
    }
    assert build_model_evidence(args, "boundary", boundary=boundary)["input"]["mismatch"]
    ids = input_evidence([2, 3, 4], "captured_input_ids")
    replay = {"evidence": {"captured_logits": {"input_evidence": ids}}}
    assert build_model_evidence(args, "boundary", boundary=replay)["input"] == ids


def test_l0_result_mixed_replay_and_new_cache_identity():
    from accuracy_checker.report_data import assemble_report
    args = SimpleNamespace(_report_cache_run="abc123")
    l0 = SimpleNamespace(overall_status="INVALID_RUN", summary="1 FAIL",
                         checks=[SimpleNamespace(status="FAIL", name="shape", detail="mismatch")])
    layers = [
        {"activation_replay": {"enabled": False}, "cache_run_id": "abc123"},
        {"activation_replay": {"enabled": True}, "cache_run_id": "old456"},
    ]
    data = build_model_evidence(args, "full", l2_results=layers, l0=l0)
    execution = data["execution"]
    assert execution["l2_activation_replay"] == "mixed"
    warnings = " ".join(execution["limitations"])
    assert "shape" in warnings and "激活量化" in warnings and "不同批次" in warnings
    assert assemble_report(run_mode="full", model_evidence=data).run_status == "INVALID_RUN"
    rd = assemble_report(run_mode="l2", model_evidence=build_model_evidence(
        args, "l2", l2_results=layers), activation_quant_enabled=True, activation_quant_type="AUTO")
    assert rd.overview.comparison_scope == "unknown" and rd.overview.activation_quant_enabled is None
    assert rd.overview.activation_quant_type == ""


def test_cli_resolved_id_hash_and_prompt_file_provenance(tmp_path):
    from run_accuracy_check import _resolve_input, _report_prompt

    class Template:
        def apply_chat_template(self, *, tokenize, **kw):
            return torch.tensor([[4, 8, 9]]) if tokenize else "<user>Hello"

    path = tmp_path / "sample.txt"
    path.write_text("Hello")
    args = SimpleNamespace(messages=None, prompt_file=str(path), prompt="unused", chat_template_mode="always")
    rendered, ids = _resolve_input(args, Template())
    assert rendered == "<user>Hello"
    assert _report_prompt(args) == ("Hello", "prompt")
    got = build_model_evidence(args, "l1")["input"]
    assert got == input_evidence(ids, "text", "always")
    path = tmp_path / "request.json"
    messages = [{"role": "user", "content": "Hello"}]
    path.write_text(json.dumps({"messages": messages}))
    args.prompt_file = str(path)
    assert _report_prompt(args) == (json.dumps(messages), "messages")
