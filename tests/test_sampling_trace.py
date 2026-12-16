"""Run real, tiny Transformers generators on CPU without downloads."""

import json

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, RepetitionPenaltyLogitsProcessor

from accuracy_checker import boundary_check, inference_check
from accuracy_checker.sampling_trace import trace_sampling


class Tokenizer:
    pad_token_id = 0

    def __call__(self, *args, **kwargs):
        return {"input_ids": torch.tensor([[1, 2, 3]])}

    def decode(self, tokens, **kwargs):
        return " ".join(str(int(t)) for t in tokens)


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(163)
        return GPT2LMHeadModel(GPT2Config(
            vocab_size=24, n_positions=32, n_embd=16, n_layer=1, n_head=1,
            bos_token_id=1, eos_token_id=None, pad_token_id=0,
        )).eval()


def test_real_model_raw_penalty_temperature_filters_and_chosen_token(model):
    ids = torch.tensor([[1, 2, 3], [7, 2, 5]])
    kwargs = {"do_sample": True, "top_p": .75, "top_k": 7, "temperature": .45,
              "repetition_penalty": 1.5, "max_new_tokens": 5, "return_dict_in_generate": True}

    # The small test oracle may retain full scores. Production must not.
    torch.manual_seed(91)
    oracle = model.generate(ids, **kwargs, output_logits=True, output_scores=True)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(91)
    with trace_sampling(model, Tokenizer(), 2, len(ids)) as trace:
        output = model.generate(ids, **kwargs)
    assert output.logits is None and output.scores is None
    assert torch.equal(oracle.sequences, output.sequences)
    assert torch.equal(expected_rng, torch.get_rng_state())
    traces = trace.results(output.sequences)
    json.dumps(traces, allow_nan=False)
    assert len(traces) == 2
    for b, recorded in enumerate(traces):
        assert recorded["warning"] is None
        assert recorded["temperature_applied"] and recorded["temperature"] == .45
        assert recorded["top_k"] == 7 and recorded["top_p"] == .75
        assert recorded["repetition_penalty"] == 1.5
        assert len(recorded["steps"]) == 2
        for i, step in enumerate(recorded["steps"]):
            pos = ids.shape[1] + i
            token = int(output.sequences[b, pos])
            assert (step["step"], step["position"], step["token_id"]) == (i + 1, pos, token)
            assert step["lm_head_vs_model_logits"]["equal"]
            assert not step["lm_head_vs_pre_temperature"]["equal"]
            assert step["model_logits_vs_pre_temperature"]["changed_count"] > 0
            raw = oracle.logits[i]
            pre = RepetitionPenaltyLogitsProcessor(1.5)(output.sequences[:, :pos], raw.clone())
            changed_id = int((raw[b] - pre[b]).abs().argmax())
            assert step["lm_head_vs_pre_temperature"]["example"] == {
                "id": changed_id, "token": str(changed_id),
                "before": float(raw[b, changed_id]), "after": float(pre[b, changed_id]),
            }
            for name, scores in [("lm_head", raw), ("model_logits", raw), ("pre_temperature", pre),
                                 ("post_temperature", pre / .45), ("final", oracle.scores[i])]:
                observed = step["stages"][name]
                assert observed["selected_logit"] == pytest.approx(float(scores[b, token]))
                assert observed["selected_prob"] == pytest.approx(float(scores[b].softmax(-1)[token]))
                assert observed["finite_count"] == int(scores[b].isfinite().sum())
                assert observed["top"][0]["id"] == int(scores[b].argmax())
    assert not trace.pending and trace.head is None


@pytest.mark.parametrize("kwargs", [
    {"do_sample": False},
    {"do_sample": True, "top_k": 6},
    {"do_sample": True, "temperature": 1., "top_k": 0, "top_p": .7},
])
def test_no_temperature_warper_scores_match_exact_generated_prefix(model, kwargs):
    ids = torch.tensor([[4, 2, 7]])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        oracle = model.generate(ids, max_new_tokens=4, return_dict_in_generate=True,
                                output_scores=True, **kwargs)
        torch.manual_seed(81)
        with trace_sampling(model, Tokenizer(), 8, 1) as trace:
            output = model.generate(ids, max_new_tokens=4, **kwargs)
    assert torch.equal(output, oracle.sequences)
    recorded, = trace.results(output)
    assert not recorded["temperature_applied"]
    assert len(recorded["steps"]) == 4
    for i, step in enumerate(recorded["steps"]):
        pos = ids.size(1) + i
        assert step["position"] == pos
        token = int(output[0, pos])
        assert step["token_id"] == token
        with torch.no_grad():
            raw = model(output[:, :pos], use_cache=False).logits[0, -1]
        assert step["lm_head_vs_pre_temperature"]["equal"]
        assert "example" not in step["lm_head_vs_pre_temperature"]
        assert step["stages"]["post_temperature"] is None
        for key in ("lm_head", "model_logits", "pre_temperature"):
            observed = step["stages"][key]
            assert observed["selected_logit"] == pytest.approx(float(raw[token]), abs=1e-6)
            assert observed["selected_prob"] == pytest.approx(float(raw.softmax(-1)[token]), abs=1e-6)
            assert [item["id"] for item in observed["top"]] == raw.topk(5).indices.tolist()
        expected = oracle.scores[i][0]
        final = step["stages"]["final"]
        assert final["selected_logit"] == pytest.approx(float(expected[token]), abs=1e-6)
        assert final["selected_prob"] == pytest.approx(float(expected.softmax(-1)[token]), abs=1e-6)


def test_head_is_observed_separately_from_model_output(model):
    # Simulate model-specific soft-capping between the projection and HF.
    def softcap(_model, _args, output):
        output.logits = output.logits.tanh()

    handle = model.register_forward_hook(softcap)
    try:
        with trace_sampling(model, Tokenizer(), 4, 1) as trace:
            output = model.generate(torch.tensor([[1, 3]]), max_new_tokens=2, do_sample=False)
    finally:
        handle.remove()
    data = trace.results(output)[0]
    assert not data["do_sample"] and not data["temperature_applied"]
    assert len(data["steps"]) == 2
    for step in data["steps"]:
        assert step["lm_head_vs_model_logits"]["max_abs_diff"] > 0
        assert step["model_logits_vs_pre_temperature"]["equal"]
        assert step["stages"]["post_temperature"] is None
        assert step["token_id"] == step["stages"]["final"]["top"][0]["id"]


def test_temperature_one_before_topk_and_early_eos_padding(model):
    class ForceRows:
        def __call__(self, input_ids, scores):
            # Mutate in place to check that model_logits was an independent copy.
            scores.fill_(-float("inf"))
            scores[0, 0] = 0.
            scores[1, 4 if input_ids.shape[1] < 4 else 0] = 0.
            scores[:, 8] = -1.
            return scores

    with trace_sampling(model, Tokenizer(), 5, 2) as trace:
        ids = torch.tensor([[1, 3], [1, 7]])
        output = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                top_k=1, temperature=1., eos_token_id=0, pad_token_id=0,
                                max_new_tokens=5, logits_processor=[ForceRows()])
    data = trace.results(output)
    json.dumps(data, allow_nan=False)
    assert [[s["token_id"] for s in item["steps"]] for item in data] == [[0], [4, 4, 0]]
    assert not data[0]["temperature_applied"]
    step = data[0]["steps"][0]
    assert step["stages"]["model_logits"]["finite_count"] == 24
    assert step["stages"]["pre_temperature"]["finite_count"] == 2
    assert step["stages"]["final"]["finite_count"] == 1
    assert step["model_logits_vs_pre_temperature"]["masked_count"] == 22
    assert step["model_logits_vs_pre_temperature"]["max_abs_diff"] is None
    example = step["lm_head_vs_pre_temperature"]["example"]
    assert example["id"] == 1 and example["token"] == "1"
    assert example["before"] is not None and example["after"] is None


def test_greedy_top1_tie_break_matches_argmax(model):
    with torch.no_grad():
        model.lm_head.weight.zero_()
    with trace_sampling(model, Tokenizer(), 1, 1) as trace:
        output = model.generate(torch.tensor([[1, 2]]), max_new_tokens=1, do_sample=False)
    step = trace.results(output)[0]["steps"][0]
    assert step["token_id"] == step["stages"]["final"]["top"][0]["id"] == 0


def test_hooks_cleaned_on_failure_and_unsupported_generate_is_explicit(model):
    with pytest.raises(RuntimeError, match="abort"), trace_sampling(model, Tokenizer(), 1, 1):
        raise RuntimeError("abort")
    assert "_get_logits_processor" not in vars(model)
    assert not model.lm_head._forward_hooks
    with trace_sampling(model, Tokenizer(), 0, 1) as disabled:
        assert disabled is None
        assert "_get_logits_processor" not in vars(model)
    with trace_sampling(object(), Tokenizer(), 1, 1) as trace:
        unavailable = trace.results(torch.tensor([[1, 2]]))[0]
    assert not unavailable["steps"] and unavailable["warning"]


def test_boundary_traces_in_each_quant_and_ref_run(model, monkeypatch):
    monkeypatch.setattr(boundary_check, "_boundary_check_tokenizer", lambda *a: None)

    def loaded(**kwargs):
        return inference_check._hf_run_generation(
            model, Tokenizer(), kwargs["prompt_file"], "none", kwargs["max_new_tokens"],
            "cpu", False, num_runs=kwargs["num_runs"], concurrency=kwargs["concurrency"],
            generation_config=kwargs["generation_config"],
            sampling_trace_steps=kwargs["sampling_trace_steps"],
        )

    monkeypatch.setattr(inference_check, "hf_inference_check", loaded)
    for limit in (0, 1):
        result = boundary_check.run_boundary(
            "/quant", ref_model_path="/ref", prompt="hello", devices="cpu",
            max_new_tokens=2, num_runs=3, concurrency=2, sampling_trace_steps=limit,
        )
        for side in ("quant", "ref"):
            runs = result.evidence["transformers_run"][side]["runs"]
            assert len(runs) == 3
            for run in runs:
                if limit:
                    step, = run["sampling_trace"]["steps"]
                    assert step["position"] == 3
                    assert step["lm_head_vs_pre_temperature"]["equal"]
                else:
                    assert "sampling_trace" not in run


@pytest.mark.parametrize("limit", [-1, 257, 2.0, True])
def test_invalid_trace_settings_rejected_before_checkpoint_access(limit):
    result = boundary_check.run_boundary("/quant", prompt="test", sampling_trace_steps=limit)
    assert result.boundary_result == boundary_check.INVALID_RUN
    with pytest.raises(ValueError, match="sampling_trace_steps"):
        inference_check.hf_inference_check("/quant", sampling_trace_steps=limit)


def test_captured_replay_does_not_claim_sampler_evidence():
    result = boundary_check.run_boundary("/quant", boundary_issue_mode="intermittent",
                                         sampling_trace_steps=1)
    assert result.boundary_result == boundary_check.INVALID_RUN
    assert "不执行采样" in result.evidence["error"]

@pytest.mark.parametrize("applied,status", [(True, "consistent"), (False, "unchanged")])
def test_configured_softcap_before_processor(model, monkeypatch, applied, status):
    monkeypatch.setattr(model.config, "final_logit_softcapping", .05, raising=False)

    def cap(_model, _args, output):
        if applied:
            output.logits = (output.logits / .05).tanh() * .05

    handle = model.register_forward_hook(cap)
    try:
        with trace_sampling(model, Tokenizer(), 2, 1) as trace:
            output = model.generate(torch.tensor([[2, 10]]), max_new_tokens=2,
                                    do_sample=False, repetition_penalty=1.1)
    finally:
        handle.remove()
    step = trace.results(output)[0]["steps"][0]
    assert step["softcap"]["status"] == status
    assert step["softcap"]["expected_change"] > 0
    assert step["model_logits_vs_pre_temperature"]["changed_count"] > 0


def test_cap_rounding_and_indeterminate():
    from accuracy_checker.sampling_trace import _check_softcap, _configured_cap
    from types import SimpleNamespace

    assert _configured_cap(SimpleNamespace(attn_logit_softcapping=20)) is None
    assert _configured_cap(SimpleNamespace(text_config={"final_logit_softcapping": 12})) == 12
    a = torch.tensor([1., 50., -40.])
    q = ((a.bfloat16() / 20).tanh() * 20).float()
    assert _check_softcap(a, q, 20., torch.bfloat16)["status"] == "consistent"
    assert _check_softcap(a, a * .5, 20., torch.float32)["status"] == "mismatch"
    assert _check_softcap(a, a, 1e9, torch.float32)["status"] == "indeterminate"
    assert _check_softcap(None, a, 20., torch.float32)["status"] == "indeterminate"
