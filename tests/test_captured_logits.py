"""Captured vLLM logits JSON compatibility tests (CPU only)."""

import json

import pytest

torch = pytest.importorskip("torch")

from accuracy_checker.captured_logits import load_captured_logits
from accuracy_checker.logits_compare import LogitsCollection, compare_captured_topk
from accuracy_checker.report_schema import LogitsData


def test_load_full_vocab_capture_selects_positions(tmp_path):
    path = tmp_path / "full.json"
    payload = {
        "model": "demo",
        "input_ids": [[10, 11, 12]],
        "positions": [0, 2],
        "logits": [[1, 2], [3, 4], [5, 6]],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    capture = load_captured_logits(str(path))
    assert capture.token_positions == [0, 2]
    assert capture.has_full_logits
    assert capture.logits.tolist() == [[1.0, 2.0], [5.0, 6.0]]
    assert capture.input_ids.tolist() == [[10, 11, 12]]


def test_load_topk_capture_and_logprob_display_value(tmp_path):
    path = tmp_path / "topk.json"
    payload = {
        "input_ids": [[10, 11]],
        "token_positions": [1],
        "top_k": [[
            {"token_id": 42, "logprob": -0.5, "token_str": "x"},
            {"token_id": 43, "probability": 0.1},
        ]],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    capture = load_captured_logits(str(path))
    assert not capture.has_full_logits
    assert capture.topk[0][0].token_id == 42
    assert capture.topk[0][0].probability == pytest.approx(0.60653066)


def test_load_native_vllm_text_completion_prompt_logprobs(tmp_path):
    path = tmp_path / "vllm_completion.json"
    payload = {
        "id": "cmpl-demo",
        "object": "text_completion",
        "model": "glm-52",
        "choices": [{
            "index": 0,
            "text": "000",
            "logprobs": None,
            "finish_reason": "length",
            "token_ids": None,
            "prompt_token_ids": [154822, 154824, 42],
            "prompt_logprobs": [
                None,
                {
                    "154824": {
                        "logprob": -23.9,
                        "rank": 114787,
                        "decoded_token": "<sop>",
                    },
                    "154822": {
                        "logprob": -0.01,
                        "rank": 1,
                        "decoded_token": "[gMASK]",
                    },
                },
                {
                    "42": {
                        "logprob": -0.2,
                        "rank": 2,
                        "decoded_token": "answer",
                    },
                    "7": {
                        "logprob": -0.1,
                        "rank": 1,
                        "decoded_token": "other",
                    },
                },
            ],
        }],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    capture = load_captured_logits(str(path))

    assert capture.input_ids.tolist() == [[154822, 154824, 42]]
    assert capture.token_positions == [0, 1]
    assert [token.token_id for token in capture.topk[0]][:2] == [154822, 154824]
    assert capture.topk[0][0].token_str == "[gMASK]"
    assert capture.metadata["capture_format"] == "vllm_text_completion_prompt_logprobs"


def test_native_vllm_prompt_logprobs_require_prompt_token_ids(tmp_path):
    path = tmp_path / "missing_ids.json"
    payload = {
        "object": "text_completion",
        "model": "glm-52",
        "choices": [{
            "index": 0,
            "text": "000",
            "token_ids": None,
            "prompt_logprobs": [None, {
                "154824": {"logprob": -1.0, "rank": 1},
            }],
        }],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="return_token_ids=true"):
        load_captured_logits(str(path))


def test_native_vllm_prompt_logprobs_use_paired_token_id_request(tmp_path):
    response_path = tmp_path / "logprob_response.json"
    request_path = tmp_path / "request.json"
    response_path.write_text(json.dumps({
        "object": "text_completion",
        "model": "glm-52",
        "choices": [{
            "index": 0,
            "text": "000",
            "prompt_logprobs": [
                None,
                {"154824": {"logprob": -23.9, "rank": 2}},
                {"154826": {"logprob": -0.1, "rank": 1}},
            ],
        }],
    }), encoding="utf-8")
    request_path.write_text(json.dumps({
        "model": "glm-52",
        "max_tokens": 1,
        "prompt": [154822, 154824, 154826],
        "stream": False,
        "prompt_logprobs": 1,
    }), encoding="utf-8")

    capture = load_captured_logits(
        str(response_path), request_path=str(request_path),
    )

    assert capture.input_ids.tolist() == [[154822, 154824, 154826]]
    assert capture.token_positions == [0, 1]
    assert capture.metadata["input_ids_source"] == "paired_request_prompt_ids"
    assert capture.metadata["paired_request_json"] == str(request_path.resolve())
    assert capture.metadata["prompt_logprobs_top_k"] == 1


def test_prompt_logprobs_topn_excludes_but_displays_fixed_request_token(tmp_path):
    response_path = tmp_path / "response.json"
    request_path = tmp_path / "request.json"
    response_path.write_text(json.dumps({
        "object": "text_completion",
        "choices": [{"prompt_logprobs": [None, {
            "9": {"logprob": -9.0, "rank": 100},
            "2": {"logprob": -0.1, "rank": 1},
        }]}],
    }), encoding="utf-8")
    request_path.write_text(json.dumps({
        "prompt": [1, 9], "prompt_logprobs": 1,
    }), encoding="utf-8")
    capture = load_captured_logits(str(response_path), request_path=str(request_path))
    replay_logits = torch.full((1, 12), -10.0)
    replay_logits[0, 3] = 5.0
    replay_logits[0, 9] = -2.0
    replay = LogitsCollection(
        token_positions=[0], logits=replay_logits,
        input_ids=torch.tensor([[1, 9]]), position_mode="captured_replay",
    )

    comparison = compare_captured_topk(
        capture.topk, replay, tokenizer=type("T", (), {"decode": lambda self, ids: str(ids[0])})(),
        top_k=1,
    )

    assert comparison.topn_mismatch_positions == {"1": [0]}
    assert comparison.topn_overlap_counts == {"1": [0]}
    assert [row.token_id for row in comparison.ref_topk[0]] == [2, 9]
    assert [row.token_id for row in comparison.quant_topk[0]] == [2, 3, 9]


def test_sustained_branch_hint_ignores_isolated_flips_and_builds_exact_prefix():
    from accuracy_checker.boundary_check import _detect_sustained_logits_branch

    n = 1024
    top1 = [1] * n
    top10 = [10] * n
    # An isolated early flip is not a branch.  The tail is a sustained regime
    # change in both actual Top-1 choice and Top-10 candidate overlap.
    top1[101] = 0
    top10[101] = 9
    for index in range(640, n):
        top1[index] = 0
        top10[index] = 1
    logits = LogitsData(
        token_positions=list(range(n)),
        all_token_positions=list(range(n)),
        topn_overlap_counts={"1": top1, "10": top10},
        input_ids=[list(range(n + 1))],
    )
    tokenizer = type("Tokenizer", (), {
        "decode": lambda self, ids: "|".join(str(value) for value in ids),
    })()

    branch = _detect_sustained_logits_branch(logits, tokenizer)

    assert branch is not None
    assert 620 <= branch["position"] <= 660
    assert branch["position"] != 101
    assert branch["prefix_end_token_id"] == branch["position"]
    assert branch["target_token_id"] == branch["position"] + 1
    assert branch["generation_prefix_token_count"] == branch["position"] + 1
    assert branch["recapture_prefix_token_count"] == branch["position"] + 2
    assert branch["post_flip_rate"] > branch["baseline_flip_rate"]
    assert branch["post_overlap"] < branch["baseline_overlap"]


def test_native_vllm_prompt_logprobs_auto_find_logprob_request(tmp_path):
    response_path = tmp_path / "logprob_response.json"
    response_path.write_text(json.dumps({
        "object": "text_completion",
        "choices": [{
            "prompt_logprobs": [None, {
                "2": {"logprob": -0.1, "rank": 1},
            }],
        }],
    }), encoding="utf-8")
    (tmp_path / "logprob_request.json").write_text(json.dumps({
        "prompt": [1, 2],
    }), encoding="utf-8")

    capture = load_captured_logits(str(response_path))

    assert capture.input_ids.tolist() == [[1, 2]]
    assert capture.metadata["input_ids_source"] == "paired_request_prompt_ids"


def test_paired_vllm_request_rejects_text_prompt(tmp_path):
    response_path = tmp_path / "response.json"
    request_path = tmp_path / "request.json"
    response_path.write_text(json.dumps({
        "object": "text_completion",
        "choices": [{
            "prompt_logprobs": [None, {
                "2": {"logprob": -0.1, "rank": 1},
            }],
        }],
    }), encoding="utf-8")
    request_path.write_text(json.dumps({"prompt": "hello"}), encoding="utf-8")

    with pytest.raises(ValueError, match="not re-tokenized"):
        load_captured_logits(str(response_path), request_path=str(request_path))


def _load_json(tmp_path, payload):
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_captured_logits(str(path))


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("dense", [False, True])
def test_sparse_nonmonotonic_positions_are_selected_exactly_once(tmp_path, batch, dense):
    rows = [[0, 10], [1, 11], [2, 12]] if dense else [[2, 12], [0, 10]]
    result = _load_json(tmp_path, {
        "input_ids": [1, 2, 3], "positions": [2, 0],
        "logits": [rows] if batch else rows,
        "topk": [[{"token_id": tid, "logprob": -1.}] for tid, _ in rows],
    })
    assert result.token_positions == [2, 0]
    assert result.logits.tolist() == [[2, 12], [0, 10]]
    assert [r[0].token_id for r in result.topk] == [2, 0]


def test_default_dense_batched_positions_follow_sequence_not_batch(tmp_path):
    result = _load_json(tmp_path, {"input_ids": [1, 2, 3], "logits": [[[1], [2], [3]]]})
    assert result.token_positions == [0, 1, 2]
    assert result.logits.tolist() == [[1], [2], [3]]


@pytest.mark.parametrize("payload", [
    {"positions": [1, 0], "logits": {"0": [1], "1": [2]}},
    {"records": [{"position": 1, "logits": [2]}, {"position": 0, "logits": [1]}]},
])
def test_explicit_row_keys_allow_permutation_without_double_selection(tmp_path, payload):
    result = _load_json(tmp_path, {"input_ids": [3, 4], **payload})
    assert result.token_positions == [1, 0]
    assert result.logits.tolist() == [[2], [1]]


@pytest.mark.parametrize("payload", [
    {"positions": [2], "logits": [[1]]},
    {"positions": [-1], "topk": [[{"id": 7}]]},
    {"positions": [1, 1], "logits": [[1], [2]]},
    {"positions": [1, 0], "logits": [[1], [2]]},
    {"positions": [1.5], "logits": [[1]]},
    {"positions": [0], "logits": [[1], [2], [3]]},
    {"positions": [], "logits": [[1], [2]]},
    {"logits": [[1]]},
    {"records": [{"position": 3, "logits": [1]}]},
    {"records": [{"logits": [1]}]},
])
def test_ambiguous_or_invalid_rows_fail_fast(tmp_path, payload):
    with pytest.raises(ValueError):
        _load_json(tmp_path, {"input_ids": [1, 2], **payload})


def _compare_native(capture):
    replay = LogitsCollection(
        token_positions=capture.token_positions, input_ids=capture.input_ids,
        logits=torch.tensor([[0., 2., 1., -1.]]), position_mode="captured_replay",
    )
    tok = type("T", (), {"decode": lambda self, ids: str(ids[0])})()
    return compare_captured_topk(capture.topk, replay, tok, top_k=10)


@pytest.mark.parametrize("rank", [2, 100, None])
def test_observed_token_alone_does_not_prove_an_extra_candidate_rank(tmp_path, rank):
    target = {"logprob": -5.}
    first = {"logprob": -.1}
    if rank is not None:
        target.update(rank=rank)
        first.update(rank=1)
    capture = _load_json(tmp_path, {
        "object": "text_completion",
        "choices": [{"prompt_token_ids": [3, 2], "prompt_logprobs": [None, {"2": target, "1": first}]}],
    })
    assert capture.metadata["prompt_logprobs_top_k"] == 1
    out = _compare_native(capture)
    assert out.available_top_k == 1
    assert out.ref_top1_margin == [None]
    assert out.token_wise_top1_match == [True]
    assert out.token_wise_topk_overlap == [1.]
    assert [t.token_id for t in out.ref_topk[0]] == [1, 2]


def test_paired_request_depth_and_ids_checked_with_response_ids(tmp_path):
    payload = {"object": "text_completion", "choices": [{
        "prompt_token_ids": [3, 2],
        "prompt_logprobs": [None, {"2": {"logprob": -.5, "rank": 2},
                                    "1": {"logprob": -.1, "rank": 1}}],
    }]}
    request, response = tmp_path / "request.json", tmp_path / "response.json"
    request.write_text(json.dumps({"prompt": [3, 2], "prompt_logprobs": 2}))
    response.write_text(json.dumps(payload))
    capture = load_captured_logits(str(response), str(request))
    assert capture.metadata["prompt_logprobs_top_k"] == 2
    out = _compare_native(capture)
    assert out.available_top_k == 2
    assert out.ref_top1_margin == pytest.approx([.4])
    assert out.topn_overlap_counts == {"1": [1], "2": [2]}
    request.write_text(json.dumps({"prompt": [3, 1], "prompt_logprobs": 2}))
    with pytest.raises(ValueError, match="token IDs differ"):
        load_captured_logits(str(response), str(request))


def test_no_known_rank_one_cannot_be_compared_as_top_one(tmp_path):
    capture = _load_json(tmp_path, {
        "object": "text_completion",
        "choices": [{"prompt_token_ids": [3, 2], "prompt_logprobs": [None, {
            "2": {"logprob": -.5, "rank": 2},
        }]}],
    })
    with pytest.raises(ValueError, match="missing rank 1"):
        _compare_native(capture)
