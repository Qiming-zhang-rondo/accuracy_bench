"""Shared native generation cache invariants, independent of device placement."""
import pytest
import torch

from accuracy_checker.prefix_cache import PrefixCache, append_tokens


@pytest.mark.parametrize("dim", [1, 2])
def test_token_storage_amortized_append_including_empty_groups(dim):
    state = {}
    shape = (2, 67, 4) if dim == 1 else (2, 3, 67, 4)
    x = torch.randn(*shape, dtype=torch.bfloat16)
    empty = append_tokens(state, "kv", x.narrow(dim, 0, 0), dim)
    assert empty.numel() == 0
    addresses = set()
    for i in range(67):
        actual = append_tokens(state, "kv", x.narrow(dim, i, 1), dim)
        torch.testing.assert_close(actual, x.narrow(dim, 0, i + 1))
        addresses.add(actual.data_ptr())
    assert len(addresses) <= 5
    for wrong in (x.float(), x[:1], x[..., :2], x.to("meta")):
        with pytest.raises(ValueError, match="Token cache"):
            append_tokens(state, "kv", wrong, dim)
    with pytest.raises(ValueError, match="dimension"):
        append_tokens(state, "kv", x, 3 - dim)


def test_prefix_cache_validation_and_generation_keyword_compatibility():
    model = torch.nn.Identity()
    ids = torch.tensor([[1, 2, 3], [1, 2, 3]])
    resolve = PrefixCache.resolve
    assert resolve(model, ids, None, None, False, None, None) is None
    state = resolve(model, ids, torch.ones_like(ids), torch.arange(3)[None], True, None, None)
    assert state.get_seq_length() == 0
    state.seen_tokens = 3
    step = ids[:, :1]
    for past, cache in [(state, None), (None, state), (state, state)]:
        assert resolve(model, step, torch.ones(2, 4), torch.tensor([[3]]), True, past, cache) is state
    for bad_model, inputs, mask, pos, use, other in (
        (torch.nn.Identity(), step, None, None, True, None),
        (model, step[:1], None, None, True, None),
        (model, ids, None, None, True, None),
        (model, step, torch.zeros(2, 4), None, True, None),
        (model, step, torch.ones(2, 3), None, True, None),
        (model, step, None, torch.tensor([[0]]), True, None),
        (model, step, None, None, False, None),
        (model, step, None, None, True, PrefixCache()),
    ):
        with pytest.raises(ValueError):
            resolve(bad_model, inputs, mask, pos, use, state, other)
    assert state.get_seq_length() == 3


def test_boundary_fails_if_generator_loses_cache_and_removes_observer():
    from types import SimpleNamespace
    from accuracy_checker.inference_check import _observe_decode

    class BadDecoder(torch.nn.Module):
        def forward(self, input_ids):
            return SimpleNamespace(past_key_values=None)

    model = BadDecoder()
    with pytest.raises(RuntimeError, match="lost the prefix cache"):
        with _observe_decode(model, "kimi_k31", True):
            model(input_ids=torch.tensor([[3, 7]]))
    assert not model._forward_hooks
