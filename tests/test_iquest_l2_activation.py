from types import SimpleNamespace

import torch

from accuracy_checker.iquest_l2_activation import install_iquest_streaming_experts
from accuracy_checker.iquest_q1 import IQuestQ1Experts, IQuestQ1MoE


def test_iquest_experts_match_l1_streaming_qdq(monkeypatch):
    from accuracy_checker import layer1_block_compare as l1

    config = SimpleNamespace(num_experts=2, intermediate_size=3, hidden_size=4, num_experts_per_tok=2)
    moe = IQuestQ1MoE(config)
    torch.manual_seed(7)
    for parameter in moe.parameters():
        torch.nn.init.normal_(parameter)
    prefix = "model.layers.2.mlp.experts"
    reader = SimpleNamespace(weight_map={prefix + ".fc": "x", prefix + ".proj": "x"})
    desc = {prefix + ".fc": "W8A8_DYNAMIC", prefix + ".proj": "W8A8_DYNAMIC"}
    checker = object.__new__(l1.ShardedBlockComparator)
    checker.dtype, checker.activation_quant = torch.float32, True
    checker.activation_quant_type, checker.activation_quant_backend = "AUTO", "torch"
    checker.activation_quant_group_size, checker.verbose = 128, False
    monkeypatch.setattr(
        "accuracy_checker.iquest_experts.load_iquest_expert",
        lambda reader, prefix, eid, desc, dtype, device, num_experts: (moe.experts.fc[eid], moe.experts.proj[eid]),
    )
    inputs = torch.randn(4, 4)
    weights = torch.tensor([[0.7, 0.3], [0.8, 0.2], [0.6, 0.4], [0.5, 0.5]])
    indices = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]])
    expected = torch.zeros_like(inputs)
    for eid in range(2):
        tokens, slots = torch.where(indices == eid)
        value = checker._streaming_expert_forward(
            eid, inputs[tokens], "cpu", prefix, reader, desc, True, False, moe,
            apply_activation_quant=True,
        )
        expected.index_add_(0, tokens, value * weights[tokens, slots, None])
    calls = []
    hook = moe.experts.register_forward_hook(lambda module, args, output: calls.append(output))
    original_forward = moe.experts.forward
    cleanup = install_iquest_streaming_experts(
        moe, checker, reader, prefix, desc, "cpu", True, False, True,
    )
    try:
        torch.testing.assert_close(moe.experts(inputs, weights, indices), expected)
        assert len(calls) == 1
    finally:
        cleanup()
        hook.remove()
    assert moe.experts.forward == original_forward
