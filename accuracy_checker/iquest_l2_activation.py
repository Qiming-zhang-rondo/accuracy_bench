"""Activation QDQ for materialized IQuest experts in layer replay."""

from types import MethodType

import torch


def install_iquest_streaming_experts(mlp, comparator, reader, prefix, quant_desc,
                                    device, is_quant, is_ct, apply_activation_quant):
    """Keep the expert module hookable while loading only routed experts."""
    experts = mlp.experts
    had_instance_forward = "forward" in experts.__dict__
    original_instance_forward = experts.__dict__.get("forward")

    def forward(module, x, weights, indices):
        out = torch.zeros_like(x, dtype=torch.float32)
        for expert in indices.unique().tolist():
            tokens, slots = torch.where(indices == expert)
            projected = comparator._streaming_expert_forward(
                expert, x[tokens], device, prefix, reader, quant_desc,
                is_quant, is_ct, mlp, apply_activation_quant=apply_activation_quant,
            )
            out.index_add_(0, tokens, projected.float() * weights[tokens, slots, None])
        return out.to(x.dtype)

    experts.forward = MethodType(forward, experts)

    def cleanup():
        if had_instance_forward:
            experts.forward = original_instance_forward
        else:
            experts.__dict__.pop("forward", None)

    return cleanup
