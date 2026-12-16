"""Boundary uses the same main decoder for captured-ID replay and generation."""
import json

import pytest
import torch
from safetensors.torch import save_file

from accuracy_checker.inference_check import (
    _hf_create_skeleton, _hf_load_weights, _hf_replay_logits, distribute_model,
    hf_inference_check,
)
from accuracy_checker.iquest_q1 import IQuestQ1Config, IQuestQ1ForCausalLM


def _write_checkpoint(tmp_path, quantized):
    config = IQuestQ1Config(
        vocab_size=32, hidden_size=16, head_dim=8, rotary_dim=4, num_experts=4,
        num_experts_per_tok=2, intermediate_size=12, dense_intermediate_size=20,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        first_layers_types=["full_attention"], last_layers_types=["sliding_attention"],
        num_hybrid_layers_block=0, sliding_window=3, pad_token_id=0,
    )
    reference = IQuestQ1ForCausalLM(config).eval()
    rng = torch.Generator().manual_seed(41)
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if "norm.weight" in name:
                p.fill_(1)
            else:
                p.normal_(std=.14, generator=rng)
    config.save_pretrained(tmp_path)
    tensors = dict(reference.state_dict())
    if quantized:
        desc = {name: "FLOAT" for name in tensors}
        for old, new in (("fc", "w13_weight"), ("proj", "w2_weight")):
            prefix = "model.layers.1.mlp.experts."
            name = prefix + "routed_experts." + new
            w = tensors.pop(prefix + old)
            del desc[prefix + old]
            scale = w.abs().amax(-1, keepdim=True) / 127
            payload = (w / scale).round().clamp(-127, 127).to(torch.int8)
            tensors[name] = payload
            tensors[name + "_scale"] = scale
            w.copy_(payload.float() * scale)
            desc[name] = "W8A8_DYNAMIC"
        (tmp_path / "quant_model_description.json").write_text(json.dumps(desc))
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return reference


@pytest.mark.parametrize("quantized", [False, True], ids=["official-fused", "msmodelslim-w8"])
def test_boundary_streamed_experts_logits_and_generation(tmp_path, quantized):
    reference = _write_checkpoint(tmp_path, quantized)
    model, is_quant, streaming = _hf_create_skeleton(str(tmp_path), torch.float32, False)
    assert is_quant == quantized and streaming
    assert all(p.numel() == 1 for p in model.model.layers[1].mlp.experts.parameters())
    distribute_model(model, ["cpu"])
    _hf_load_weights(model, str(tmp_path), torch.float32, ["cpu"], is_quant,
                     False, streaming, False, expert_chunk_size=2)
    model.eval()
    ids = torch.tensor([[3, 17, 8, 11, 5]])
    positions = [4, 1]
    projected_lengths = []
    hook = model.lm_head.register_forward_pre_hook(
        lambda module, inputs: projected_lengths.append(inputs[0].shape[1]))
    try:
        replay = _hf_replay_logits(model, ids, positions, "cpu", verbose=False)
    finally:
        hook.remove()
    assert projected_lengths == [len(positions)]
    with torch.no_grad():
        torch.testing.assert_close(replay.logits, reference(ids, use_cache=False).logits[0, positions])
        torch.testing.assert_close(replay.input_ids, ids)
        assert replay.token_positions == positions
        # Compare sampled positions' predictions over actual prefill + decode
        # against a fresh no-cache forward of the same prefix each time.
        expected = ids
        for _ in range(3):
            token = reference(expected, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            expected = torch.cat((expected, token), dim=-1)
        actual = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                use_cache=True, max_new_tokens=3, eos_token_id=None)
    torch.testing.assert_close(actual, expected)


def test_boundary_tp_rejected_before_loading(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "iquest_q1"}')
    with pytest.raises(ValueError, match="prefill_parallel pp"):
        hf_inference_check(str(tmp_path), devices="npu:0,1", prefill_parallel="tp")


def test_device_lists_support_cpu_and_npu_shorthand():
    from accuracy_checker.inference_check import parse_devices
    from run_accuracy_check import _parse_dev_list

    for parser in (parse_devices, _parse_dev_list):
        assert parser("cpu") == ["cpu"]
        assert parser("npu:0,1") == ["npu:0", "npu:1"]


def test_standalone_inference_and_fallback_logits(tmp_path, monkeypatch):
    import sys
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    import run_accuracy_check as cli
    from accuracy_checker import inference_html
    from accuracy_checker.model_loader import load_model_for_comparison

    _write_checkpoint(tmp_path, quantized=True)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
        WordLevel({str(i): i for i in range(32)}, unk_token="0")), unk_token="0")
    tokenizer.save_pretrained(tmp_path)
    path = str(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_accuracy_check.py", "--mode", "inference",
        "--quant_model", path, "--ref_model", path, "--device", "cpu", "--dtype", "float32",
        "--prompt", "7", "--max_new_tokens", "2", "--output_dir", path])
    # Keep the user's repo-root latest_inference.html link out of this test.
    monkeypatch.setattr(inference_html, "_update_latest_symlink", lambda path: None)
    args = cli.parse_args()
    cli._mode_inference(args)
    assert "ref vs quant" in (tmp_path / "inference_report.html").read_text()
    comparison = cli._run_logits(args, "cpu", "cpu", torch.float32)
    assert comparison.token_wise_top1_match == [True, True]
    with pytest.raises(ValueError, match="quant_method dequantize"):
        load_model_for_comparison(path, device="cpu", use_fake_quant=True)
