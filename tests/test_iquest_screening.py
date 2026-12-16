import json

import torch
from safetensors.torch import save_file

from accuracy_checker.l0_sanity import run_l0_sanity


def test_fused_expert_screening_preserves_key_and_scale_checks(tmp_path):
    ref, quant = tmp_path / "ref", tmp_path / "quant"
    for path in [ref, quant]:
        path.mkdir()
        (path / "config.json").write_text('{"model_type":"iquest_q1"}')
    prefix = "model.layers.1.mlp.experts."
    common = {key: torch.ones(4) for key in ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight")}
    fc, proj = torch.ones(2, 8, 4), torch.ones(2, 4, 4)
    save_file({**common, prefix+"fc": fc, prefix+"proj": proj}, ref / "model.safetensors")
    w13, w2 = (prefix+"routed_experts."+name for name in ("w13_weight", "w2_weight"))
    weights = {**common, w13: fc.to(torch.int8), w2: proj.to(torch.int8),
               w13+"_scale": torch.ones(2, 8, 1), w2+"_scale": torch.ones(2, 4, 1)}
    (quant / "quant_model_description.json").write_text(json.dumps({w13: "W8A8_DYNAMIC", w2: "W8A8_DYNAMIC"}))

    def screen():
        save_file(weights, quant / "model.safetensors")
        return {check.name: check.status for check in run_l0_sanity(str(ref), str(quant)).checks}

    assert "FAIL" not in screen().values()
    weights[w13+"_scale"][0, 0, 0] = float("nan")
    assert screen()["scale_offset_legality"] == "FAIL"
    del weights[w2]
    assert screen()["weight_key_completeness"] == "FAIL"
