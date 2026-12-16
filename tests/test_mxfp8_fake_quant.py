from unittest.mock import patch

import pytest
import torch

from accuracy_checker.mxfp8_fake_quant import mxfp8_fake_quant_per_block


@pytest.mark.parametrize("scale_alg, expected_max", [(0, 448.0), (1, 480.0)])
def test_scale_selection_and_saturation(scale_alg, expected_max):
    # The 448 row has scale 1 under both algorithms. For 480 the scales
    # are 1 and 2, which also changes subnormal rounding in that row.
    x = torch.zeros(2, 32)
    x[0, :3] = torch.tensor([448.0, -448.0, 2**-9])
    x[1, :3] = torch.tensor([480.0, -480.0, 2**-9])
    expected = x.clone()
    expected[1, :3] = torch.tensor(
        [expected_max, -expected_max, 2**-9 if scale_alg == 0 else 0.0]
    )
    actual = mxfp8_fake_quant_per_block(x, scale_alg=scale_alg)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if scale_alg == 0:
        torch.testing.assert_close(mxfp8_fake_quant_per_block(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_alg", [0, 1])
def test_e4m3_round_to_nearest_even(dtype, scale_alg):
    # The block max fixes scale=1. Expected numbers are exact E4M3FN
    # values, including a subnormal-to-normal carry and exponent carries.
    samples = [
        0, 2**-10, 3 * 2**-10, 15 * 2**-10, 1.0625, 1.1875,
        1.9375, 3.875, 248, 432, 448,
    ]
    rounded = [0, 0, 2**-8, 2**-6, 1, 1.25, 2, 4, 256, 448, 448]
    x = torch.zeros(32, dtype=dtype)
    expected = torch.zeros_like(x)
    n = len(samples)
    x[:n] = torch.tensor(samples, dtype=dtype)
    x[n : 2 * n] = -x[:n]
    expected[:n] = torch.tensor(rounded, dtype=dtype)
    expected[n : 2 * n] = -expected[:n]
    torch.testing.assert_close(
        mxfp8_fake_quant_per_block(x, scale_alg=scale_alg), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("width", [70, 96])
@pytest.mark.parametrize("scale_alg", [0, 1])
def test_each_last_axis_group_has_its_own_scale(width, scale_alg):
    # Three groups per token, optionally ending in a six-element tail.
    # Noncontiguous [batch, seq, hidden] catches accidental flattening or
    # quantization across tokens and silent passthrough of a partial row.
    x = torch.zeros(2, width, 2, dtype=torch.bfloat16).transpose(1, 2)
    expected = torch.zeros_like(x)
    for batch in range(2):
        for token in range(2):
            for group in range(3):
                start = 32 * group
                if (batch, token, group) == (0, 0, 0):
                    continue  # Whole zero block.
                scale = 2.0 ** (batch - 2 * token - 2 * group)
                x[batch, token, start:start + 3] = torch.tensor(
                    [448 * scale, 2**-9 * scale, 1.9375 * scale]
                )
                expected[batch, token, start:start + 3] = torch.tensor(
                    [448 * scale, 2**-9 * scale, 2 * scale]
                )
    assert not x.is_contiguous()
    torch.testing.assert_close(
        mxfp8_fake_quant_per_block(x, scale_alg=scale_alg), expected, rtol=0, atol=0
    )


def _edge_blocks(dtype):
    x = torch.zeros(4, 64, dtype=dtype)
    x[:, 32:35] = torch.tensor([448.0, 1.9375, -1.9375])
    # Scale code 0. FP16 cannot represent nonzero numbers this small.
    if dtype != torch.float16:
        x[0, :2] = torch.tensor([2**-120, -2**-120])
    x[0, 2] = -0.0
    # A single nonfinite value produces scale code 255 for the block.
    x[1, :2] = torch.tensor([float("nan"), 1.0])
    x[2, :2] = torch.tensor([float("-inf"), -1.0])
    x[3, :2] = torch.tensor([torch.finfo(dtype).max, -torch.finfo(dtype).max])
    return x


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_alg", [0, 1])
def test_exceptional_scale_codes_and_saturating_output(dtype, scale_alg):
    x = _edge_blocks(dtype)
    y = mxfp8_fake_quant_per_block(x, scale_alg=scale_alg)
    assert torch.count_nonzero(y[0, :32]) == 0
    if dtype == torch.float32:
        assert y[1:3, :32].isnan().all()
    else:
        assert torch.count_nonzero(y[1:3, :32]) == 0
        assert not y[:3, :32].signbit().any()

    # The largest finite input rounds above the output range with algorithm
    # 1. Casting the result to FP16/BF16 saturates to its largest finite value.
    if scale_alg == 0:
        max_out = 448.0 * 2**(7 if dtype == torch.float16 else 119)
    else:
        max_out = float("inf") if dtype == torch.float32 else torch.finfo(dtype).max
    torch.testing.assert_close(y[3, :2], x.new_tensor([max_out, -max_out]), rtol=0, atol=0)
    other_group = x[:, 32:].clone()
    other_group[:, 1:3] = x.new_tensor([2.0, -2.0])
    torch.testing.assert_close(y[:, 32:], other_group, rtol=0, atol=0)


@pytest.fixture(scope="module")
def ascend950():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    device = torch.device("npu", torch.npu.current_device())
    if not torch.npu.get_device_name(device).startswith("Ascend950"):
        pytest.skip("native MXFP8 oracle requires Ascend 950")
    if not all(hasattr(torch_npu, name) for name in ("npu_dynamic_mx_quant", "npu_anti_mx_quant")):
        pytest.skip("native MXFP8 quant and anti-quant operators unavailable")
    return torch_npu, device


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_alg", [0, 1])
def test_cpu_and_npu_match_native_oracle(ascend950, dtype, scale_alg):
    torch_npu, device = ascend950
    # Four independent rows, two full blocks and a six-element tail.
    # The first block exercises scale codes 0 and 255. The tail exercises
    # both scale algorithms at the same 480 boundary as the CPU test.
    x = torch.zeros(4, 70, dtype=dtype)
    x[:, :64] = _edge_blocks(dtype)
    x[:, 64:] = x.new_tensor([480.0, 2**-9, -480.0, 1.9375, 15 * 2**-10, 0])
    rows = x.to(device)
    payload, scales = torch_npu.npu_dynamic_mx_quant(
        rows, axis=-1, block_size=32, round_mode="rint",
        dst_type=torch.float8_e4m3fn, scale_alg=scale_alg,
    )
    scale_codes = scales.cpu().contiguous().view(torch.uint8).reshape(len(x), -1)
    assert scale_codes[:3, 0].tolist() == [0, 255, 255]
    expected = torch_npu.npu_anti_mx_quant(
        payload, scales, dst_type=dtype, src_type=torch.float8_e4m3fn,
    ).cpu().reshape(2, 2, 70)
    torch.testing.assert_close(
        mxfp8_fake_quant_per_block(x.reshape_as(expected), scale_alg=scale_alg),
        expected, rtol=0, atol=0, equal_nan=True,
    )
    with patch.object(torch_npu, "npu_dynamic_mx_quant", wraps=torch_npu.npu_dynamic_mx_quant) as quant:
        actual = mxfp8_fake_quant_per_block(rows.reshape_as(expected), scale_alg=scale_alg)
        quant.assert_called_once()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)


def test_short_fp32_rows_match_padded_native_group(ascend950):
    torch_npu, device = ascend950
    rows = torch.tensor([[448., 1.9375, -1.9375], [480., 248., -250.]], device=device)
    padded = torch.nn.functional.pad(rows, (0, 32 - rows.shape[-1]))
    payload, scales = torch_npu.npu_dynamic_mx_quant(padded, dst_type=torch.float8_e4m3fn)
    expected = torch_npu.npu_anti_mx_quant(
        payload, scales, dst_type=rows.dtype, src_type=torch.float8_e4m3fn,
    )[:, :rows.shape[-1]]
    torch.testing.assert_close(mxfp8_fake_quant_per_block(rows).cpu(), expected.cpu(), rtol=0, atol=0)
