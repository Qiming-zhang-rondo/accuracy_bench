"""MXFP8 activation QDQ (E8M0 block scale, saturating E4M3FN, ties to even)."""

from __future__ import annotations

import logging
from functools import lru_cache

import torch
from torch import Tensor


FP8_E4M3FN_MAX = 448.0
logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _has_ascend_mx_qdq(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    import torch_npu

    return (
        torch.npu.get_device_name(device).startswith("Ascend950")
        and hasattr(torch_npu, "npu_dynamic_mx_quant")
        and hasattr(torch_npu, "npu_anti_mx_quant")
    )


@lru_cache(maxsize=None)
def _log_backend(backend: str, scale_alg: int, block_size: int) -> None:
    logger.info("  [MXFP8 activation QDQ] backend=%s scale_alg=%d block_size=%d",
                backend, scale_alg, block_size)


def _float_exponent(magnitude: Tensor) -> Tensor:
    # FP32 biased exponent. Subnormals all map to -127, below either cutoff
    # where this is used. Bit extraction is exact immediately below powers of 2.
    return (magnitude.contiguous().view(torch.int32) >> 23) - 127


def _reference_qdq(x: Tensor, block_size: int, scale_alg: int) -> Tensor:
    width = x.shape[-1]
    values = x.float()
    tail = (-width) % block_size
    if tail:
        values = torch.nn.functional.pad(values, (0, tail))
    blocks = values.unflatten(-1, (-1, block_size))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # OCP MX uses floor(log2(amax)) - Emax; E4M3FN has Emax=8.
    exponent = (_float_exponent(amax) - 8).clamp_min(-127)
    scale = torch.exp2(exponent.float())
    if scale_alg == 1:
        # CuBALS chooses the smallest E8M0 scale covering amax / 448.
        carry = amax > FP8_E4M3FN_MAX * scale
        exponent = exponent + carry.to(exponent.dtype)
        scale = torch.where(carry, scale * 2, scale)

    scaled = blocks / scale
    # Private E4M3FN exponent, with a 2^-9 spacing for subnormals.
    step = torch.exp2((_float_exponent(scaled.abs()) - 3).clamp_min(-9).float())
    rounded = torch.round(scaled / step) * step
    result = rounded.clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX) * scale
    # Ascend anti_mx_quant treats scale code 0 as zero. Its BF16/FP16
    # conversion also saturates overflow, flushes NaNs and canonicalizes -0.
    result = torch.where(exponent == -127, blocks * 0.0, result)
    if x.dtype in (torch.bfloat16, torch.float16):
        bound = torch.finfo(x.dtype).max
        result = torch.where(torch.isfinite(amax), result.clamp(-bound, bound), 0.0)
        result = result.to(x.dtype)
        result = torch.where(result == 0, 0.0, result)
    else:
        result = torch.where(torch.isfinite(amax), result, float("nan"))
    return result.flatten(-2)[..., :width].to(x.dtype)


def mxfp8_fake_quant_per_block(
    x: Tensor,
    block_size: int = 32,
    scale_alg: int = 0,
) -> Tensor:
    """Quantize then dequantize independent last-axis blocks, including a short tail.

    scale_alg=0 selects OCP MX (IQuest dense and routed experts). Algorithm 1
    selects CuBALS. CPU and NPUs without native MX operators use FP32 arithmetic.
    """
    if block_size <= 0 or scale_alg not in (0, 1):
        raise ValueError("MXFP8 requires a positive block_size and scale_alg 0 or 1")
    if x.ndim == 0 or not x.is_floating_point():
        raise ValueError("MXFP8 requires floating-point activations with a channel axis")
    if x.numel() == 0:
        return x

    # anti_mx_quant reconstructs groups of 32. Flattening leading axes keeps
    # each row independent and the native operator's input rank bounded.
    native_dtype = x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    if block_size == 32 and native_dtype and _has_ascend_mx_qdq(x.device):
        import torch_npu

        _log_backend("ascend_native", scale_alg, block_size)
        width = x.shape[-1]
        rows = x.reshape(-1, width)
        # The FP32 kernel requires at least 32 channels. Zero padding leaves
        # the scale and payload of the original partial group unchanged.
        if x.dtype == torch.float32 and width < block_size:
            rows = torch.nn.functional.pad(rows, (0, block_size - width))
        payload, scales = torch_npu.npu_dynamic_mx_quant(
            rows, dst_type=torch.float8_e4m3fn, round_mode="rint", scale_alg=scale_alg,
        )
        restored = torch_npu.npu_anti_mx_quant(
            payload, scales, dst_type=x.dtype, src_type=torch.float8_e4m3fn,
        )
        return restored[..., :width].reshape(x.shape)

    _log_backend("torch_reference", scale_alg, block_size)
    return _reference_qdq(x, block_size, scale_alg)
