"""Qwen4 PLE row storage. Hash buffers and trainable projections live in HF."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)
_FLOAT = {"BF16", "F16", "F32"}


def _text_key(key):
    if key.startswith("layers."):
        return "model." + key
    return key.replace("model.language_model.", "model.", 1)


def _table_description(reader):
    """INT8 tables have only a .quant_type marker, not a .weight entry."""
    path = Path(reader.model_path) / "quant_model_description.json"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        desc = json.load(handle)
    return {_text_key(k): v for k, v in desc.items() if ".ngram_embedding." in k}


@dataclass(frozen=True)
class TablePart:
    start: int
    end: int
    filename: str
    key: str
    dtype: str
    quant_type: str
    scale_key: str | None = None
    scale_file: str | None = None
    group_size: int | None = None

    def read(self, reader, rows, dtype):
        """Gather identical local row IDs for payload and scales, even across files."""
        weights = reader._get_sf(self.filename).get_slice(self.key)[rows]
        if self.quant_type == "FLOAT":
            return weights.to(dtype)

        if self.quant_type == "FP8":
            # Global FP8 PLE scales use output-dtype multiplication.
            scale = reader._get_sf(self.scale_file).get_tensor(self.scale_key).reshape(())
            if not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid PLE global scale: {self.scale_key}")
            result = weights.to(dtype) * scale.to(dtype)
        else:
            scale = reader._get_sf(self.scale_file).get_slice(self.scale_key)[rows]
            if self.quant_type == "INT8_SYM":
                if not torch.isfinite(scale).all() or (scale <= 0).any():
                    raise ValueError(f"Invalid PLE INT8 group scale: {self.scale_key}")
                from .model_loader import dequantize_weight_dynamic
                result = dequantize_weight_dynamic(weights, scale, dtype=dtype)
            else:
                if (scale == 255).any():
                    raise ValueError(f"Invalid PLE E8M0 exponent 255: {self.scale_key}")
                from .model_loader import dequantize_weight_mxfp8
                result = dequantize_weight_mxfp8(weights, scale, dtype=dtype)
        if not torch.isfinite(result).all():
            raise ValueError(f"Non-finite PLE lookup after {self.quant_type} decode: {self.key}")
        return result


def _inspect_part(reader, name, key, filename, start, width, desc):
    weight = reader._get_sf(filename).get_slice(key)
    shape, storage = weight.get_shape(), weight.get_dtype()
    if len(shape) != 2 or shape[0] < 1 or shape[1] != width:
        raise ValueError(f"Invalid PLE table {key}: expected [rows, {width}], got {shape}")
    rows = shape[0]
    base = _text_key(key).removesuffix(".weight")
    # ModelSlim writes per-shard companion tensors. Some native FP8 exports
    # use a single floating-point scale shared by the entire table instead.
    keys = {base + ".scale", base + ".weight_scale", name + ".weight_scale"}
    matches = [pair for k in sorted(keys) if (pair := reader._resolve_key(k))[0] is not None]
    if len(matches) > 1 or any(reader._resolve_key(base + suffix)[0] is not None
                               for suffix in (".weight_offset", ".offset")):
        raise ValueError(f"Ambiguous scales or unsupported offset for PLE table {key}")
    scale_key, scale_file = matches[0] if matches else (None, None)
    group = None
    if storage in _FLOAT:
        if scale_key:
            raise ValueError(f"Unexpected scale {scale_key} for floating PLE table {key}")
        scheme = "FLOAT"
    else:
        if not scale_key:
            raise ValueError(f"Missing PLE scale for {key} ({storage})")
        scale = reader._get_sf(scale_file).get_slice(scale_key)
        dims, fmt = scale.get_shape(), scale.get_dtype()
        local = _text_key(scale_key)
        if (storage == "I8" and local == base + ".scale" and fmt == "F32"
                and len(dims) == 2 and dims[0] == rows and dims[1] > 0 and width % dims[1] == 0):
            scheme, group = "INT8_SYM", width // dims[1]
        elif (storage in {"F8_E4M3", "U8"} and local == base + ".weight_scale" and fmt == "U8"
              and width % 32 == 0 and dims == [rows, width // 32]):
            scheme, group = "W8A8_MXFP8", 32
        elif (storage == "F8_E4M3" and local == name + ".weight_scale" and fmt in _FLOAT
              and dims in ([], [1], [1, 1])):
            scheme = "FP8"
        else:
            raise ValueError(f"Unsupported PLE layout: {key} {storage}{shape}, {scale_key} {fmt}{dims}. "
                             "Expected INT8_SYM + grouped F32 .scale, MXFP8 + U8 .weight_scale "
                             "(group 32), or FP8 + one global floating .weight_scale")
    markers = {base + ".quant_type", name + ".quant_type", base + ".weight", name + ".weight"}
    if scheme == "W8A8_MXFP8":
        markers.add(base + ".weight_scale")
    if storage == "U8" and not any(desc.get(k) == "W8A8_MXFP8" for k in markers):
        raise ValueError(f"Ambiguous PLE U8 payload without W8A8_MXFP8 descriptor: {key}")
    for marker in markers:
        if marker in desc and desc[marker] != scheme:
            raise ValueError(f"PLE descriptor mismatch for {marker}: {desc[marker]!r} vs {scheme}")
    return TablePart(start, start + rows, filename, key, storage, scheme, scale_key, scale_file, group)


class MMapNGramEmbedding(nn.Module):
    """Gather only requested rows of an unsharded or row-sharded PLE table.

    The CPU marker is intentionally not a parameter or buffer. The HF caller
    moves IDs to weight.device and transfers only the resulting vectors back.
    """
    def __init__(self, reader, name, shape, dtype):
        super().__init__()
        self.reader = reader
        self.shape = tuple(shape)
        self.weight = torch.empty(0, dtype=dtype, device="cpu")
        name = _text_key(name)
        pattern = re.compile(re.escape(name) + r"(?:\.shard_(\d+))?\.weight")
        keys = []
        for key, filename in reader.weight_map.items():
            match = pattern.fullmatch(_text_key(key))
            if match:
                keys.append((int(match[1]) if match[1] is not None else -1, key, filename))
        keys.sort()
        if keys and [i for i, _, _ in keys] not in ([-1], list(range(len(keys)))):
            raise ValueError(f"Non-contiguous or ambiguous PLE shards: {name}")
        if not hasattr(reader, "_ple_desc"):
            reader._ple_desc = _table_description(reader)
        desc = reader._ple_desc
        self.parts = []
        offset = 0
        for _, key, filename in keys:
            part = _inspect_part(reader, name, key, filename, offset, self.shape[1], desc)
            self.parts.append(part)
            offset = part.end
        if not self.parts or offset != self.shape[0]:
            raise ValueError(f"Missing/incomplete PLE table {name}: {offset} rows, expected {self.shape[0]}")
        if len({(p.quant_type, p.group_size) for p in self.parts}) != 1:
            raise ValueError(f"Inconsistent PLE quantization across shards: {name}")
        self.quant_type = self.parts[0].quant_type
        self.group_size = self.parts[0].group_size
        logger.info("  [Qwen4 PLE] %s: %s, group=%s, shape=%s, shards=%d, mmap -> %s",
                    name, self.quant_type, self.group_size, self.shape, len(keys), dtype)

    def forward(self, ids):
        return self.lookup(ids, self.weight.dtype)

    def lookup(self, ids, dtype):
        """Diagnostics can request FP32 before the runtime dtype rounds a row."""
        flat = ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if flat.numel() and (flat.min() < 0 or flat.max() >= self.shape[0]):
            raise IndexError("PLE row ID outside checkpoint table")
        unique, inverse = flat.unique(sorted=True, return_inverse=True)
        values = torch.empty((unique.numel(), self.shape[1]), dtype=dtype, device="cpu")
        # Cap the temporary FP32 decode even for a long prompt with many heads.
        chunk = max(1, (16 << 20) // (4 * self.shape[1]))
        lo = 0
        for part in self.parts:
            hi = int(torch.searchsorted(unique, part.end))
            for start in range(lo, hi, chunk):
                stop = min(start + chunk, hi)
                rows = (unique[start:stop] - part.start).tolist()
                values[start:stop] = part.read(self.reader, rows, dtype)
            lo = hi
        return values[inverse].reshape(*ids.shape, self.shape[1])


def probe_ple_tables(path, table_map):
    """L0 compares logical table shapes, even if shard boundaries changed."""
    from .model_loader import ShardWeightReader
    reader = ShardWeightReader(path, table_map)
    shapes, consumed = {}, set()
    try:
        for key, filename in table_map.items():
            if not key.endswith(".weight"):
                continue
            name = _text_key(key).split(".ngram_embedding.", 1)[0] + ".ngram_embedding"
            shape = reader._get_sf(filename).get_slice(key).get_shape()
            if len(shape) != 2 or min(shape) < 1:
                raise ValueError(f"Invalid PLE table shape for {key}: {shape}")
            rows, width = shapes.get(name, (0, shape[1]))
            shapes[name] = (rows + shape[0], width)
        for name, shape in shapes.items():
            table = MMapNGramEmbedding(reader, name, shape, torch.float32)
            # Reuse runtime validation, with at most two rows per shard.
            for part in table.parts:
                consumed.add(part.key)
                if part.scale_key:
                    consumed.add(part.scale_key)
                sample = part.read(reader, [0, part.end - part.start - 1], torch.float32)
                if not torch.isfinite(sample).all():
                    raise ValueError(f"Non-finite PLE table sample: {part.key}")
        if consumed != set(table_map):
            raise ValueError(f"Unexpected PLE keys: {sorted(set(table_map) - consumed)[:3]}")
        return shapes
    finally:
        reader.close()
