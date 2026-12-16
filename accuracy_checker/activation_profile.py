"""Read-only, bounded activation summaries for an existing L1 prefill."""

import math
from contextlib import ExitStack, contextmanager

import torch
from torch import nn

# Diagnostic heuristic, not a quantization or accuracy threshold.
OUTLIER_RMS = 6.0
_MAX_TILE_ELEMENTS = 2 ** 21
_HEAT_ROWS, _HEAT_COLS = 16, 48


@torch.no_grad()
def summarize_activation(x, module="block_output", space="ref_native"):
    """Summarize unpadded [B,S,...] (or [S,D]) without retaining activations.

    Collapse trailing axes (e.g. DeepSeek-V4's stream × hidden) in row-major
    order. Frequencies count all B*S tokens. The heatmap takes maxima across
    batches; the signed peak's batch and position are reported separately.
    """
    info = {"module": module, "space": space}
    if not isinstance(x, torch.Tensor) or x.ndim < 2 or not x.numel():
        return {**info, "error": "empty or unsupported activation"}
    info["shape"] = list(x.shape)
    info["dtype"] = str(x.dtype)
    if not x.is_floating_point():
        return {**info, "error": "expected a floating-point activation"}
    x = x.detach()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    batch, seq = x.shape[:2]
    width = math.prod(x.shape[2:])
    # Align tiles and token bins so no boundary can lose or double-count
    # tokens. A very long sequence may require several tiles per heatmap row.
    max_rows = max(1, _MAX_TILE_ELEMENTS // width)
    row_step = math.ceil(seq / _HEAT_ROWS)
    if row_step > max_rows:
        row_step = math.ceil(row_step / max_rows) * max_rows
    tile = max_rows if row_step > max_rows else (max_rows // row_step) * row_step
    col_step = math.ceil(width / _HEAT_COLS)
    bins = torch.zeros((math.ceil(seq / row_step), width), device=x.device, dtype=torch.float32)
    hits = torch.zeros(width, device=x.device, dtype=torch.int32)
    bad_rows = hits.new_zeros(())
    sum_sq = bins.new_zeros(())
    for b in range(batch):
        for start in range(0, seq, tile):
            # Slice first: reshape may need to copy non-contiguous inputs.
            rows = x[b, start:start + tile].reshape(-1, width).float()
            row_energy = rows.square().sum(dim=1, keepdim=True)
            sum_sq += row_energy.sum()
            values = rows.abs()
            mask = values > OUTLIER_RMS * (row_energy / width).sqrt()
            hits += mask.sum(0, dtype=torch.int32)
            bad_rows += mask.any(1).sum(dtype=torch.int32)
            # One reduction per tile, not a kernel launch per heatmap bin.
            if values.shape[0] > row_step:
                pad = -values.shape[0] % row_step
                if pad:
                    values = nn.functional.pad(values, (0, 0, 0, pad))
                maxima = values.view(-1, row_step, width).amax(1)
            else:
                maxima = values.amax(0, keepdim=True)
            first = start // row_step
            dest = bins[first:first + maxima.shape[0]]
            dest.copy_(torch.maximum(dest, maxima))

    energy = sum_sq.item()
    if not math.isfinite(energy):
        return {**info, "error": "non-finite activation or RMS overflow"}
    rms = math.sqrt(energy / (batch * seq * width))
    bins, hits = bins.cpu(), hits.cpu()
    channel_peaks = bins.amax(0)
    channel = int(channel_peaks.argmax())
    peak = channel_peaks[channel].item()
    # Only read back the winning channel within its peak bin. Resolve ties
    # deterministically by channel, then token bin, then batch and position.
    start = int(bins[:, channel].argmax()) * row_step
    column = channel
    view = x[:, start:start + row_step]
    coordinates = []
    for size in reversed(x.shape[2:]):
        coordinates.append(column % size)
        view = view.select(-1, column % size)
        column //= size
    if x.ndim > 3:
        info["channel_shape"] = list(x.shape[2:])
        info["peak_channel_coordinates"] = coordinates[::-1]
    view = view.cpu().float()
    peak_batch, offset = divmod(int(view.abs().argmax()), view.shape[1])
    tokens = batch * seq
    leaders = sorted(hits.nonzero().flatten().tolist(),
                     key=lambda i: (-int(hits[i]), -float(channel_peaks[i]), i))
    heatmap = [group.amax(dim=1) for group in bins.split(col_step, dim=1)]
    return {
        **info, "tokens": tokens, "channels": width, "rms": rms,
        "peak_abs": peak, "peak_value": view[peak_batch, offset].item(),
        "peak_batch": peak_batch, "peak_token": start + offset, "peak_channel": channel,
        "peak_over_rms": peak / rms if rms else 0.0,
        "peak_channel_hits": int(hits[channel]), "peak_channel_rate": int(hits[channel]) / tokens,
        "threshold": OUTLIER_RMS, "outlier_tokens": int(bad_rows),
        "outlier_channels": len(leaders),
        "top_channels": [
            {"channel": i, "hits": int(hits[i]), "rate": int(hits[i]) / tokens,
             "peak_abs": float(channel_peaks[i])}
            for i in leaders[:5]
        ],
        "token_bin_size": row_step, "channel_bin_size": col_step,
        "heatmap": [[float(f"{v:.5g}") for v in row]
                    for row in torch.stack(heatmap, dim=1).tolist()],
    }


def _input_sites(layer):
    # Probe the actual first query (or fused QKV) projection, not the
    # previous block's output. Some wrappers expose unused alternatives
    # (e.g. both q_proj and q_a_proj) or aliases of the very same module.
    seen = set()
    for parent in ("self_attn", "linear_attn", "attention", "self_attention", "attn"):
        attn = getattr(layer, parent, None)
        for name in ("q_proj", "q_a_proj", "qkv_proj", "in_proj_qkv", "in_proj_qkvz",
                     "wq", "wq_a", "query_key_value", "qkv"):
            child = getattr(attn, name, None)
            if isinstance(child, nn.Module) and id(child) not in seen:
                seen.add(id(child))
                yield "attention_input", f"{parent}.{name}", child
    for name in ("mlp", "block_sparse_moe", "moe", "ffn", "feed_forward"):
        child = getattr(layer, name, None)
        if isinstance(child, nn.Module) and id(child) not in seen:
            seen.add(id(child))
            yield "ffn_input", name, child


def _input_tensor(args, kwargs):
    if args:
        return args[0]
    return next((kwargs[k] for k in ("hidden_states", "input", "x", "hidden")
                 if k in kwargs), None)


def _install_probes(stack, profile, layer, side, space):
    # One layout per side. Ref and Quant may run on different worker threads.
    layout = None

    def remember_layout(_module, args, kwargs):
        nonlocal layout
        hidden = _input_tensor(args, kwargs)
        if isinstance(hidden, torch.Tensor) and hidden.ndim >= 3:
            layout = tuple(hidden.shape[:2])

    def record(site, module, x):
        dest = profile.setdefault(site, {})
        if side in dest:
            # A projection invoked on multiple chunks does not supply absolute
            # token offsets. Do not present its last call as the whole prompt.
            dest[side] = {"module": module, "space": space, "error": "multiple calls at this site"}
            return
        original_shape = None
        if layout is not None and isinstance(x, torch.Tensor) and x.ndim >= 2:
            # A flattened MoE entrance still preserves batch-major order.
            # A routed subset or a single short chunk has no known offsets.
            if x.ndim == 2 and x.shape[0] == math.prod(layout):
                original_shape = list(x.shape)
                x = x.unflatten(0, layout)
            elif x.ndim == 2 or tuple(x.shape[:2]) != layout:
                dest[side] = {"module": module, "space": space, "shape": list(x.shape),
                              "error": "activation does not cover the decoder token layout"}
                return
        stats = summarize_activation(x, module, space)
        if original_shape:
            stats["original_shape"] = original_shape
        # Qwen4 packs its HC streams on the last axis. Preserve the physical
        # tensor shape and report the stream/channel pair for the peak.
        if site == "block_output" and "peak_channel" in stats and x.ndim == 3:
            hc = getattr(layer, "mlp_hyper_connection", None)
            streams, width = getattr(hc, "hc_count", None), getattr(hc, "hidden_size", None)
            if streams and width and streams * width == x.shape[-1]:
                stats["channel_shape"] = [streams, width]
                stats["peak_channel_coordinates"] = list(divmod(stats["peak_channel"], width))
        dest[side] = stats

    stack.callback(layer.register_forward_pre_hook(remember_layout, with_kwargs=True).remove)
    for site, module, child in _input_sites(layer):
        def hook(_module, args, kwargs, site=site, module=module):
            record(site, module, _input_tensor(args, kwargs))

        # Observe the input before descriptor-based activation QDQ.
        stack.callback(child.register_forward_pre_hook(hook, prepend=True, with_kwargs=True).remove)

    def output_hook(_module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        record("block_output", "block_output", hidden)

    stack.callback(layer.register_forward_hook(output_hook).remove)


@contextmanager
def capture_layer_activations(ref_layer, quant_layer, rotated=False):
    """Install temporary hooks for one dual forward, including worker threads."""
    profile = {}
    with ExitStack() as stack:
        _install_probes(stack, profile, ref_layer, "ref", "ref_native")
        _install_probes(stack, profile, quant_layer, "quant",
                        "quant_rotated" if rotated else "quant_native")
        yield profile
