"""Read bounded, text-free evidence from a single accuracy_bench report.

Only generated diagnostic text and selected scalar fields cross the API.
In particular, never forward arbitrary report strings (including exceptions),
token IDs, per-position tables, saved tensors or raw model outputs.
"""
import json
import math
import os
from pathlib import Path
import re
import stat

from .diagnostic_insights import build_diagnostic_insights


_REPORT_LIMIT = 32 * 1024**2
_ARCHIVE_LIMIT = 4 * 1024**2
_VERDICTS = (
    "INFERENCE_FRAMEWORK", "WEIGHT_OR_QUANTIZATION", "BOTH", "INVALID_RUN",
    "INCONCLUSIVE", "GARBLED", "CLEAN", "TRUNCATED", "INTERMITTENT_LOGITS_ALIGNED",
    "INTERMITTENT_LOGITS_MISMATCH", "INTERMITTENT_RANKING_SENSITIVE",
)


def _read(directory, name, limit, limits):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except FileNotFoundError:
        return {}
    except OSError:
        raise ValueError("无法安全打开报告文件") from None
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        os.close(fd)
        raise ValueError("报告必须是普通文件")
    with os.fdopen(fd, "rb") as f:
        data = f.read(info.st_size + 1) if info.st_size <= limit else None
    if data is None or len(data) > limit:
        limits.append(f"{name} 超过 {limit // 1024**2} MiB，已跳过，摘要可能不完整。")
        return {}
    try:
        obj = json.loads(data, parse_constant=lambda _: None)
        if isinstance(obj, dict):
            return obj
    except (ValueError, RecursionError):
        pass
    limits.append(f"{name} 格式无效或尚未写完。")
    return {}


def _numbers(row, keys):
    return {k: row[k] for k in keys.split()
            if type(row.get(k)) in (int, float, bool) and math.isfinite(row[k])}


def _identifier(s):
    return isinstance(s, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,95}", s)


def _l1(rows, overview, summary):
    by_layer = {r["layer_idx"]: r for r in rows}
    candidates = {}
    for idx, label in ((overview.get("first_divergence_layer"), "首个显著突降"),
                       (overview.get("first_threshold_crossing_layer"), "首次跨过阈值"),
                       (summary.get("drop_layer"), "相邻层余弦降幅最大"),
                       (summary.get("peak_layer"), "累计相对 L2 最高")):
        if idx in by_layer:
            row = _numbers(by_layer[idx], "layer_idx cos_sim rel_l2 snr delta_cos")
            candidates.setdefault(idx, {**row, "reasons": []})["reasons"].append(label)
    stats = _numbers(summary, "count valid pairs drop_layer delta_cos peak_layer peak_l2 last_layer last_l2")
    for name in ("first_divergence_layer", "first_threshold_crossing_layer"):
        idx = overview.get(name)
        if type(idx) is int and idx in by_layer:
            stats[name] = idx
    return {**stats, "candidates": list(candidates.values()),
            "scope": "候选来自 L1 累计误差。已缓存层以 cached_layers 为准，已执行替换以 L2 实测为准。"}


def _activations(rows):
    # Keep actual successful hook coverage, not just --activation_profile.
    groups = []
    for site in ("attention_input", "ffn_input", "block_output"):
        for side in ("ref", "quant"):
            measured = []
            for row in rows:
                profile = row.get("activation_profile") or {}
                s = (profile.get(site) or {}).get(side) or {}
                if not s.get("error") and "peak_abs" in _numbers(s, "peak_abs"):
                    measured.append((row["layer_idx"], s))
            if not measured:
                continue
            idx, peak = max(measured, key=lambda pair: pair[1]["peak_abs"])
            layers = [i for i, _ in measured]
            group = dict(site=site, side=side, measured_layers=len(layers),
                         first_layer=min(layers), last_layer=max(layers), peak_layer=idx)
            for key in ("space", "module"):
                if _identifier(peak.get(key)):
                    group[key] = peak[key]
            group.update(_numbers(peak, "tokens channels rms peak_abs peak_value peak_batch peak_token "
                                  "peak_channel peak_over_rms peak_channel_rate outlier_tokens threshold"))
            groups.append(group)
    return groups


def _l2(rows, focus):
    experiments = []
    for row in sorted(rows, key=lambda r: r["layer_idx"] != focus):
        metrics = _numbers(row, "layer_idx base_l2 input_recovery")
        if metrics.get("base_l2", 0) <= 0:
            continue
        graphs = []
        for s in row["subgraphs"]:
            numbers = _numbers(s, "patch_recovery self_rot_err rot_b_err flip_rate")
            if numbers:
                graphs.append({"name": s["name"], **numbers})
        graphs.sort(key=lambda g: g.get("patch_recovery", -math.inf), reverse=True)
        metrics["tested_patches"] = sum("patch_recovery" in g for g in graphs)
        metrics["subgraphs"] = graphs[:3]
        flips = _numbers(row.get("flip_rates") or {}, "experts indexer")
        if flips:
            metrics["flip_rates"] = flips
        for key in ("impact_boundary", "root_suspect"):
            if _identifier(row.get(key)):
                metrics[key] = row[key]
        experiments.append(metrics)
    return dict(reported_layers=len(rows), usable_baselines=len(experiments),
                experiments=experiments[:5])


def _lm_head(head):
    """Only measured scalars. Never forward checkpoint keys, skip reasons or logits."""
    if not isinstance(head, dict):
        return {}
    result = _numbers(head, "activation_applied calls")
    probe = head.get("probe")
    if isinstance(probe, dict):
        summary = _numbers(probe, "positions first_position last_position first_flip_position "
                                  "baseline_rel_l2 patch_rel_l2 patch_recovery")
        for name in ("weights", "activation", "combined"):
            block = probe.get(name)
            if isinstance(block, dict):
                stats = _numbers(block, "rel_l2 cosine top1_flips first_flip_position")
                if stats:
                    summary[name] = stats
        if summary:
            result["probe"] = summary
    return result


def _boundary(overview, execution, archive):
    evidence = archive.get("evidence") or {}
    cap = overview.get("captured_replay") or evidence.get("captured_logits_replay") or {}
    verdict = overview.get("boundary_result") or archive.get("boundary_result") or cap.get("verdict")
    mode = overview.get("boundary_issue_mode") or execution.get("boundary_issue_mode")
    result = {"issue_mode": "intermittent" if cap or mode == "intermittent" else "reproducible"}
    if verdict in _VERDICTS:
        result["verdict"] = overview["boundary_result"] = verdict
    if cap:
        overview["captured_replay"] = cap
        result["replay"] = _numbers(
            cap, "input_token_count compared_position_count top_k has_full_logits top1_match_count "
            "top1_total top1_flip_count low_margin_flip_count first_mismatch_position "
            "first_top1_flip_position nonfinite_count min_topk_overlap margin_threshold")
        if cap.get("has_full_logits") is True:
            result["replay"].update(_numbers(cap, "mean_cosine max_kl max_abs_diff cos_threshold kl_threshold"))
    else:
        result.update(_numbers(archive, "framework_badcase_reproduced transformers_badcase_reproduced "
                               "ref_badcase_reproduced"))
        for side in ("quant", "ref"):
            runs = execution.get(side + "_runs") or (evidence.get("transformers_run") or {}).get(side)
            if runs:
                result[side + "_runs"] = _numbers(
                    runs, "completed_runs badcase_runs inconclusive_runs clean_runs badcase_rate "
                    "first_badcase_run stopped_early")
            if execution.get(side + "_first_batch"):
                result[side + "_first_batch"] = _numbers(
                    execution[side + "_first_batch"],
                    "prefill_tokens decode_steps cached_steps min_decode_tokens max_decode_tokens")
    return result


def _summarize(raw, archive, limits):
    ov = raw.get("overview") or {}
    ev = raw.get("model_evidence") or {}
    ex = ev.get("execution") or {}
    mode = raw.get("run_mode") or ex.get("mode") or ("boundary" if archive else None)
    status = raw.get("run_status")
    result = {"limitations": limits}
    if mode in ("l1", "l2", "boundary", "full"):
        result["run_mode"] = mode
    if status in ("PARTIAL", "SUCCESS", "FAILED", "INVALID_RUN", "INCONCLUSIVE"):
        result["run_status"] = status
    if mode == "boundary" or ov.get("boundary_result") or ov.get("captured_replay") or archive:
        result["boundary"] = _boundary(ov, ex, archive)
    if archive and not raw.get("sampling_traces"):
        runs = (archive.get("evidence") or {}).get("transformers_run") or {}
        raw["sampling_traces"] = [{"trace": r["sampling_trace"]} for side in ("quant", "ref")
                                  for r in (runs.get(side) or {}).get("runs") or []
                                  if r.get("sampling_trace")]
    # The HTML helper may reuse a stored aggregate on downsampled reports.
    # Never interpolate arbitrary saved strings into generated advice.
    saved = (ov.get("captured_replay") or {}).get("logits_insights")
    if saved:
        for key in saved:
            if key == "kl_direction" and saved[key] in ("vLLM ‖ Replay", "Ref ‖ Quant"):
                continue
            if type(saved[key]) not in (float, int, bool) or not math.isfinite(saved[key]):
                saved[key] = None
    ev["disagreements"] = [s for s in ev.get("disagreements") or [] if _identifier(s)]
    l1 = [r for r in raw.get("l1_layers") or [] if r.get("layer_idx", -1) >= 0]
    l2 = [r for r in raw.get("l2_results") or [] if r.get("layer_idx", -1) >= 0]
    for row in l2:
        row["subgraphs"] = [s for s in row.get("subgraphs") or [] if _identifier(s.get("name"))]
    insight = build_diagnostic_insights({**raw, "run_mode": mode, "overview": ov, "model_evidence": ev})
    limits.extend(insight["limits"])
    result.update(headline=insight["headline"], summary=insight["summary"],
                  next_steps=insight["actions"])
    verdict = ov.get("boundary_result")
    if insight["tone"] == "invalid":
        result["valid"] = False
        if not result["next_steps"]:
            result["next_steps"] = [{"detail": "检查本次运行的错误日志、输入一致性和首个非有限值，修正后复测。"}]
        return result
    result["valid"] = None
    if status != "INCONCLUSIVE" and verdict != "INCONCLUSIVE" and (
            insight["layers"] or insight["patch"] or insight["logits"] or verdict in _VERDICTS):
        result["valid"] = True
    result.update(_numbers(ev.get("input") or {}, "token_count"))
    result.update(_numbers(ex, "kv_cache_quant_verified l2_tokens_verified"))
    head = _lm_head(ex.get("lm_head")) or _lm_head((archive.get("evidence") or {}).get("lm_head"))
    if head:
        result["lm_head"] = head
    if ov.get("comparison_scope") in ("weight_only", "weight_plus_activation_qdq"):
        result["comparison_scope"] = ov["comparison_scope"]
    if l1:
        result["l1"] = _l1(l1, ov, insight["layers"])
        profiles = _activations(l1)
        if profiles:
            result["activations"] = profiles
            limits.append("激活按实际测点统计，首末层之间可能缺测。峰值为各测点跨层绝对最大值。")
        elif ex.get("activation_profile_requested"):
            limits.append("已请求激活采集，但报告中没有可用测点。")
    if l2:
        result["l2"] = _l2(l2, insight["patch"].get("layer"))
        if ex.get("l2_tokens_verified") is False:
            limits.append("L2 缓存的 token 一致性未经核实。")
        if ex.get("l2_activation_replay") == "mixed":
            limits.append("各层激活量化回放设置不一致，请统一后复测。")
        limits.append("仅展示最多 5 层，每层最多 3 个子图。缺失的替换恢复率不能当作零。")
    if insight["logits"]:
        log = insight["logits"]
        result["logits"] = _numbers(log, "count compared flips first_flip focus_position focus_match "
                                    "focus_overlap last_position last_match low_margin_flips")
        if (ov.get("captured_replay") or {}).get("has_full_logits") is not False:
            result["logits"].update(_numbers(log, "kl_count mean_kl max_kl max_kl_position "
                                             "focus_kl focus_margin focus_other_margin"))
            if log.get("kl_direction") in ("vLLM ‖ Replay", "Ref ‖ Quant"):
                result["logits"]["kl_direction"] = log["kl_direction"]
    if insight["trace"]:
        result["sampling"] = {**insight["trace"], **_numbers(raw, "sampling_trace_count")}
        if raw.get("sampling_trace_count", 0) > insight["trace"]["runs"]:
            limits.append("采样统计只覆盖报告内嵌的运行。")
    return result


def read_result(run_dir: Path) -> dict:
    """Summarize one run. valid=None means unavailable or inconclusive."""
    limits = []
    try:
        directory = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise ValueError("请指定实际报告目录，不能使用符号链接") from None
    try:
        raw = _read(directory, "report_data.json", _REPORT_LIMIT, limits)
        # Long intermittent archives duplicate the report's compact aggregates.
        archive = {}
        ov = raw.get("overview") or {}
        if not isinstance(ov, dict):
            raise ValueError("报告概览结构无效")
        if not raw or (raw.get("run_mode") == "boundary" and not ov.get("captured_replay")):
            archive = _read(directory, "boundary_result.json", _ARCHIVE_LIMIT, limits)
    finally:
        os.close(directory)
    if not raw and not archive:
        return dict(valid=None, headline="暂无可用摘要", limitations=limits or ["未找到已完成的报告。"],
                    next_steps=[{"detail": "确认任务已完成，并查看本次运行的 HTML 报告。"}])
    try:
        return _summarize(raw, archive, limits)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError):
        raise ValueError("报告结构无效，无法安全生成摘要") from None
