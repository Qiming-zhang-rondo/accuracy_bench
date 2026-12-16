"""Evidence for the report overview. No forward pass or new verdict rules.

Input is the JSON-ready ReportData. Run before downsampling: positions are
absolute model positions, never offsets into a compact table. A pre-compacted
Boundary report may carry the full run's small aggregate in captured_replay.
"""
import math


def _num(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def _idx(value):
    return value if type(value) is int and value >= 0 else None


def _rows(values):
    return [row for row in values or [] if isinstance(row, dict)
            and _idx(row.get("layer_idx")) is not None]


def _layers(rows):
    if not rows:
        return {}
    rows.sort(key=lambda r: r["layer_idx"])
    valid = pairs = 0
    previous = delta = drop = peak = peak_l2 = None
    for row in rows:
        layer = row["layer_idx"]
        cos = _num(row.get("cos_sim"))
        l2 = _num(row.get("rel_l2"))
        if l2 is not None and (peak_l2 is None or l2 > peak_l2):
            peak, peak_l2 = layer, l2
        if cos is None:
            previous = None
            continue
        valid += 1
        # Do not treat a gap, embedding, or missing value as an adjacent block.
        if previous and previous[0] == layer - 1:
            pairs += 1
            change = cos - previous[1]
            if change < (delta or 0):
                drop, delta = layer, change
        previous = layer, cos
    return dict(count=len(rows), valid=valid, pairs=pairs, drop_layer=drop, delta_cos=delta,
                peak_layer=peak, peak_l2=peak_l2, last_layer=rows[-1]["layer_idx"],
                last_l2=_num(rows[-1].get("rel_l2")))


def _patch(rows, preferred):
    # Recoveries are relative to each block's own baseline. Avoid ranking
    # patches across layers, and never treat an unavailable patch as 0%.
    usable = [r for r in rows if (_num(r.get("base_l2")) or 0) > 0]
    if not usable:
        return {}
    row = next((r for r in usable if r["layer_idx"] == preferred), None)
    if row is None:
        row = max(usable, key=lambda r: r["base_l2"])
    patches = [s for s in row.get("subgraphs") or [] if s.get("name")
               and _num(s.get("patch_recovery")) is not None]
    best = max(patches, key=lambda s: s["patch_recovery"], default={})
    return dict(layer=row["layer_idx"], base_l2=row["base_l2"],
                input_recovery=_num(row.get("input_recovery")),
                name=best.get("name"), recovery=best.get("patch_recovery"),
                experts_flip=_num((row.get("flip_rates") or {}).get("experts")))


def _logits(data, captured):
    if not data:
        return {}
    positions = data.get("token_positions") or []
    matches = data.get("token_wise_top1_match") or []
    total = (_idx(data.get("total_positions")) or _idx(captured.get("compared_position_count"))
             or len(positions))
    sampled = total > len(positions) or data.get("display_sampled")
    saved = captured.get("logits_insights")
    if (sampled and isinstance(saved, dict) and saved.get("count") == total
            and {"kl_count", "focus_position", "focus_kl", "focus_overlap", "last_match"} <= saved.keys()):
        return saved
    if not total:
        return {}
    kl = data.get("token_wise_kl") or []
    overlaps = data.get("token_wise_topk_overlap") or []
    topk_only = captured.get("has_full_logits") is False
    replay = data.get("position_mode") == "captured_replay" or bool(captured)

    def at(values, i):
        return _num(values[i]) if i is not None and values and i < len(values) else None

    # Single pass and O(1) scratch, even for a long captured prefix.
    compared = flips = kl_count = 0
    kl_sum = 0.0
    max_kl = min_overlap = first_flip = first_position = last_position = last_match = None
    i_kl = i_min = i_flip = None
    for i, p in enumerate(positions):
        if _idx(p) is None:
            continue
        if first_position is None or p < first_position:
            first_position = p
        match = matches[i] if i < len(matches) and type(matches[i]) is bool else None
        if last_position is None or p > last_position:
            last_position, last_match = p, match
        if match is not None:
            compared += 1
            if not match:
                flips += 1
                if first_flip is None or p < first_flip:
                    first_flip, i_flip = p, i
        # A diagnostic sample deliberately over-represents mismatches. Never
        # estimate the population mean or extremum from that sample.
        if sampled:
            continue
        value = None if topk_only else at(kl, i)
        if value is not None:
            kl_sum += value
            kl_count += 1
            if max_kl is None or value > max_kl:
                max_kl, i_kl = value, i
        overlap = at(overlaps, i)
        if overlap is not None and (min_overlap is None or overlap < min_overlap):
            min_overlap, i_min = overlap, i

    if sampled:
        n = _idx(data.get("full_top1_total")) or _idx(captured.get("top1_total"))
        ok = _idx(data.get("full_top1_match_count") if data.get("full_top1_total")
                  else captured.get("top1_match_count"))
        compared, flips = (n, n - ok) if n and ok is not None and ok <= n else (0, None)
        first_flip = _idx(captured.get("first_top1_flip_position"))
        catalog = (data.get("topn_mismatch_positions") or {}).get("1")
        if first_flip is None and catalog:
            first_flip = min(catalog)
        i_flip = positions.index(first_flip) if first_flip in positions else None
        first_position = last_position = last_match = None

    # Even unchanged Top-1 can hide a major distribution shift. For Top-K
    # captures only, use the lowest overlap and don't mix logit/probability gaps.
    focus = i_flip
    if min_overlap is not None and min_overlap < 1:
        focus = i_min
    if i_kl is not None and max_kl > 0:
        focus = i_kl
    # collect_logits greedily extends each model's own prefix. Scores after
    # the first flip may compare different contexts and KV cache contents.
    if data.get("position_mode") == "generation" and i_flip is not None:
        focus = i_flip
    return dict(count=total, compared=compared, flips=flips if compared else None,
                first_flip=first_flip, kl_count=kl_count,
                mean_kl=kl_sum / kl_count if kl_count else None, max_kl=max_kl,
                kl_direction="vLLM ‖ Replay" if replay else "Ref ‖ Quant",
                max_kl_position=positions[i_kl] if i_kl is not None else None,
                focus_position=positions[focus] if focus is not None else None,
                focus_kl=None if topk_only or sampled else at(kl, focus),
                focus_match=(matches[focus] if focus is not None and focus < len(matches)
                             and type(matches[focus]) is bool else None),
                focus_overlap=at(overlaps, focus),
                focus_margin=None if topk_only else at(data.get("ref_top1_margin"), focus),
                focus_other_margin=None if topk_only else at(data.get("quant_top1_margin"), focus),
                first_position=first_position, last_position=last_position, last_match=last_match,
                low_margin_flips=_idx(captured.get("low_margin_flip_count")))


def _window_coverage(evidence, data, token_count):
    """Split absolute, teacher-forced rows at the first full-window eviction.

    Window length is a model setting, not evidence of runtime cache arithmetic.
    Rows P=0..W-1 can attend to the entire available causal prefix. P=W is
    the first prediction whose W-token window can exclude position zero.
    """
    arch = evidence.get("quant") or {}
    window = _idx(arch.get("sliding_window"))
    if not window or "sliding_attention" not in (arch.get("attention") or []):
        return {}
    result = {"window": window, "input_tokens": token_count}
    positions = data.get("token_positions") or []
    if (data.get("position_mode") not in ("prompt_prefill", "captured_replay")
            or data.get("display_sampled") or (data.get("total_positions") or 0) > len(positions)):
        return result
    matches, kls = data.get("token_wise_top1_match") or [], data.get("token_wise_kl") or []
    for side in ("before", "after"):
        result[side] = dict(count=0, compared=0, flips=0, kl_count=0, mean_kl=None)
    for i, pos in enumerate(positions):
        if _idx(pos) is None or token_count is not None and pos >= token_count:
            continue
        row = result["before" if pos < window else "after"]
        row["count"] += 1
        if i < len(matches) and type(matches[i]) is bool:
            row["compared"] += 1
            row["flips"] += not matches[i]
        if i < len(kls) and _num(kls[i]) is not None:
            row["kl_count"] += 1
            mean = row["mean_kl"] or 0
            row["mean_kl"] = mean + (kls[i] - mean) / row["kl_count"]
    return result


def _trace(runs):
    if not runs:
        return {}
    compared = changed = model_changes = processor_changes = cap_flags = 0
    for run in runs:
        for step in (run.get("trace") or {}).get("steps") or []:
            equal = (step.get("lm_head_vs_pre_temperature") or {}).get("equal")
            if type(equal) is bool:
                compared += 1
                changed += not equal
            model_changes += (step.get("lm_head_vs_model_logits") or {}).get("equal") is False
            processor_changes += (step.get("model_logits_vs_pre_temperature") or {}).get("equal") is False
            cap_flags += (step.get("softcap") or {}).get("status") in ("unchanged", "mismatch")
    return dict(runs=len(runs), compared=compared, changed=changed,
                model_changes=model_changes, processor_changes=processor_changes, cap_flags=cap_flags)


def _patch_action(patch):
    layer = patch["layer"]
    inp, name, rec = patch["input_recovery"], patch["name"], patch["recovery"]
    if inp is not None and inp > 0 and (rec is None or inp > rec):
        title = f"L{layer} · 追查上游输入"
        detail = f"替换整层输入后，本层误差下降 {inp:.1%}。固定该输入回放本层，再向前检查误差开始放大的位置。"
    elif rec is not None and rec > 0:
        title = f"L{layer} · 复核 {name}"
        detail = f"替换该输出后本层误差下降 {rec:.1%}。"
        if "shared" in name.lower():
            detail += "固定共享分支的输入，对照投影输出，再核查与路由专家的加和。"
        elif any(k in name.lower() for k in ("expert", "moe", "router")) or patch["experts_flip"] is not None:
            detail += "先以相同 MoE 输入比较路由，再固定专家 ID 与权重对比加权输出。"
        else:
            detail += "固定该模块的输入对比输出，分离上游传播与模块自身误差。"
    else:
        title = f"L{layer} · 核对回放条件"
        detail = ("已测子图替换均未降低本层误差。" if rec is not None else "缺少可用的子图替换结果。")
        detail += "核对缓存输入、旋转坐标和已执行的替换点，再复测。"
    return dict(label=title, detail=detail, target="l2", layer=layer)


def _position_action(metric, replay, mode, count):
    p = metric["focus_position"]
    if p is None:
        return None
    if mode == "generation" and p == metric["first_flip"]:
        return dict(label=f"复核首次翻转 · 生成位置 {p}", target="logits", position=p,
                    detail="两侧各自贪心续写。首次翻转后前缀可能不同，先固定相同前缀，复测该步分布。")
    if metric["focus_kl"] is not None and metric["focus_kl"] > 0:
        reason = f"该位置 KL 最高，为 {metric['focus_kl']:.4g}。"
    elif metric["focus_overlap"] is not None and metric["focus_overlap"] < 1:
        reason = f"该位置 Top-K 重合率为 {metric['focus_overlap']:.1%}。"
    else:
        reason = "该位置首先出现 Top-1 翻转。"
    if replay:
        detail = f"用前 {p + 1} 个输入 ID 重放下一步，在相同前缀下核查部署端采样前分数。"
    elif (metric.get("focus_match") is False and metric.get("focus_margin") is not None
          and metric.get("focus_other_margin") is not None):
        detail = (f"Top-1 翻转，两侧前两名分差为 {metric['focus_margin']:.3g} 和 "
                  f"{metric['focus_other_margin']:.3g}。固定前缀和权重，只开关激活伪量化复测。")
    elif metric.get("focus_match"):
        detail = "Top-1 一致，仍需核对其余候选的概率变化，尤其在启用随机采样时。"
    else:
        detail = "对照两侧前两名分差与候选概率，检查翻转是否集中在接近并列的候选间。"
    if mode == "prompt_prefill" and (p + 1 < count if count else p != metric.get("last_position")):
        reason = "这是提示词内预测。" + reason
    return dict(label=f"核对位置 {p} 的分布", detail=reason + detail, target="logits", position=p)


def _generation(verdict, trace):
    labels = {
        "INFERENCE_FRAMEWORK": "优先核对部署执行路径",
        "WEIGHT_OR_QUANTIZATION": "量化模型回放也出现异常",
        "BOTH": "参考模型也出现异常",
        "GARBLED": "生成检测命中异常",
        "TRUNCATED": "生成过程截断",
        "CLEAN": "本次生成检测未命中异常",
    }
    title = labels.get(verdict, "生成证据尚不足以归因")
    if trace.get("compared"):
        summary = (f"已展示的 {trace['runs']} 次运行中，{trace['compared']} 个可比步骤有 "
                   f"{trace['changed']} 步从 LM Head 到温度缩放前的分数发生变化。")
        if trace["model_changes"]:
            detail = "先检查 LM Head 到模型返回值之间的变换，核对两端是否应用相同的 logit soft cap。"
        elif trace["processor_changes"]:
            detail = "核对模型返回值之后的重复惩罚、屏蔽规则与处理顺序。预期的分数变化也会被记录。"
        else:
            detail = "固定前缀，逐步比对部署端的温度缩放、Top-K / Top-P 筛选及实际采样。"
        return title, summary, dict(label="逐步核对采样链路", detail=detail, target="logits")
    return title, "本次没有可核对的 LM Head 与温度缩放前分数对。", dict(
        label="补齐同前缀证据", target="badcase",
        detail="先核对两端输入 ID 与生成设置。在首个分歧位置固定前缀，再对比采样前 logits。")


def build_diagnostic_insights(raw: dict) -> dict:
    """Summarize observed measurements, without modifying the report or its verdict."""
    ov = raw.get("overview") or {}
    cap = ov.get("captured_replay") or {}
    evidence = raw.get("model_evidence") or {}
    inputs = evidence.get("input") or {}
    count = _idx(inputs.get("token_count"))
    execution = evidence.get("execution") or {}
    differences = evidence.get("disagreements") or []
    verdict = ov.get("boundary_result") or cap.get("verdict")
    mode = (raw.get("logits") or {}).get("position_mode")
    replay = bool(cap) or ov.get("boundary_issue_mode") == "intermittent" or mode == "captured_replay"
    layers = _layers(_rows(raw.get("l1_layers")))
    l2 = _rows(raw.get("l2_results"))
    first = _idx(ov.get("first_divergence_layer"))
    drop = layers.get("drop_layer")
    focus = first if first is not None else drop
    patch = _patch(l2, focus)
    logits = _logits(raw.get("logits"), cap)
    trace = _trace(raw.get("sampling_traces"))
    coverage = _window_coverage(evidence, raw.get("logits") or {}, count)
    saved_window = cap.get("window_coverage") or {}
    if (coverage and "before" not in coverage and saved_window.get("window") == coverage["window"]
            and saved_window.get("input_tokens") == count):
        coverage = saved_window
    actions, limits = [], []
    result = dict(tone="info", headline="待补充诊断数据", summary="", actions=actions, limits=limits,
                  layers=layers, logits=logits, patch=patch, trace=trace, coverage=coverage)
    if inputs.get("mismatch") or execution.get("l0_status") == "INVALID_RUN":
        summary = ("检测到不同的 token 序列。先核对模板、分词与回放缓存，再用相同输入复测。"
                   if inputs.get("mismatch") else "L0 完整性检查未通过。请先处理失败项。")
        result.update(tone="invalid", headline="先校正对照条件", summary=summary)
        actions.append(dict(label="核对运行证据", detail="检查本次回放的输入与模型配置记录。", target="evidence"))
        return result
    if (raw.get("run_status") in ("INVALID_RUN", "FAILED") or verdict == "INVALID_RUN"
            or cap.get("nonfinite_count") or layers and not layers["valid"]
            or (raw.get("inference_compare") or {}).get("logits_nan_inf")):
        result.update(tone="invalid", headline="本次数据无法可靠定界",
                      summary="运行失败或数值无效。请先检查前向日志与首个非有限值，再分析量化误差。")
        return result
    if differences:
        fields = "、".join(differences[:3])
        actions.append(dict(label="复核模型配置", target="evidence",
                            detail=f"两侧声明不一致的字段包括 {fields}。先核实实际前向是否一致，再做量化归因。"))
    summary = []
    if replay:
        result["headline"] = {
            "INTERMITTENT_LOGITS_ALIGNED": "已比较位置未见明显跨框架偏差",
            "INTERMITTENT_LOGITS_MISMATCH": "现场与回放的分布存在差异",
            "INTERMITTENT_RANKING_SENSITIVE": "低分差位置出现排名翻转",
        }.get(verdict, "核对现场与回放的分数")
        if cap.get("has_full_logits") is False:
            limits.append("仅有候选列表。无法核验全词表 KL 或余弦，候选分差也可能采用不同单位。")
        if logits.get("low_margin_flips"):
            summary.append(f"按现场报告的分差阈值，有 {logits['low_margin_flips']} 处低分差翻转。")
    elif layers:
        if drop is not None:
            result["headline"] = f"L{drop} 的相邻层余弦降幅最大"
        else:
            result["headline"] = "已对比相邻层未见余弦下降" if layers["pairs"] else "逐层对照数据有限"
        peak, end = layers["peak_l2"], layers["last_l2"]
        if peak is not None:
            line = f"累计相对 L2 在 L{layers['peak_layer']} 达到峰值 {peak:.2%}"
            if end is not None and end < peak:
                line += f"，到 L{layers['last_layer']} 回落至 {end:.2%}"
            summary.append(line + "。")
        if layers["valid"] < layers["count"]:
            limits.append("部分层缺少有效余弦值，未跨缺失层计算降幅。")
        if not logits:
            limits.append("缺少逐位置 logits，尚不能判断中间层误差对输出分布的影响。")
    elif patch:
        result["headline"] = f"L{patch['layer']} 的替换实验"
    elif raw.get("run_mode") == "boundary" or trace or verdict:
        result["headline"], line, action = _generation(verdict, trace)
        summary.append(line)
        actions.append(action)
        limits.append("本次诊断无法排除两端采样随机性、请求状态或部署侧 KV Cache 路径的影响。")
    elif logits:
        result["headline"] = "核对输出分布"
    if logits.get("compared"):
        line = f"{logits['compared']} 个可比位置有 {logits['flips']} 处 Top-1 翻转"
        if (mode == "prompt_prefill" and logits["last_match"] is not None
                and (not count or logits["last_position"] == count - 1)):
            line += "，末位 Top-1 " + ("一致" if logits["last_match"] else "不同")
        summary.append(line + "。")
    if logits:
        action = _position_action(logits, replay, mode, count)
        if action:
            actions.append(action)
        if mode == "prompt_prefill":
            if count and logits["count"] < count:
                limits.append(f"仅对比了输入中的 {logits['count']}/{count} 个位置，统计不涵盖其余位置。")
            elif logits.get("first_position"):
                limits.append(f"对比从位置 {logits['first_position']} 开始，未覆盖此前的前缀位置。")
        elif mode == "generation" and logits["first_flip"] is not None:
            limits.append("整体 KL 包含独立续写的步骤，首次翻转后的差异也可能来自不同的输入前缀。")
        if logits["kl_count"] < logits["count"] and cap.get("has_full_logits") is not False:
            limits.append(f"全词表 KL 有效读数为 {logits['kl_count']}/{logits['count']}，未用抽样明细推算全量均值。")
    if patch:
        actions.append(_patch_action(patch))
        if patch["input_recovery"] is not None:
            summary.append(f"L{patch['layer']} 输入恢复率为 {patch['input_recovery']:.1%}。")
        limits.append("输出替换会同时引入参考侧的上游信息，恢复率不能单独证明权重有误。")
    elif l2:
        limits.append("L2 缺少有效的正基线误差，无法比较恢复率。")
    elif layers and focus is not None:
        actions.append(dict(label=f"在 L{focus} 做输入替换", layer=focus, target="l1",
                            detail="保留相同 token 前缀，用 L2 分别替换整层输入和子图输出，比较本层误差的变化。"))
    if layers or l2:
        if l2 and not layers:
            limits.append("L2 沿用缓存输入。请对照 L1 的激活伪量化设置，单独复测部署侧 KV Cache。")
        elif ov.get("comparison_scope") == "weight_plus_activation_qdq":
            limits.append("已请求激活伪量化。实际覆盖取决于量化描述与执行分支，当前对照未单独隔离 C8。")
        elif ov.get("comparison_scope") == "weight_only":
            limits.append("本次仅对照权重。激活量化及 KV Cache 量化需另做对照。")
        else:
            limits.append("未记录完整量化路径，不能由模型名称推断激活或 KV Cache 的实际精度。")
    if replay and not actions:
        actions.append(dict(label="核对生成条件", target="logits",
                            detail="保留现场 input_ids，检查 logits 处理器、采样参数、请求状态与投机解码设置。"))
    if trace.get("cap_flags"):
        result["headline"] = "优先核对 LM Head 后的 soft cap"
        summary.insert(0, f"有 {trace['cap_flags']} 步模型返回分数与单独应用配置公式不符。")
        actions.insert(0, dict(label="固定分歧前缀检查模型输出", target="logits",
                               detail="核对两端 final_logit_softcapping 是否在模型返回前执行，同时检查其他输出缩放。"))
    if mode == "prompt_prefill" and any((evidence.get(k) or {}).get("final_logit_softcapping")
                                         for k in ("ref", "quant")):
        limits.append("L1 使用最终归一化后的词表投影。模型声明了 soft cap，需在 Boundary 开启采样追踪核对返回值。")
    if coverage and count is not None and count <= coverage["window"]:
        limits.append(f"本条输入未超过 {coverage['window']} token 滑窗，不能验证跨窗行为。")
    result["summary"] = "".join(summary)
    if (differences or trace.get("cap_flags") or raw.get("run_status") == "INCONCLUSIVE" or ov.get("logits_error")
            or verdict in ("INTERMITTENT_LOGITS_MISMATCH", "INCONCLUSIVE", "BOTH", "GARBLED", "TRUNCATED")
            or (layers and layers["valid"] != layers["count"])):
        result["tone"] = "warn"
    return result
