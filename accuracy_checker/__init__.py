"""
量化模型精度对齐工具

漏斗式诊断:
  L0:  模型完整性预检 (权重 key/scale/NaN/旋转矩阵) — 诊断前把关
  L0.5 Boundary: 定界 — 区分误差来自权重/量化 vs 推理框架
  L1:  逐 block 对比 — embedding, 每层 block output, final logits
  L2:  Sub-graph 反事实诊断 — 定位具体坏算子
  BadCase: 对照 ground truth 评估定位能力
  报告: 统一 ReportData → 自包含 HTML (v2)
"""

from importlib import import_module

# Keep the report viewer usable on hosts without PyTorch or Transformers.
# Import numerical code only when a caller requests one of its public names.
_EXPORTS = {
    "metrics": ("cos_sim", "compute_all_metrics"),
    "utils": (
        "to_cpu_fp32", "get_decoder_layers", "get_embed_module", "get_norm_module",
        "get_lm_head_module", "get_num_layers", "auto_device", "parse_dtype",
        "clear_device_cache",
    ),
    "model_structure": ("ModelComponents", "get_model_components", "get_text_config"),
    "dspark": (
        "DSparkContract", "DSparkSample", "DSparkComparator", "is_dspark_checkpoint",
        "load_dspark_contract", "validate_dspark_pair", "load_dspark_sample",
    ),
    "report_schema": (
        "ReportData", "OverviewData", "L1LayerData", "L2LayerData", "SubgraphData",
        "LogitsData", "TokenProb", "InferenceCompareData",
    ),
    "validity_checks": (
        "RunStatus", "CheckItem", "ValidityChecker", "CHECK_PASS", "CHECK_WARN", "CHECK_FAIL",
        "CHECK_SKIP", "worst_status", "aggregate_overall",
    ),
    "logits_compare": (
        "LogitsCollection", "LogitsComparison", "collect_logits", "collect_last_logits",
        "compare_logits", "compare_captured_topk",
    ),
    "captured_logits": ("CapturedToken", "CapturedLogits", "load_captured_logits"),
    "inference_compare": ("compare_inference", "detect_repeat", "detect_garbled"),
    "html_report": (
        "generate_html_report", "generate_product_html_report", "generate_index_html",
    ),
    "report_data": ("assemble_report",),
    "badcase_workflow": (
        "BadCaseManifest", "load_manifest", "save_manifest", "GroundTruthComparison",
        "compare_with_ground_truth", "normalize_module_name",
    ),
    "l0_sanity": ("run_l0_sanity", "L0SanityResult"),
    "layer1_block_compare": ("ShardedBlockComparator",),
    "report": ("AlignmentReport",),
    "model_loader": ("load_model_for_comparison",),
    "inference_check": (
        "hf_inference_check", "qwen35_inference_check", "distribute_model",
        "dequantize_model_on_devices", "parse_devices", "run_boundary", "classify_boundary",
        "BoundaryResult", "boundary_result_to_dict", "INTERMITTENT_LOGITS_ALIGNED",
        "INTERMITTENT_LOGITS_MISMATCH", "INTERMITTENT_RANKING_SENSITIVE",
    ),
}
_MODULE_BY_NAME = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = list(_MODULE_BY_NAME)


def __getattr__(name):
    module = _MODULE_BY_NAME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
