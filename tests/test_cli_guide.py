"""Standard-library checks that keep the interactive CLI guide in sync."""

import ast
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RUN_SCRIPT = ROOT / "run_accuracy_check.py"
GUIDE = ROOT / "cli_params_guide.html"
HTML_REPORT = ROOT / "accuracy_checker" / "html_report.py"


class _GuideParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        del tag
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])


def _cli_flags():
    tree = ast.parse(RUN_SCRIPT.read_text(encoding="utf-8"))
    flags = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


class TestCliGuide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = GUIDE.read_text(encoding="utf-8")
        cls.parser = _GuideParser()
        cls.parser.feed(cls.html)

    def test_guide_exists_and_has_command_builder_controls(self):
        required = {
            "refModel", "quantModel", "modelType", "visibleDevices",
            "refDevices", "quantDevices", "commandOutput", "copyCommand",
            "modelSizeB", "perDeviceMemory", "rotationMatrix",
            "preflightSummary", "applyRecommendation",
            "dsparkSample", "kimiKdaField", "activationQuantType",
            "targetLayersField", "cacheDir", "mlaFine", "l2WorkflowNote",
            "paramSearch", "paramRows",
            "boundaryFields", "promptFile", "requestJson", "numRuns", "concurrency",
            "maxNewTokens", "noRef", "frameworkReproduced",
            "stopOnFirstBadcase", "repeat4gramMax", "nonprintableMax",
            "chatTemplateMode", "deepseekV4QueryBlock", "deepseekV4KeyBlock",
            "boundaryIssueMode", "capturedLogitsJson", "capturedLogitsField",
            "capturedRequestJson", "capturedRequestField",
        }
        self.assertTrue(required.issubset(self.parser.ids))

    def test_every_cli_flag_is_documented(self):
        missing = sorted(flag for flag in _cli_flags() if flag not in self.html)
        self.assertEqual(missing, [], f"CLI guide missing flags: {missing}")

    def test_special_model_recommendations_are_present(self):
        for marker in ("qwen3_6_moe", "kimi_k3", "dspark", "grouped_dual"):
            self.assertIn(marker, self.html)
        self.assertIn('setFieldVisibility("kimiKdaField", kimiL1)', self.html)
        self.assertIn("模型目录通常不自带", self.html)

    def test_text_adapters_and_capacity_hints(self):
        self.assertIn("modelCapabilities", self.parser.ids)
        for family in ("deepseek_v41", "kimi_k31"):
            self.assertIn(f'data-preset="{family}"', self.html)
            self.assertIn(f'<option value="{family}">', self.html)
        self.assertIn('mode === "boundary" && nativeTextModel(type)', self.html)
        self.assertEqual(self.html.count('if (supportsTP(type) && el.prefillParallel.value === "tp")'), 2)
        self.assertIn('setFieldVisibility("activationProfileField", l1Flow && !dspark)', self.html)
        self.assertIn('setFieldVisibility("samplingTraceField", boundary && !replay)', self.html)

    @unittest.skipUnless(shutil.which("node"), "Node.js not installed")
    def test_inferred_versions_and_supported_modes(self):
        helpers = self.html[self.html.index("function inferFromPath("):
                            self.html.index("function inferredModelSizeB(")]
        checks = """
            const assert = require("assert").strict;
            for (const [path, type] of [
                ["/models/DeepSeek-V4.1-Flash-W8A8", "deepseek_v41"],
                ["/models/DeepSeek-V4.1-1214", "deepseek_v41"],
                ["/mnt/dsv4.1", "deepseek_v41"],
                ["/models/deepseek_v41", "deepseek_v41"],
                ["/mnt/Kimi-K3.1-Pro", "kimi_k31"],
                ["/mnt/kimi_k31-W4A8", "kimi_k31"],
                ["/mnt/K3.1", "kimi_k31"],
                ["/mnt/Kimi-K3-128K", "kimi_k3"],
                ["/mnt/DeepSeek-V4-Flash-0731", "deepseek_v4"],
                ["/mnt/DeepSeek-V4.1-Flash/dspark", "dspark"]
            ]) assert.equal(inferFromPath(path.toLowerCase()), type, path);
            for (const family of ["deepseek_v41", "kimi_k31"]) {
                assert(isMoe(family));
                assert(!supportsTP(family));
                assert(modelCapabilities(family, "boundary", false).includes("默认启用增量缓存"));
                assert(modelCapabilities(family, "boundary", true).includes("不执行采样"));
            }
            assert(supportsTP("deepseek_v4") && supportsTP("glm_moe_dsa"));
            assert(modelCapabilities("qwen4_exp", "l1", false).includes("INT8_SYM"));
            assert(modelCapabilities("qwen4_exp", "l2", false).includes("PLE 查表"));
            assert(modelCapabilities("qwen4_exp", "boundary", true).includes("MXFP8"));
            assert(modelCapabilities("dspark", "l1", false).includes("不支持逐层激活诊断"));
        """
        subprocess.run(["node", "-e", helpers + checks], check=True)

    def test_preflight_blocks_invalid_commands_and_recommends_cards(self):
        for marker in (
            "validateParameters", "copyCommand.disabled",
            "recommendedConfig", "应用推荐", "isAbsoluteLinuxPath",
        ):
            self.assertIn(marker, self.html)

    def test_activation_quant_type_is_selectable_and_generates_both_flags(self):
        for quant_type in (
            "AUTO", "W8A8_MXFP8", "W4A8_MXFP", "W4A4_MXFP4",
            "W4A4_DYNAMIC", "W4A4_INT4_PER_GROUP",
        ):
            self.assertIn(f'value="{quant_type}"', self.html)
        self.assertNotIn('value="W4A4_LAOS"', self.html)
        self.assertIn('args.push(line("--activation_quant"))', self.html)
        self.assertIn(
            'args.push(line("--activation_quant_type", el.activationQuantType.value))',
            self.html,
        )
        self.assertIn('id="activationQuantBackend"', self.html)
        self.assertIn(
            'args.push(line("--activation_quant_backend", el.activationQuantBackend.value))',
            self.html,
        )
        self.assertIn('id="activationQuantGroupSize"', self.html)
        self.assertIn(
            'args.push(line("--activation_quant_group_size", el.activationQuantGroupSize.value || "128"))',
            self.html,
        )
        self.assertIn(
            'setFieldVisibility(\n          "activationQuantGroupSizeField"',
            self.html,
        )
        self.assertIn("按 checkpoint descriptor 逐算子选择", self.html)
        self.assertIn("ref 始终保持原始精度", self.html)

    def test_l2_form_uses_cache_and_single_device_contract(self):
        l2_block = self.html.split('} else if (mode === "l2") {', 1)[1]
        l2_block = l2_block.split('} else if (mode === "boundary") {', 1)[0]
        self.assertIn('line("--ref_device"', l2_block)
        self.assertIn('line("--quant_device"', l2_block)
        self.assertIn('line("--target_layers"', l2_block)
        self.assertIn('line("--no_mla_fine"', l2_block)
        for l1_only_flag in (
            "--compare_mode", "--ref_devices", "--quant_devices",
            "--layers_per_shard", "--cache_top_k", 'line("--activation_quant")',
        ):
            self.assertNotIn(l1_only_flag, l2_block)
        self.assertIn('line("--l2_activation_quant"', l2_block)
        self.assertIn('line("--activation_quant_type"', l2_block)
        self.assertIn('line("--cache_dir"', self.html)
        self.assertIn('setFieldVisibility("l2WorkflowNote", l2Flow)', self.html)
        self.assertIn('data-preset="l2"', self.html)
        self.assertIn("留空时自动发现当前模型与 Prompt 可用的缓存层", self.html)

    def test_l1_standalone_run_writes_product_report(self):
        source = RUN_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("_write_stage_report_artifacts(args, report, mode)", source)
        self.assertIn('"product_report.html"', source)
        self.assertIn('"report_data.json"', source)

    def test_boundary_builder_supports_quant_only_batched_runs(self):
        for marker in (
            'line("--prompt_file"', 'line("--request_json_stdin"', 'line("--prompt_stdin"', 'line("--num_runs"',
            'line("--concurrency"', 'line("--no_ref")',
            'line("--expert_chunk_size"',
            'line("--framework_bad_reproduced"',
            'line("--stop_on_first_badcase")',
            '"boundary_runs.jsonl"',
        ):
            self.assertIn(marker, self.html if "boundary_runs" not in marker else RUN_SCRIPT.read_text(encoding="utf-8"))
        self.assertIn("npu:\" + logicalIds.join", self.html)
        self.assertIn("总结果仍为运行次数", self.html)
        self.assertIn(
            'setFieldVisibility("prefillParallelField", longPrefillFlow',
            self.html,
        )
        boundary_build = self.html.split('} else if (mode === "boundary") {', 2)[2]
        self.assertIn('line("--prefill_parallel", "tp")', boundary_build)
        self.assertIn('line("--deepseek_v4_query_block"', boundary_build)
        self.assertIn('line("--deepseek_v4_key_block"', boundary_build)
        self.assertIn('id="numRuns" type="number" min="1" value="1"', self.html)
        self.assertIn('id="concurrency" type="number" min="1" value="1"', self.html)
        self.assertIn('line("--captured_request_json"', self.html)
        self.assertIn(
            'var boundaryPromptStdin = mode === "boundary"\n'
            '          && el.boundaryIssueMode.value !== "intermittent"',
            self.html,
        )

    def test_report_runs_are_archived_and_latest_opens_history(self):
        run_source = RUN_SCRIPT.read_text(encoding="utf-8")
        html_source = HTML_REPORT.read_text(encoding="utf-8")
        self.assertIn("def _resolve_report_run_dir(args, mode):", run_source)
        self.assertIn('_resolve_report_run_dir(args, "full")', run_source)
        self.assertIn("def _update_latest_report_link(target_path: str)", html_source)
        self.assertGreaterEqual(
            html_source.count("_update_latest_report_link(output_path)"), 3
        )
        self.assertIn("latest.html 左侧可切换当前与历史报告", self.html)

    def test_report_visual_style_matches_cli_guide(self):
        assets = HTML_REPORT.parent / "web"
        css = (assets / "workspace.css").read_text(encoding="utf-8")
        for marker in ("--paper:#f3f6fa", "--navy:#101c30", "--teal:#087e70"):
            self.assertIn(marker, css)
            self.assertIn(marker, self.html)
        layout = (assets / "report.html").read_text(encoding="utf-8")
        for marker in ("sidebar-brand", "Accuracy Bench", "architecture-section"):
            self.assertIn(marker, layout)

if __name__ == "__main__":
    unittest.main()
