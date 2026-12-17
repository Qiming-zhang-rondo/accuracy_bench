"""Public task schema and the trusted registration file. No torch imports."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .model_evidence import describe_checkpoint
from .text_adapters import generation_uses_cache, text_adapter, validate_pair

Alias = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")]
JobId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Devices = Annotated[str, Field(pattern=r"^(cpu|(cuda|npu):[0-9]+(,[0-9]+)*)$")]
LMHeadMode = Annotated[Literal["auto", "on", "off"], Field(description=(
    "Quant LM Head input QDQ. auto follows decoder activation_quant for L1/full and "
    "is off in Boundary. on requires a compatible output-head descriptor."))]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Message(Strict):
    role: Literal["system", "user", "assistant"]
    content: str


class Text(Strict):
    model: Alias
    lm_head_activation_quant: LMHeadMode = "auto"
    prompt: str | None = Field(default=None, min_length=1)
    messages: list[Message] | None = Field(default=None, min_length=1, max_length=1024)
    chat_template_mode: Literal["auto", "always", "never"] = "auto"
    thinking: bool = True

    @model_validator(mode="after")
    def check_source(self):
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("prompt 和 messages 必须二选一")
        if self.messages and self.chat_template_mode == "never":
            raise ValueError("messages 不能使用 never，请改用已渲染的 prompt")
        return self


class Compare(Text):
    """Run L1, or L0/L1/L2 together. No deployment engine is started."""
    mode: Literal["l1", "full"]
    activation_profile: bool = True
    activation_quant: bool = False
    cache_top_k: int = Field(default=3, ge=1, le=16)
    logits_top_k: int | None = Field(default=None, ge=1, le=128)


class Replay(Strict):
    """Replay an earlier job's verified cache. Layer indices are zero-based."""
    mode: Literal["l2"]
    model: Alias
    parent_id: JobId
    target_layers: list[Annotated[int, Field(ge=0)]] = Field(min_length=1, max_length=16)


class Generate(Text):
    """Run independent Transformers generation. Omit framework evidence if unknown."""
    mode: Literal["boundary"]
    max_new_tokens: int = Field(default=64, ge=1, le=4096)
    sampling_trace_steps: int = Field(default=0, ge=0, le=256)
    num_runs: int = Field(default=1, ge=1, le=100)
    concurrency: int = Field(default=1, ge=1, le=16)
    run_ref: bool = False
    framework_bad_reproduced: bool | None = None
    temperature: float | None = Field(default=None, ge=0, le=10)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=-1, le=65536)
    seed: int | None = Field(default=None, ge=0, le=2**63-1)

    @model_validator(mode="after")
    def check_sampling(self):
        if self.concurrency > self.num_runs or self.max_new_tokens * self.num_runs > 65536:
            raise ValueError("并发不能超过总次数，总生成预算不能超过 65536 tokens")
        if self.seed is not None and self.concurrency != 1:
            raise ValueError("固定 seed 会逐次重置采样状态，请使用 concurrency=1")
        if self.temperature == 0 and ((self.top_k or 0) > 0 or self.top_p not in (None, 1)):
            raise ValueError("temperature=0 执行贪心生成，请移除采样过滤参数")
        if not self.messages and any(v is not None for v in (self.temperature, self.top_p, self.top_k, self.seed)):
            raise ValueError("自定义采样参数需使用 messages 请求")
        return self


class Captured(Strict):
    """Intermittent Boundary. Use recorded token IDs only, never retokenize."""
    mode: Literal["intermittent"]
    model: Alias
    capture: Alias
    lm_head_activation_quant: LMHeadMode = "auto"


Diagnosis = Annotated[Union[Compare, Replay, Generate, Captured], Field(discriminator="mode")]


class Capture(Strict):
    logits: str
    request: str | None = None


class Profile(Strict):
    """Operators, not callers, choose trusted local checkpoints and devices."""
    ref_model: str | None = None
    quant_model: str
    devices: Devices
    ref_devices: Devices | None = None
    quant_devices: Devices | None = None
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    layers_per_shard: int = Field(default=1, ge=1, le=32)
    rotation_matrix: str | None = None
    captures: dict[Alias, Capture] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_devices(self):
        if self.ref_model and not (self.ref_devices and self.quant_devices):
            raise ValueError("Ref/Quant 对照需明确指定 ref_devices 和 quant_devices")
        return self


class Registry(Strict):
    models: dict[Alias, Profile] = Field(min_length=1)


class Rejected(ValueError):
    """A safe, constant diagnostic for the caller. Never echo input or paths."""


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _config(path):
    root = Path(path)
    if not root.is_absolute() or not root.is_dir():
        raise Rejected("请管理员检查已注册的模型目录")
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Rejected("模型 config.json 不可读") from None
    if not isinstance(config, dict) or not (config.get("model_type") or config.get("architectures")):
        raise Rejected("缺少可识别的模型结构")
    if config.get("text_config") is not None and not isinstance(config["text_config"], dict):
        raise Rejected("模型 text_config 无效")
    # Keep startup free of the torch-dependent draft runtime.
    spec = config.get("speculators_config")
    if ("dspark" in str(config.get("model_type", "")).lower()
            or "dspark" in str(config.get("architectures", "")).lower()
            or str(config.get("speculators_model_type", "")).lower() == "dspark"
            or isinstance(spec, dict) and str(spec.get("algorithm", "")).lower() == "dspark"):
        raise Rejected("独立草稿模型需要 verifier 样本，请使用专用 CLI")
    if not any(root.glob("*.safetensors")):
        raise Rejected("模型缺少 safetensors 权重")
    return config


def _device_list(spec):
    # Both legacy CLI parsers default an unqualified second index to npu.
    if spec == "cpu":
        return spec
    kind, ids = spec.split(":")
    numbers = [int(i) for i in ids.split(",")]
    if len(set(numbers)) != len(numbers):
        raise Rejected("设备列表包含重复编号")
    return ",".join(f"{kind}:{i}" for i in numbers)


def _file_versions(profile):
    # Detect ordinary in-place redeployments without reading TBs of tensor data.
    # This metadata fingerprint is not a cryptographic hash of weight contents.
    files = [Path(profile.rotation_matrix)] if profile.rotation_matrix else []
    try:
        for path in (profile.ref_model, profile.quant_model):
            if path:
                files.extend(f for f in Path(path).iterdir()
                             if f.suffix in {".safetensors", ".json", ".model", ".jinja", ".py"})
        stamps = []
        for file in sorted(files):
            s = file.stat()
            stamps.append((str(file), s.st_size, s.st_mtime_ns, s.st_ino))
        return stamps
    except OSError:
        raise Rejected("模型目录或文件版本发生变化，请重新检查") from None


def inspect_model(profile):
    for group in (profile.devices, profile.ref_devices, profile.quant_devices):
        if group:
            _device_list(group)
    raw = _config(profile.quant_model)
    if profile.ref_model:
        ref = _config(profile.ref_model)
        try:
            validate_pair(ref, raw)
        except ValueError:
            raise Rejected("Ref 与 Quant 主干配置不一致") from None
        a, b = ref.get("text_config") or ref, raw.get("text_config") or raw
        for k in ("num_hidden_layers", "hidden_size", "vocab_size"):
            if k in a and k in b and a[k] != b[k]:
                raise Rejected("Ref 与 Quant 层数或维度不一致")
    else:
        ref = None
    if profile.rotation_matrix:
        _check_file(profile.rotation_matrix)
    kind = text_adapter(raw)
    evidence = describe_checkpoint(profile.quant_model, "quant", formats={})
    # Do not claim runtime coverage until a task actually returns observations.
    modes = ["boundary"]
    if profile.ref_model:
        modes.append("l1")
        # Legacy K3 ModuleList experts cannot be materialized in ReplayProvider.
        if raw.get("model_type") != "kimi_k3":
            modes.extend(["l2", "full"])
    if profile.captures:
        modes.append("intermittent")
    return {
        "model_type": kind or evidence.get("model_type", "auto"),
        "layers": evidence.get("num_hidden_layers"), "modes": modes,
        "captures": sorted(profile.captures), "prefill_parallel": "pp",
        "attention": sorted(set(filter(None, evidence.get("attention", [])))),
        "full_prefix_recompute": not generation_uses_cache(kind),
        "activation_profile_modes": [m for m in modes if m in ("l1", "full")],
        "lm_head_activation_quant_modes": [m for m in modes if m != "l2"],
        "sampling_trace_mode": "boundary",
        "external_rotation_modes": [m for m in modes if m != "boundary" and m != "intermittent"]
        if profile.rotation_matrix else [],
    }, _digest([profile.model_dump(), raw, ref, _file_versions(profile)])


def _check_file(path):
    if not Path(path).is_absolute() or not Path(path).is_file():
        raise Rejected("请管理员检查注册的本地文件")


def cached_layers(folder):
    """Check the manifest AND both sides' tensors without deserializing weights."""
    cache = folder / ".cache"
    if folder.is_symlink() or cache.is_symlink() or not cache.is_dir():
        return []
    manifests = list(cache.glob("latest_l1_*.json"))
    if len(manifests) != 1 or manifests[0].is_symlink():
        return []
    try:
        entry = json.loads(manifests[0].read_text(encoding="utf-8"))
        layers = {i for i in entry["layers"] if type(i) is int and i >= 0}
        for side in ("ref", "quant"):
            prefix = f"{entry[side + '_model_hash']}_{entry['prompt_hash']}_s"
            pattern = re.compile(re.escape(prefix) + r"\d+_L(\d+)_" + side + r"_.*\.pt$")
            layers &= {int(m[1]) for f in cache.iterdir() if (m := pattern.fullmatch(f.name))
                       and not f.is_symlink() and f.is_file()}
        return sorted(layers)
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _restore_source(folder, expected_hash):
    # The first field of ReportData is overview. Decode only this bounded
    # prefix, even when millions of positions follow. Do not store prompts
    # in the queue or ask the agent to reconstruct a rendered chat.
    report = folder / "report" / "report_data.json"
    try:
        if report.is_symlink() or report.parent.is_symlink():
            raise ValueError
        with report.open("rb") as handle:
            data = handle.read(12 << 20).decode("utf-8", errors="ignore")
        match = re.match(r'\s*\{\s*"overview"\s*:\s*', data)
        if not match:
            raise ValueError
        overview = json.JSONDecoder().raw_decode(data, match.end())[0]
        source, text = overview["input_mode"], overview["prompt"]
        if source in ("messages", "prompt") and isinstance(text, str):
            for template in ("auto", "always", "never"):
                if _digest([source, text, template]) == expected_hash:
                    return source, text, template
    except (OSError, ValueError, TypeError, KeyError):
        pass
    raise Rejected("无法校验父任务的原始输入，拒绝重放")


def plan(task, registry, queue):
    profile = registry.models.get(task.model)
    if profile is None:
        raise Rejected("模型未注册，请查询 models")
    info, signature = inspect_model(profile)
    if task.mode not in info["modes"]:
        raise Rejected("模型未配置该模式所需的参考模型或现场文件")
    mode = "boundary" if isinstance(task, Captured) else task.mode
    args = ["--mode", mode, "--quant_model", profile.quant_model, "--dtype", profile.dtype]
    meta = {"model": task.model, "mode": mode, "profile_hash": signature}
    if isinstance(task, (Compare, Generate, Captured)):
        meta["lm_head_activation_quant"] = task.lm_head_activation_quant
        args.extend(["--lm_head_activation_quant", task.lm_head_activation_quant])
    if profile.rotation_matrix and mode != "boundary":
        args.extend(["--rotation_matrix", profile.rotation_matrix])
    if mode == "boundary":
        args.extend(["--devices", _device_list(profile.devices)])
        if isinstance(task, Generate) and task.run_ref:
            if not profile.ref_model:
                raise Rejected("未配置参考模型")
            args.extend(["--ref_model", profile.ref_model])
        else:
            args.append("--no_ref")
    else:
        args.extend(["--ref_model", profile.ref_model, "--ref_devices", _device_list(profile.ref_devices),
                     "--quant_devices", _device_list(profile.quant_devices), "--compare_mode", "grouped_dual",
                     "--layers_per_shard", str(profile.layers_per_shard)])
    if isinstance(task, Captured):
        capture = profile.captures.get(task.capture)
        if capture is None:
            raise Rejected("未注册该现场")
        meta["issue_mode"] = "intermittent"
        _check_file(capture.logits)
        args.extend(["--boundary_issue_mode", "intermittent", "--captured_logits_json", capture.logits])
        if capture.request:
            _check_file(capture.request)
            args.extend(["--captured_request_json", capture.request])
        return args, "", meta

    if isinstance(task, Replay):
        parent = queue.get(task.parent_id)
        prior = parent["metadata"]
        if (parent["status"] != "succeeded" or prior.get("mode") not in {"l1", "full"}
                or prior.get("model") != task.model or prior.get("profile_hash") != signature):
            raise Rejected("需要同一模型配置下已完成的 L1 或 full 父任务")
        folder = queue.root / task.parent_id
        if not set(task.target_layers).issubset(cached_layers(folder)):
            raise Rejected("请求层不在父任务的有效缓存中，请查询 result.cached_layers")
        source, text, template = _restore_source(folder, prior["input_hash"])
        layers = sorted(set(task.target_layers))
        meta.update(parent_id=task.parent_id, target_layers=layers)
        args.extend(["--target_layers", ",".join(map(str, layers))])
    else:
        source, text, template = "prompt", task.prompt, task.chat_template_mode
        if task.messages:
            source = "messages"
            text = json.dumps([m.model_dump() for m in task.messages], ensure_ascii=False)
        args.extend(["--thinking", "chat" if task.thinking else "none"])
    meta["input_hash"] = _digest([source, text, template])
    args.extend(["--chat_template_mode", template])
    if isinstance(task, Compare):
        meta.update(activation_profile=task.activation_profile, activation_quant=task.activation_quant)
        args.extend(["--cache_top_k", str(task.cache_top_k)])
        if task.activation_profile:
            args.append("--activation_profile")
        if task.activation_quant:
            args.append("--activation_quant")
        if task.logits_top_k:
            args.extend(["--logits_top_k", str(task.logits_top_k)])
    if isinstance(task, Generate):
        meta.update(issue_mode="reproducible", sampling_trace_steps=task.sampling_trace_steps)
        for key in ("max_new_tokens", "sampling_trace_steps", "num_runs", "concurrency"):
            args.extend(["--" + key, str(getattr(task, key))])
        if task.framework_bad_reproduced is not None:
            args.extend(["--framework_bad_reproduced", str(task.framework_bad_reproduced).lower()])
        if task.messages:
            payload = task.model_dump(include={"messages", "temperature", "top_p", "top_k", "seed"},
                                      exclude_none=True)
            payload["chat_template_kwargs"] = {"thinking": task.thinking}
            return args + ["--request_json_stdin"], json.dumps(payload, ensure_ascii=False), meta
    return args + ["--" + source + "_stdin"], text, meta
