"""Local text-only input contracts for the two versioned model adapters.

The checkpoints contain Python code. Never import arbitrary code from a model
directory, add it to sys.path or enable AutoTokenizer's trust_remote_code.
Only the audited encoder bytes below are eligible for execution.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType
from uuid import uuid4

from .text_adapters import K31, V41, text_adapter

# Published ModelScope file SHA-256 values for deepseek-ai/DeepSeek-V4.1-Flash
# and -1214, and moonshotai/Kimi-K3.1-Pro. Check the bytes we actually run.
_ENCODERS = {
    "encoding/encoding.py": {
        "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2",
        "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
    },
    "tokenization_kimi.py": {"204ee39fbf13a6d6608b0d3ca1b4b04a14ac5f0a062a7fdee02e61f5d936f9c6"},
    "encoding_k3.py": {"12f5e7ef583339f0bf489a37072d535fa86ec4da1e9fbd2f159cd7ab3cf739a2"},
}
_RAW_HINT = "请恢复该版本官方模板/编码文件，或用 --prompt_file 输入已渲染的 .txt 文本。"
_THINK = "<|open|>think<|sep|>"
_RESPONSE = "<|open|>response<|sep|>"


def _load_encoder(root, relative, module):
    path = root / relative
    if not path.is_file():
        raise ValueError(f"缺少 {relative}。{_RAW_HINT}")
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() not in _ENCODERS[relative]:
        raise ValueError(f"{relative} SHA-256 与支持的官方版本不同，拒绝执行。{_RAW_HINT}")
    # A new private namespace isolates checkpoints and never resolves a .pyc
    # or any unrelated local Python file by name.
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


def _kimi_tokenizer(root):
    # K3.1 implements XTML as protected and literal BPE segments. The tokenizer
    # imports .encoding_k3 and dataclass introspection needs its module name.
    package = "_acc_k31_" + uuid4().hex
    encoder = ModuleType(package + ".encoding_k3")
    tokenizer = ModuleType(package + ".tokenization_kimi")
    tokenizer.__package__ = package
    sys.modules[encoder.__name__] = encoder
    try:
        if (root / "encoding_k3.py").is_file():
            _load_encoder(root, "encoding_k3.py", encoder)
        else:
            # Raw .txt does not use XTML. Fail on the first structured call.
            def missing(*args, **kwargs):
                raise ValueError(f"缺少 encoding_k3.py。{_RAW_HINT}")
            encoder.is_batched_conversation = encoder.build_chat_segments = missing
        _load_encoder(root, "tokenization_kimi.py", tokenizer)
        return tokenizer.TikTokenTokenizer.from_pretrained(str(root), local_files_only=True)
    except ModuleNotFoundError as exc:
        if exc.name == "tiktoken":
            raise ImportError("Kimi-K3.1-Pro 原生 tokenizer 需要安装 tiktoken。") from exc
        raise
    finally:
        sys.modules.pop(encoder.__name__, None)


def load_text_tokenizer(model_path):
    """Load locally from the checkpoint, without resolving the model class."""
    from transformers import PreTrainedTokenizerFast

    root = Path(model_path)
    kind = text_adapter(json.loads((root / "config.json").read_text(encoding="utf-8")))
    if not kind:
        raise ValueError("Expected a DeepSeek-V4.1 or Kimi-K3.1 text checkpoint")
    native_kimi = kind == K31 and (root / "tiktoken.model").is_file()
    if native_kimi:
        tok = _kimi_tokenizer(root)
    elif (root / "tokenizer.json").is_file():
        tok = PreTrainedTokenizerFast.from_pretrained(str(root), local_files_only=True)
        template = root / "chat_template.jinja"
        if not tok.chat_template and template.is_file():
            tok.chat_template = template.read_text(encoding="utf-8")
    else:
        raise ValueError(f"{root} 缺少 {kind} 的分词器文件，请恢复该版本官方 tokenizer。")
    tok._acc_text_adapter = kind
    tok._acc_native_kimi = native_kimi
    return tok


def render_adapter_messages(tokenizer, messages, tools, thinking):
    """Render exactly one conversation, preserving model-specific token IDs."""
    import torch

    for message in messages:
        for field in ("content", "content_blocks"):
            parts = message.get(field)
            if isinstance(parts, list) and any(
                not isinstance(part, dict) or part.get("type") != "text" for part in parts
            ):
                raise ValueError("DeepSeek-V4.1 / Kimi-K3.1 仅支持文本消息")
    enabled = thinking == "chat"
    params = dict(conversation=messages, add_generation_prompt=True)
    if tools:
        params["tools"] = tools
    if tokenizer._acc_native_kimi:
        # The official implementation ignores enable_thinking.
        params["thinking"] = enabled
    elif tokenizer.chat_template:
        params.update(thinking=enabled, enable_thinking=enabled)
    elif tokenizer._acc_text_adapter == V41:
        encoder = _load_encoder(Path(tokenizer.name_or_path), "encoding/encoding.py",
                                ModuleType("_acc_v41_encoding"))
        if tools:
            messages = list(messages)
            if messages and messages[0].get("role") == "system":
                if not messages[0].get("tools"):
                    messages[0] = dict(messages[0], tools=tools)
            else:
                messages.insert(0, {"role": "system", "content": "", "tools": tools})
        prompt = encoder.encode_messages(messages, thinking_mode="thinking" if enabled else "chat")
        # The 1214 encoder tracks literal/control spans on its str subclass.
        ids = (encoder.tokenize_prompt(prompt, tokenizer) if hasattr(encoder, "tokenize_prompt")
               else tokenizer.encode(prompt, add_special_tokens=False))
        return str(prompt), torch.tensor([ids], dtype=torch.long)
    else:
        raise ValueError(f"缺少 Kimi-K3.1 官方编码或 chat_template。{_RAW_HINT}")
    rendered = tokenizer.apply_chat_template(tokenize=False, **params)
    encoded = tokenizer.apply_chat_template(tokenize=True, return_tensors="pt", **params)
    return rendered, encoded


def decode_kimi_output(tokenizer, new_tokens):
    """Keep the full XTML string and split channels even if the prompt opened one."""
    raw = tokenizer.decode(new_tokens, skip_special_tokens=False)
    think_end = "<|close|>think<|sep|>"
    reasoning, close, rest = raw.partition(think_end)
    started = getattr(tokenizer, "_acc_thinking_open", False) or raw.startswith(_THINK)
    truncated = started and not close and _RESPONSE not in raw
    answer = "" if truncated else (rest if close else raw)
    answer = answer.removeprefix(_RESPONSE)
    for marker in ("<|close|>response<|sep|>", "<|close|>message<|sep|>", "<|end_of_msg|>", "[EOS]"):
        answer = answer.partition(marker)[0]
    return {
        "raw_text": raw,
        "answer": answer.strip(),
        "thinking": reasoning.removeprefix(_THINK).strip() if close or truncated else "",
        "thinking_truncated": truncated,
    }
