"""Offline checks for the text adapters' input and generation boundaries."""

import json
from types import SimpleNamespace

import pytest
import torch

from accuracy_checker import adapter_tokenizer as adapter
from accuracy_checker.input_resolver import resolve_model_input


_MESSAGES = [{"role": "user", "content": "hello"}]


def _checkpoint(path, kind, template=None):
    from tokenizers import Tokenizer, models, pre_tokenizers

    (path / "config.json").write_text(json.dumps({"model_type": kind}))
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "think": 2, "chat": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.save(str(path / "tokenizer.json"))
    if template:
        (path / "chat_template.jinja").write_text(template, encoding="utf-8")
    return adapter.load_text_tokenizer(path)


def test_v41_uses_local_jinja_and_preserves_raw_text(tmp_path):
    tok = _checkpoint(tmp_path, "deepseek_v41",
                      "{{ messages[0]['content'] }} {{ 'think' if enable_thinking else 'chat' }}")
    structured = resolve_model_input(tok, messages=_MESSAGES, thinking="none")
    assert structured["rendered_text"] == "hello chat"
    assert structured["input_ids"].tolist() == [[1, 3]]
    assert resolve_model_input(tok, prompt="hello", chat_template_mode="always")["input_ids"].tolist() == [[1, 2]]
    assert resolve_model_input(tok, prompt="hello")["input_ids"].tolist() == [[1]]
    with pytest.raises(ValueError, match="structured messages"):
        resolve_model_input(tok, messages=_MESSAGES, chat_template_mode="never")
    with pytest.raises(ValueError, match="仅支持文本"):
        resolve_model_input(tok, messages=[{"role": "user", "content": [{"type": "image_url"}]}])


@pytest.mark.parametrize("kind", ["deepseek_v41", "kimi_k31"])
def test_missing_encoder_fails_on_messages_only(tmp_path, kind):
    tok = _checkpoint(tmp_path, kind)
    with pytest.raises(ValueError, match="--prompt_file"):
        resolve_model_input(tok, messages=_MESSAGES)
    assert resolve_model_input(tok, prompt="hello")["input_ids"].tolist() == [[1]]


@pytest.mark.parametrize("kind,source", [
    ("deepseek_v41", "encoding/encoding.py"), ("kimi_k31", "encoding_k3.py"),
    ("kimi_k31", "tokenization_kimi.py"),
])
def test_unrecognized_checkpoint_code_cannot_run(tmp_path, kind, source):
    path = tmp_path / source
    path.parent.mkdir(exist_ok=True)
    path.write_text("raise AssertionError('untrusted code executed')")
    if kind == "kimi_k31":
        (tmp_path / "tiktoken.model").touch()
    with pytest.raises(ValueError, match="SHA-256"):
        tok = _checkpoint(tmp_path, kind)
        resolve_model_input(tok, messages=_MESSAGES)


def test_direct_v41_tokenizer_does_not_use_legacy_v4_fallback():
    from tests.test_input_resolver import _DeepSeekV4NoTemplateTokenizer
    tok = _DeepSeekV4NoTemplateTokenizer()
    tok.name_or_path = "/models/DeepSeek-V4.1-Flash-1214"
    with pytest.raises(ValueError, match="chat_template"):
        resolve_model_input(tok, messages=_MESSAGES)
    assert not tok.tokenize_calls


def test_v41_encoder_preserves_special_spans_and_tool_arguments(tmp_path, monkeypatch):
    tok = _checkpoint(tmp_path, "deepseek_v41")

    class Prompt(str):
        pass

    def encode_messages(messages, thinking_mode):
        assert messages[0]["tools"][0]["type"] == "function"
        assert messages[1] == _MESSAGES[0] and thinking_mode == "chat"
        return Prompt("hello")

    def tokenize_prompt(prompt, tokenizer):
        assert isinstance(prompt, Prompt) and tokenizer is tok
        return [11, 22, 33]

    encoder = SimpleNamespace(encode_messages=encode_messages, tokenize_prompt=tokenize_prompt)
    monkeypatch.setattr(adapter, "_load_encoder", lambda *args: encoder)
    resolved = resolve_model_input(tok, messages=_MESSAGES, request_tools=[{"type": "function"}], thinking="none")
    assert resolved["input_ids"].tolist() == [[11, 22, 33]]
    assert _MESSAGES == [{"role": "user", "content": "hello"}]


def test_kimi_uses_official_segment_ids_and_thinking_switch():
    class Native:
        _acc_text_adapter = "kimi_k31"
        _acc_native_kimi = True

        def apply_chat_template(self, conversation, add_generation_prompt, thinking, tokenize, return_tensors=None):
            assert add_generation_prompt and conversation == _MESSAGES
            if tokenize:
                return torch.tensor([[44, 5 if thinking else 6]])
            return "hello" + (adapter._THINK if thinking else adapter._RESPONSE)

    tok = Native()
    for thinking, final in (("chat", 5), ("none", 6)):
        resolved = resolve_model_input(tok, messages=_MESSAGES, thinking=thinking)
        assert resolved["input_ids"].tolist() == [[44, final]]
        assert tok._acc_thinking_open == (thinking == "chat")


@pytest.mark.parametrize("start,body,thinking,answer,truncated", [
    (False, "abc<|close|>response<|sep|><|end_of_msg|>", "", "abc", False),
    (True, "xyz<|close|>think<|sep|><|open|>response<|sep|>abc", "xyz", "abc", False),
    (True, "xyz", "xyz", "", True),
    (False, "abc", "", "abc", False),
])
def test_kimi_decode_preserves_raw_output_and_handles_open_prompt(start, body, thinking, answer, truncated):
    tok = SimpleNamespace(_acc_thinking_open=start, decode=lambda *args, **kwargs: body)
    decoded = adapter.decode_kimi_output(tok, [9])
    assert decoded == dict(raw_text=body, thinking=thinking, answer=answer, thinking_truncated=truncated)
