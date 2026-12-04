# Copyright 2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from types import SimpleNamespace

import pytest
import torch

from aspec.data import dataset as dataset_module
from aspec.data.parse import create_parser
from aspec.data.template import TEMPLATE_REGISTRY
from aspec.data.utils import unpack_loss_mask

TOOLS = [{"type": "function", "function": {"name": "lookup_city", "parameters": {}}}]
MESSAGES = [
    {"role": "user", "content": "weather"},
    {"role": "assistant", "content": "sunny"},
]
ASSISTANT_HEADER = TEMPLATE_REGISTRY.get("ling3").assistant_header
THINKING_TEMPLATE = TEMPLATE_REGISTRY.get("deepseek-v32")


class RecordingTokenizer:
    """Character-level tokenizer that records the template arguments it receives."""

    pad_token_id = 0
    unk_token_id = 0
    bos_token = ""

    def __init__(self, template_name="ling3"):
        self.chat_calls = []
        self.template = TEMPLATE_REGISTRY.get(template_name)

    def render(self, messages, tools=None, add_generation_prompt=False):
        template = self.template
        parts = []
        if tools is not None:
            parts.append("[TOOLS]" + json.dumps(tools, sort_keys=True))
        for message in messages:
            header = (
                template.assistant_header
                if message["role"] == "assistant"
                else template.user_header
            )
            parts.append(header + message["content"] + template.end_of_turn_token)
        if add_generation_prompt:
            parts.append(template.assistant_header)
        return "".join(parts)

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        self.chat_calls.append({"messages": messages, **kwargs})
        return self.render(
            messages, kwargs.get("tools"), kwargs.get("add_generation_prompt", False)
        )

    def __call__(self, text, **kwargs):
        ids = [ord(char) for char in text][: kwargs.get("max_length", len(text))]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


class RejectingTokenizer(RecordingTokenizer):
    """A tokenizer whose chat template rejects the request."""

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        raise TypeError("chat template does not support tools")


def _args(tmp_path, source, *, defer_tokenization):
    return SimpleNamespace(
        cache_dir=str(tmp_path / "cache"),
        chat_template="ling3",
        defer_tokenization=defer_tokenization,
        last_turn_loss_only=False,
        max_seq_length=256,
        min_loss_tokens=1,
        num_proc=1,
        prompt_key="conversations",
        renderer=None,
        target_model_path="stub-model",
        train_data_path=str(source),
        train_with_decode=False,
        dynamic_loss_mask=False,
    )


def _load(tmp_path, monkeypatch, row, *, defer_tokenization, tokenizer=None):
    source = tmp_path / "rows.jsonl"
    source.write_text(json.dumps(row) + "\n")
    tokenizer = tokenizer or RecordingTokenizer()
    monkeypatch.setattr(dataset_module, "load_tokenizer", lambda *_a, **_kw: tokenizer)
    dataset_module._worker_state.clear()
    prompts = dataset_module.load_conversation_dataset(
        _args(tmp_path, source, defer_tokenization=defer_tokenization)
    )
    return tokenizer, prompts


def test_tokenized_rows_forward_tools_to_the_chat_template(tmp_path, monkeypatch):
    row = {"data_id": "row-1", "conversations": MESSAGES, "tools": TOOLS}
    tokenizer, prompts = _load(tmp_path, monkeypatch, row, defer_tokenization=False)

    assert tokenizer.chat_calls[-1]["tools"] == TOOLS
    expected = tokenizer.render(MESSAGES, TOOLS)
    assert prompts[0]["input_ids"][0].tolist() == [ord(char) for char in expected]


def test_format_only_rows_forward_tools_to_the_chat_template(tmp_path, monkeypatch):
    row = {"data_id": "row-1", "conversations": MESSAGES, "tools": TOOLS}
    tokenizer, prompts = _load(tmp_path, monkeypatch, row, defer_tokenization=True)

    assert tokenizer.chat_calls[-1]["tools"] == TOOLS
    assert prompts[0]["formatted_prompt"] == tokenizer.render(MESSAGES, TOOLS)


def test_rows_without_tools_do_not_send_a_tools_argument(tmp_path, monkeypatch):
    row = {"data_id": "row-1", "conversations": MESSAGES}
    tokenizer, _ = _load(tmp_path, monkeypatch, row, defer_tokenization=False)

    assert "tools" not in tokenizer.chat_calls[-1]


@pytest.mark.parametrize("defer_tokenization", [False, True])
def test_tool_rows_fail_closed_when_the_template_rejects_tools(
    tmp_path, monkeypatch, defer_tokenization
):
    row = {"data_id": "row-1", "conversations": MESSAGES, "tools": TOOLS}

    with pytest.raises(ValueError, match="tool-bearing"):
        _load(
            tmp_path,
            monkeypatch,
            row,
            defer_tokenization=defer_tokenization,
            tokenizer=RejectingTokenizer(),
        )


def test_rows_without_tools_keep_the_fallback_and_report_the_cause(tmp_path, monkeypatch):
    row = {"data_id": "row-1", "conversations": MESSAGES}

    with pytest.warns(UserWarning, match="does not have a chat_template.*TypeError"):
        _, prompts = _load(
            tmp_path,
            monkeypatch,
            row,
            defer_tokenization=False,
            tokenizer=RejectingTokenizer(),
        )
    assert prompts[0]["input_ids"].numel() > 0


def test_tool_schema_is_never_supervised(tmp_path, monkeypatch):
    row = {"data_id": "row-1", "conversations": MESSAGES, "tools": TOOLS}
    _, prompts = _load(tmp_path, monkeypatch, row, defer_tokenization=False)

    mask = unpack_loss_mask(prompts[0]["packed_loss_mask"])
    ids = prompts[0]["input_ids"][0]
    supervised = "".join(chr(int(i)) for i, m in zip(ids, mask.tolist()) if m)
    assert "[TOOLS]" not in supervised
    assert "lookup_city" not in supervised
    assert "sunny" in supervised


@pytest.mark.parametrize("defer_tokenization", [False, True])
def test_rows_repeating_the_assistant_header_in_tools_fail_closed(
    tmp_path, monkeypatch, defer_tokenization
):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_city",
                "description": f"answer with the {ASSISTANT_HEADER} marker",
                "parameters": {},
            },
        }
    ]
    row = {"data_id": "row-1", "conversations": MESSAGES, "tools": tools}

    with pytest.raises(ValueError, match="assistant header"):
        _load(tmp_path, monkeypatch, row, defer_tokenization=defer_tokenization)


@pytest.mark.parametrize("defer_tokenization", [False, True])
def test_rows_repeating_the_assistant_header_in_a_user_turn_fail_closed(
    tmp_path, monkeypatch, defer_tokenization
):
    messages = [
        {"role": "user", "content": f"what does {ASSISTANT_HEADER} mean?"},
        {"role": "assistant", "content": "sunny"},
    ]
    row = {"data_id": "row-1", "conversations": messages}

    with pytest.raises(ValueError, match="assistant header"):
        _load(tmp_path, monkeypatch, row, defer_tokenization=defer_tokenization)


@pytest.mark.parametrize("add_generation_prompt", [False, True])
def test_thinking_native_rendering_ignores_the_callers_generation_prompt(add_generation_prompt):
    parser = create_parser(RecordingTokenizer("deepseek-v32"), THINKING_TEMPLATE)

    text = parser.format(MESSAGES, add_generation_prompt=add_generation_prompt)

    assert text.count(THINKING_TEMPLATE.assistant_header) == 1


@pytest.mark.parametrize("add_generation_prompt", [False, True])
def test_thinking_native_rendering_still_rejects_a_repeated_header(add_generation_prompt):
    parser = create_parser(RecordingTokenizer("deepseek-v32"), THINKING_TEMPLATE)
    messages = [
        {"role": "user", "content": "weather"},
        {"role": "assistant", "content": f"see {THINKING_TEMPLATE.assistant_header}"},
    ]

    with pytest.raises(ValueError, match="assistant header"):
        parser.format(messages, add_generation_prompt=add_generation_prompt)


@pytest.mark.parametrize("add_generation_prompt", [False, True])
def test_thinking_fallback_header_count_follows_the_rendered_path(add_generation_prompt):
    parser = create_parser(RejectingTokenizer("deepseek-v32"), THINKING_TEMPLATE)

    with pytest.warns(UserWarning):
        text = parser.format(MESSAGES, add_generation_prompt=add_generation_prompt)

    assert text.count(THINKING_TEMPLATE.assistant_header) == 1 + int(add_generation_prompt)


@pytest.mark.parametrize("add_generation_prompt", [False, True])
def test_thinking_fallback_still_rejects_a_repeated_header(add_generation_prompt):
    parser = create_parser(RejectingTokenizer("deepseek-v32"), THINKING_TEMPLATE)
    messages = [
        {"role": "user", "content": "weather"},
        {"role": "assistant", "content": f"see {THINKING_TEMPLATE.assistant_header}"},
    ]

    with pytest.warns(UserWarning):
        with pytest.raises(ValueError, match="assistant header"):
            parser.format(messages, add_generation_prompt=add_generation_prompt)
