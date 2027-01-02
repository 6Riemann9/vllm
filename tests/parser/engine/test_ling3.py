# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.parser.engine.replay_harness import MockTokenizer, _test_request
from vllm.parser.ling3 import Ling3Parser
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager


def _tokenizer() -> MockTokenizer:
    vocab = {
        "<think>": 1,
        "</think>": 2,
        "<tool_call>": 3,
        "</tool_call>": 4,
        "<arg_key>": 5,
        "</arg_key>": 6,
        "<arg_value>": 7,
        "</arg_value>": 8,
    }
    return MockTokenizer(vocab=vocab, tokens=[])


def test_ling3_registered():
    assert ReasoningParserManager.get_reasoning_parser("ling3") is not None
    assert ToolParserManager.get_tool_parser("ling3") is not None


def test_ling3_defaults_thinking_on():
    parser_cls = ReasoningParserManager.get_reasoning_parser("ling3")
    parser = parser_cls(_tokenizer())

    assert parser.reasoning_start_str == "<think>"
    assert parser.reasoning_end_str == "</think>"

    reasoning, content = parser.extract_reasoning(
        "<think>reason</think>answer", _test_request()
    )

    assert reasoning == "reason"
    assert content == "answer"


def test_ling3_disable_thinking_keeps_reasoning_as_content():
    parser_cls = ReasoningParserManager.get_reasoning_parser("ling3")
    parser = parser_cls(
        _tokenizer(),
        chat_template_kwargs={"enable_thinking": False},
    )

    reasoning, content = parser.extract_reasoning(
        "<think>reason</think>answer", _test_request()
    )

    assert reasoning is None
    assert content == "<think>reason</think>answer"


@pytest.mark.parametrize("model_output", ["only reasoning", "<think>only reasoning"])
def test_ling3_truncated_reasoning_stays_reasoning(model_output):
    parser_cls = ReasoningParserManager.get_reasoning_parser("ling3")
    parser = parser_cls(
        _tokenizer(),
        chat_template_kwargs={"enable_thinking": True},
    )

    reasoning, content = parser.extract_reasoning(model_output, _test_request())

    assert reasoning == "only reasoning"
    assert content is None


def test_ling3_tool_call_without_newline():
    parser_cls = ToolParserManager.get_tool_parser("ling3")
    parser = parser_cls(_tokenizer())

    result = parser.extract_tool_calls(
        "<tool_call>get_weather<arg_key>city</arg_key>"
        "<arg_value>Beijing</arg_value></tool_call>",
        request=_test_request(),
    )

    assert result.tools_called
    assert result.content is None
    assert result.tool_calls[0].function.name == "get_weather"
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "city": "Beijing",
    }


def test_ling3_tool_call_without_args():
    parser_cls = ToolParserManager.get_tool_parser("ling3")
    parser = parser_cls(_tokenizer())

    result = parser.extract_tool_calls(
        "<tool_call>ping</tool_call>",
        request=_test_request(),
    )

    assert result.tools_called
    assert result.content is None
    assert result.tool_calls[0].function.name == "ping"
    assert json.loads(result.tool_calls[0].function.arguments) == {}


def test_ling3_object_arg_with_literal_arg_value_end():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "save",
                "parameters": {
                    "type": "object",
                    "properties": {"p": {"type": "object"}},
                },
            },
        }
    ]
    req = _test_request(tools=tools)
    text = (
        "</think><tool_call>save<arg_key>p</arg_key>"
        '<arg_value>{"a": "see </arg_value> here"}</arg_value></tool_call>'
    )

    result = Ling3Parser(_tokenizer(), req.tools).extract_tool_calls(text, req)
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "p": {"a": "see </arg_value> here"}
    }

    stream_parser = Ling3Parser(_tokenizer(), req.tools)
    chunks = [text[i : i + 3] for i in range(0, len(text), 3)]
    args: list[str] = []
    for i, chunk in enumerate(chunks):
        delta = stream_parser.parse_delta(chunk, [], req, finished=i == len(chunks) - 1)
        for tc in (delta and delta.tool_calls) or []:
            if tc.function and tc.function.arguments:
                args.append(tc.function.arguments)
    assert "".join(args) == result.tool_calls[0].function.arguments


def test_ling3_string_args_forming_json_across_boundary():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "join_parts",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string"},
                        "q": {"type": "string"},
                    },
                },
            },
        }
    ]
    req = _test_request(tools=tools)
    text = (
        "</think><tool_call>join_parts"
        '<arg_key>s</arg_key><arg_value>{"a": "</arg_value>'
        '<arg_key>q</arg_key><arg_value>"}</arg_value></tool_call>'
    )

    result = Ling3Parser(_tokenizer(), req.tools).extract_tool_calls(text, req)
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "s": '{"a": "',
        "q": '"}',
    }

    for chunk_size in (1, 3):
        stream_parser = Ling3Parser(_tokenizer(), req.tools)
        chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
        args: list[str] = []
        for i, chunk in enumerate(chunks):
            delta = stream_parser.parse_delta(
                chunk, [], req, finished=i == len(chunks) - 1
            )
            for tc in (delta and delta.tool_calls) or []:
                if tc.function and tc.function.arguments:
                    args.append(tc.function.arguments)
        assert "".join(args) == result.tool_calls[0].function.arguments

    # Also verify through the serving ToolParser adapter (`--tool-call-parser ling3`).
    adapter = ToolParserManager.get_tool_parser("ling3")(_tokenizer(), req.tools)
    content = text.removeprefix("</think>")
    adapted = adapter.extract_tool_calls(content, req)
    assert adapted.tools_called
    assert json.loads(adapted.tool_calls[0].function.arguments) == {
        "s": '{"a": "',
        "q": '"}',
    }
