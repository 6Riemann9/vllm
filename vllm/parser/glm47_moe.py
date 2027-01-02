# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-4.7 parser for reasoning and tool calls.

GLM-4.7 uses XML-like tool calls::

    <tool_call>func_name<arg_key>key</arg_key><arg_value>value</arg_value></tool_call>

The function name can be followed directly by the first `<arg_key>` tag,
and tool calls may have no arguments.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from typing import TYPE_CHECKING

import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ArgValueExtender,
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.tool_parsers.utils import find_tool_properties

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
ARG_KEY_START = "<arg_key>"
ARG_KEY_END = "</arg_key>"
ARG_VALUE_START = "<arg_value>"
ARG_VALUE_END = "</arg_value>"

# Special tokens that delimit conversation turns in a rendered GLM prompt.
# Reasoning markers belonging to earlier turns must not be mistaken for the
# state of the turn currently being generated.
GLM_TURN_BOUNDARIES = frozenset(
    ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>")
)

_VALUE_START_RE = re.compile(r"\s*" + re.escape(ARG_VALUE_START))
_JSON_DECODER = json.JSONDecoder()
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_JSON_TRUNCATED_NUMBER_TAILS = frozenset(("-", ".", "e", "E", "e+", "e-", "E+", "E-"))
_JSON_KEYWORDS = ("true", "false", "null")
_NON_CONTAINER_SCHEMA_TYPES = frozenset(
    {
        "string",
        "str",
        "text",
        "varchar",
        "char",
        "enum",
        "integer",
        "int",
        "int32",
        "int64",
        "uint",
        "uint32",
        "uint64",
        "long",
        "short",
        "unsigned",
        "number",
        "float",
        "float32",
        "float64",
        "double",
        "boolean",
        "bool",
        "null",
    }
)
_CONTAINER_SCHEMA_KEYWORDS = (
    "$ref",
    "properties",
    "additionalProperties",
    "patternProperties",
    "items",
    "prefixItems",
)


def _schema_is_non_container(schema: object) -> bool:
    """Return True if *schema* explicitly restricts a parameter to non-container
    values (e.g. string/number/boolean/null) and cannot be a JSON object/array.

    Untyped schemas (e.g. `{}`), `$ref` schemas, and unions allowing `object`
    or `array` return False so JSON container scanning stays enabled.
    """
    if not isinstance(schema, dict) or any(
        kw in schema for kw in _CONTAINER_SCHEMA_KEYWORDS
    ):
        return False

    found_type = False
    if "type" in schema:
        schema_type = schema["type"]
        if isinstance(schema_type, str):
            if schema_type.strip().lower() not in _NON_CONTAINER_SCHEMA_TYPES:
                return False
            found_type = True
        elif isinstance(schema_type, list) and schema_type:
            if not all(
                isinstance(t, str) and t.strip().lower() in _NON_CONTAINER_SCHEMA_TYPES
                for t in schema_type
            ):
                return False
            found_type = True
        else:
            return False

    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        if any(isinstance(v, (dict, list)) for v in schema["enum"]):
            return False
        found_type = True

    if "const" in schema:
        if isinstance(schema["const"], (dict, list)):
            return False
        found_type = True

    for combiner in ("anyOf", "oneOf"):
        if combiner in schema:
            branches = schema[combiner]
            if not isinstance(branches, list) or not branches:
                return False
            if not all(_schema_is_non_container(branch) for branch in branches):
                return False
            found_type = True

    if "allOf" in schema:
        branches = schema["allOf"]
        if not isinstance(branches, list) or not branches:
            return False
        for branch in branches:
            if not isinstance(branch, dict) or any(
                kw in branch for kw in _CONTAINER_SCHEMA_KEYWORDS
            ):
                return False
            if "type" in branch and not _schema_is_non_container(
                {"type": branch["type"]}
            ):
                return False
        if any(_schema_is_non_container(branch) for branch in branches):
            found_type = True

    return found_type


def _non_container_keys(properties: dict[str, object] | None) -> frozenset[str]:
    if not properties:
        return frozenset()
    return frozenset(
        key for key, schema in properties.items() if _schema_is_non_container(schema)
    )


def _is_incomplete_json_prefix(text: str, err: json.JSONDecodeError) -> bool:
    """Return True if `raw_decode` failed only because `text` ended mid-JSON."""
    if err.pos >= len(text) or err.msg.startswith("Unterminated string"):
        return True
    tail = text[err.pos :]
    if err.msg.startswith("Invalid \\uXXXX"):
        return (
            len(tail) <= 4
            and tail.startswith("u")
            and all(c in _HEX_DIGITS for c in tail[1:])
        )
    return tail in _JSON_TRUNCATED_NUMBER_TAILS or any(
        kw.startswith(tail) for kw in _JSON_KEYWORDS
    )


def _find_value_end(
    text: str, value_start: int, partial: bool, skip_json_scan: bool = False
) -> int:
    """Find the closing `</arg_value>` for a value starting at `value_start`.

    For JSON object/array values, skip literal `</arg_value>` markers inside
    JSON strings by locating the end of the JSON container first. When
    `skip_json_scan` is True (e.g. the tool schema declares the parameter as a
    scalar/string), close at the first `</arg_value>` so adjacent string
    arguments that happen to form valid JSON together are never merged.
    """
    first_end = text.find(ARG_VALUE_END, value_start)
    if first_end < 0 or skip_json_scan:
        return first_end

    ws_end = value_start
    while ws_end < first_end and text[ws_end].isspace():
        ws_end += 1
    if ws_end >= first_end or text[ws_end] not in ("{", "["):
        return first_end

    try:
        _, json_end = _JSON_DECODER.raw_decode(text, ws_end)
    except json.JSONDecodeError as err:
        if partial and _is_incomplete_json_prefix(text, err):
            return -1
        return first_end

    if json_end <= first_end:
        return first_end
    return text.find(ARG_VALUE_END, json_end)


def _find_arg(text: str, pos: int) -> tuple[int, int, int] | None:
    """Locate the first argument whose key starts at or after `pos`.

    Returns the start and end of the key and the start of the value. The key
    runs to the first `</arg_key>` that is followed by `<arg_value>`. When
    the first `<arg_key>` has no such end, no later one has either, so each
    call scans the text once.
    """
    start = text.find(ARG_KEY_START, pos)
    if start < 0:
        return None
    key_start = start + len(ARG_KEY_START)
    key_end = text.find(ARG_KEY_END, key_start)
    while key_end >= 0:
        value_start = _VALUE_START_RE.match(text, key_end + len(ARG_KEY_END))
        if value_start is not None:
            return key_start, key_end, value_start.end()
        key_end = text.find(ARG_KEY_END, key_end + 1)
    return None


def _closed_args(
    text: str,
    pos: int,
    partial: bool = False,
    skip_json_keys: frozenset[str] = frozenset(),
) -> Iterator[tuple[int, str, str, int]]:
    """Yield `(start, key, value, end)` for each closed argument from `pos`."""
    while (arg := _find_arg(text, pos)) is not None:
        key_start, key_end, value_start = arg
        key = text[key_start:key_end]
        value_end = _find_value_end(
            text, value_start, partial, key.strip() in skip_json_keys
        )
        if value_end < 0:
            return
        pos = value_end + len(ARG_VALUE_END)
        yield (
            key_start - len(ARG_KEY_START),
            key,
            text[value_start:value_end],
            pos,
        )


class _ClosedArgs:
    """Closed key/value pairs of a raw argument text, reused by longer texts.

    Raw arguments only grow while a call streams, so a parse of a text that
    extends `text` resumes after its last closed value.
    """

    __slots__ = ("text", "params", "outside", "skip_json_keys")

    def __init__(self) -> None:
        self.text = ""  # raw text up to the end of the last closed value
        self.params: dict[str, object] = {}
        self.outside = ""  # text of ``self.text`` outside the closed pairs
        self.skip_json_keys: frozenset[str] = frozenset()


def _glm47_parse_args(
    raw_args: str,
    partial: bool,
    closed: _ClosedArgs | None = None,
    skip_json_keys: frozenset[str] = frozenset(),
) -> tuple[dict[str, object], str | None]:
    """Return the arguments and the key of the open trailing value, if any."""
    params: dict[str, object] = {}
    outside: list[str] = []
    pos = 0
    if (
        closed is not None
        and closed.skip_json_keys == skip_json_keys
        and raw_args.startswith(closed.text)
    ):
        params.update(closed.params)
        outside.append(closed.outside)
        pos = len(closed.text)
    start = pos

    for arg_start, key, value, end in _closed_args(
        raw_args, pos, partial, skip_json_keys
    ):
        outside.append(raw_args[pos:arg_start])
        params[key.strip()] = value
        pos = end

    if closed is not None and pos > start:
        closed.text = raw_args[:pos]
        closed.params = dict(params)
        closed.outside = "".join(outside)
        closed.skip_json_keys = skip_json_keys

    open_key = None
    if partial:
        remaining = "".join(outside) + raw_args[pos:]
        arg = _find_arg(remaining, 0)
        if arg is not None:
            key_start, key_end, value_start = arg
            key = remaining[key_start:key_end].strip()
            if key:
                open_value = remaining[value_start:]
                pending_end = open_value.find(ARG_VALUE_END)
                if pending_end >= 0:
                    params[key] = open_value[:pending_end]
                else:
                    params[key] = open_value
                    open_key = key

    return params, open_key


def _glm47_arg_converter(
    raw_args: str,
    partial: bool,
    closed: _ClosedArgs | None = None,
    skip_json_keys: frozenset[str] = frozenset(),
) -> str:
    return json.dumps(
        _glm47_parse_args(raw_args, partial, closed, skip_json_keys)[0],
        ensure_ascii=False,
    )


def _glm47_arg_value_extender(
    raw_args: str,
    closed: _ClosedArgs | None = None,
    skip_json_keys: frozenset[str] = frozenset(),
) -> ArgValueExtender | None:
    # The open value runs to the end of raw_args and is the last JSON value,
    # so a delta appends its JSON-escaped text unless it closes the value.
    params, open_key = _glm47_parse_args(
        raw_args, partial=True, closed=closed, skip_json_keys=skip_json_keys
    )
    if open_key is None or next(reversed(params)) != open_key:
        return None

    keep = len(ARG_VALUE_END) - 1
    tail = raw_args[-keep:]

    def extend(delta: str) -> str | None:
        nonlocal tail
        text = tail + delta
        if ARG_VALUE_END in text:
            return None
        tail = text[-keep:]
        return json.dumps(delta, ensure_ascii=False)[1:-1]

    return extend


def _glm53_always_thinks(tokenizer: TokenizerLike) -> bool:
    # GLM-5.3 keeps the GLM-4.x prompt and tool-call format but replaces the
    # enable_thinking toggle with an always-on "Reasoning Effort:" header, so
    # its generation prompt always opens <think> and the model output carries
    # no opening tag.
    template = getattr(tokenizer, "chat_template", None)
    return (
        isinstance(template, str)
        and "[gMASK]<sop>" in template
        and "Reasoning Effort:" in template
        and "enable_thinking" not in template
        and "<tool_call>" in template
        and "<arg_key>" in template
        and "<arg_value>" in template
    )


@functools.cache
def glm47_moe_config(thinking: bool = True) -> ParserEngineConfig:
    arg_tag_transitions = {
        (ParserState.TOOL_ARGS, terminal): Transition(
            ParserState.TOOL_ARGS,
            (EventType.ARG_VALUE_CHUNK,),
        )
        for terminal in (
            "ARG_KEY_START",
            "ARG_KEY_END",
            "ARG_VALUE_START",
            "ARG_VALUE_END",
        )
    }

    reasoning_terminals = (
        {
            "THINK_START": THINK_START,
            "THINK_END": THINK_END,
        }
        if thinking
        else {}
    )
    reasoning_token_id_terminals = (
        {
            "THINK_START": THINK_START,
            "THINK_END": THINK_END,
        }
        if thinking
        else {}
    )
    reasoning_transitions = (
        {
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING,
                (EventType.REASONING_START,),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "THINK_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
        }
        if thinking
        else {}
    )

    return ParserEngineConfig(
        name="glm47_moe",
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
        terminals={
            **reasoning_terminals,
            "TOOL_START": TOOL_CALL_START,
            "TOOL_END": TOOL_CALL_END,
            "ARG_KEY_START": ARG_KEY_START,
            "ARG_KEY_END": ARG_KEY_END,
            "ARG_VALUE_START": ARG_VALUE_START,
            "ARG_VALUE_END": ARG_VALUE_END,
        },
        token_id_terminals={
            **reasoning_token_id_terminals,
            "TOOL_START": TOOL_CALL_START,
            "TOOL_END": TOOL_CALL_END,
        },
        transitions={
            **reasoning_transitions,
            (ParserState.REASONING, "THINK_START"): Transition(
                ParserState.REASONING,
                (),
            ),
            (ParserState.REASONING, "TOOL_START"): Transition(
                ParserState.TOOL_NAME,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_NAME, "ARG_KEY_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.ARG_VALUE_CHUNK,),
            ),
            (ParserState.TOOL_NAME, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            **arg_tag_transitions,
        },
        turn_boundary_tokens=GLM_TURN_BOUNDARIES,
        arg_converter=_glm47_arg_converter,
        arg_structural_chars=frozenset(">"),
        arg_value_extender=_glm47_arg_value_extender,
        stream_arg_deltas=True,
        tool_args_json=False,
        validate_tool_names=True,
    )


class Glm47MoeParser(ParserEngine):
    """GLM-4.7 parser backed by the declarative parser engine."""

    _active_slot_idx: int | None = None
    _extract_slot_cursor: int | None = None

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
        thinking = chat_kwargs.get("thinking", None)
        enable_thinking = chat_kwargs.get("enable_thinking", None)
        if (thinking is False or enable_thinking is False) and _glm53_always_thinks(
            tokenizer
        ):
            logger.warning_once(
                "Ignoring enable_thinking/thinking: the GLM-5.3 chat template "
                "has no thinking switch, so reasoning is always on and "
                "disabling extraction would leak it into the content."
            )
            thinking = None
            enable_thinking = None
        self.thinking_enabled = (
            True
            if thinking is None and enable_thinking is None
            else bool(thinking) or bool(enable_thinking)
        )
        kwargs.setdefault(
            "parser_engine_config",
            glm47_moe_config(thinking=self.thinking_enabled),
        )
        super().__init__(tokenizer, tools, **kwargs)
        self._init_arg_parsing()

    def _init_arg_parsing(self) -> None:
        self._active_slot_idx = None
        self._extract_slot_cursor = None
        # Each streaming conversion resumes after the last closed pair.
        if self._arg_converter is _glm47_arg_converter:
            self._closed_args = _ClosedArgs()
            self._arg_converter = self._convert_args
            self._arg_value_extender = self._extend_arg_value

    def _skip_json_keys_for_args(self, raw_args: str) -> frozenset[str]:
        if not self._tools:
            return frozenset()
        func_name = ""
        if self._active_slot_idx is not None and 0 <= self._active_slot_idx < len(
            self._tool_slots
        ):
            func_name = self._tool_slots[self._active_slot_idx].name.strip()
        elif self._extract_slot_cursor is not None:
            for i in range(self._extract_slot_cursor, len(self._tool_slots)):
                slot = self._tool_slots[i]
                if slot.args == raw_args:
                    self._extract_slot_cursor = i + 1
                    func_name = slot.name.strip()
                    break
        else:
            func_name = next(
                (
                    slot.name.strip()
                    for slot in reversed(self._tool_slots)
                    if slot.args == raw_args
                ),
                "",
            )
        if not func_name:
            return frozenset()
        return _non_container_keys(find_tool_properties(self._tools, func_name))

    def _convert_args(self, raw_args: str, partial: bool) -> str:
        return _glm47_arg_converter(
            raw_args,
            partial,
            closed=self._closed_args,
            skip_json_keys=self._skip_json_keys_for_args(raw_args),
        )

    def _extend_arg_value(self, raw_args: str) -> ArgValueExtender | None:
        return _glm47_arg_value_extender(
            raw_args,
            closed=self._closed_args,
            skip_json_keys=self._skip_json_keys_for_args(raw_args),
        )

    def _compute_arg_delta(self, idx: int, raw_delta: str) -> str | None:
        prev = self._active_slot_idx
        self._active_slot_idx = idx
        try:
            return super()._compute_arg_delta(idx, raw_delta)
        finally:
            self._active_slot_idx = prev

    def _flush_arg_converter(self, idx: int) -> str | None:
        prev = self._active_slot_idx
        self._active_slot_idx = idx
        try:
            return super()._flush_arg_converter(idx)
        finally:
            self._active_slot_idx = prev

    def _build_extracted_result(self, *deltas):
        prev = self._extract_slot_cursor
        self._extract_slot_cursor = 0
        try:
            return super()._build_extracted_result(*deltas)
        finally:
            self._extract_slot_cursor = prev

    def _emit_name_delta(self, idx: int, deltas, name: str | None) -> None:
        if name is not None:
            name = name.strip()
        super()._emit_name_delta(idx, deltas, name)

    def _handle_tool_end(self, event, deltas) -> None:
        idx = event.tool_index
        if 0 <= idx < len(self._tool_slots):
            self._tool_slots[idx].name = self._tool_slots[idx].name.strip()
        super()._handle_tool_end(event, deltas)

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        if not self.thinking_enabled:
            return None, model_output
        return super().extract_reasoning(model_output, request)
