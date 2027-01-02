# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import io
from unittest.mock import MagicMock

import pybase64 as base64
import pytest
import torch

from tests.config_utils import create_test_model_config
from vllm.config import ModelConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.media import MEDIA_CONNECTOR_REGISTRY
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.chat_utils.chat_message import parse_chat_message_content_mm_part

MISTRAL_MODEL_ID = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"


@pytest.fixture(scope="function")
def mistral_model_config():
    return ModelConfig(
        MISTRAL_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={
            "image": 2,
        },
    )


def test_parse_chat_messages_empty_system(
    mistral_model_config,
):
    # Test string format
    conversation, _, _ = parse_chat_messages(
        [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Who are you?"}],
            },
        ],
        mistral_model_config,
        content_format="string",
    )
    assert conversation == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Who are you?"},
    ]

    # Test openai format
    conversation, _, _ = parse_chat_messages(
        [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Who are you?"}],
            },
        ],
        mistral_model_config,
        content_format="openai",
    )
    assert conversation == [
        {"role": "system", "content": [{"type": "text", "text": ""}]},
        {"role": "user", "content": [{"type": "text", "text": "Who are you?"}]},
    ]


@pytest.mark.asyncio
async def test_text_only_chat_does_not_initialize_media_connector(
    mistral_model_config,
    monkeypatch,
):
    load_connector = MagicMock()
    monkeypatch.setattr(MEDIA_CONNECTOR_REGISTRY, "load", load_connector)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "Who are you?"}
    ]

    parse_chat_messages(
        messages,
        mistral_model_config,
        content_format="string",
    )
    await parse_chat_messages_async(
        messages,
        mistral_model_config,
        content_format="string",
    )

    load_connector.assert_not_called()


def test_parse_chat_messages_include_thinking_chunk(mistral_model_config):
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are a helpful assistant."},
                {
                    "type": "thinking",
                    "closed": True,
                    "thinking": "Only return the answer when you are confident.",
                },
            ],
        },
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me think about it."},
                {"type": "thinking", "closed": True, "thinking": "2+2 = 4"},
                {
                    "type": "text",
                    "text": "The answer is 4.",
                },
            ],
        },
    ]

    conversation_with_thinking, _, _ = parse_chat_messages(
        messages,
        mistral_model_config,
        content_format="openai",
    )

    expected_conversation = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are a helpful assistant."},
                {
                    "type": "text",
                    "text": "Only return the answer when you are confident.",
                },
            ],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": "What is 2+2?"}],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me think about it."},
                {"type": "text", "text": "2+2 = 4"},
                {"type": "text", "text": "The answer is 4."},
            ],
        },
    ]

    assert conversation_with_thinking == expected_conversation


@pytest.fixture(scope="module")
def offline_model_config():
    return create_test_model_config()


@pytest.mark.asyncio
@pytest.mark.parametrize("content_format", ["string", "openai"])
@pytest.mark.parametrize(
    ("part", "expected_string", "expected_openai"),
    [
        (
            {"type": "text", "text": "hello", "uuid": "u1"},
            "hello",
            [{"type": "text", "text": "hello"}],
        ),
        (
            {"type": "input_text", "text": "hello", "uuid": "u1"},
            "hello",
            [{"type": "text", "text": "hello"}],
        ),
        (
            {"type": "output_text", "text": "hello", "uuid": "u1"},
            "hello",
            [{"type": "text", "text": "hello"}],
        ),
        (
            {"type": "refusal", "refusal": "declined", "uuid": "u1"},
            "declined",
            [{"type": "text", "text": "declined"}],
        ),
        (
            {"type": "thinking", "thinking": "step 1", "uuid": "u1"},
            "step 1",
            [{"type": "text", "text": "step 1"}],
        ),
        (
            {"type": "tool_reference", "name": "get_weather", "uuid": "u1"},
            "get_weather",
            [{"type": "tool_reference", "name": "get_weather"}],
        ),
    ],
)
async def test_parse_chat_messages_non_media_parts_with_uuid(
    offline_model_config, part, expected_string, expected_openai, content_format
):
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": [part]}]
    expected_content = (
        expected_string if content_format == "string" else expected_openai
    )

    for conv, mm_data, mm_uuids in (
        parse_chat_messages(
            messages, offline_model_config, content_format=content_format
        ),
        await parse_chat_messages_async(
            messages, offline_model_config, content_format=content_format
        ),
    ):
        assert conv == [{"role": "user", "content": expected_content}]
        assert mm_data is None
        assert mm_uuids is None


def test_parse_chat_messages_prompt_embeds_with_uuid():
    model_config = create_test_model_config(enable_prompt_embeds=True)
    assert isinstance(model_config.dtype, torch.dtype)
    tensor = torch.zeros((2, model_config.get_hidden_size()), dtype=model_config.dtype)
    buf = io.BytesIO()
    torch.save(tensor, buf)
    payload = base64.b64encode(buf.getvalue()).decode("utf-8")

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": [{"type": "prompt_embeds", "data": payload, "uuid": "u1"}],
        }
    ]
    _, mm_data, mm_uuids = parse_chat_messages(
        messages, model_config, content_format="openai"
    )
    assert mm_data is not None
    prompt_embeds = mm_data["prompt_embeds"]
    assert isinstance(prompt_embeds, list)
    assert torch.equal(prompt_embeds[0], tensor)
    assert mm_uuids == {}


@pytest.mark.parametrize(
    ("part", "error_pattern"),
    [
        ({"type": "unknown_part", "uuid": "u1"}, "Unsupported chat content part type"),
        ({"type": 123, "uuid": "u1"}, "Invalid 'type' field"),
        ({"text": "hello", "uuid": "u1"}, "Missing 'type' field"),
    ],
)
def test_parse_chat_messages_type_errors_with_uuid(
    offline_model_config, part, error_pattern
):
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": [part]}]
    with pytest.raises(VLLMValidationError, match=error_pattern):
        parse_chat_messages(messages, offline_model_config, content_format="string")


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        ({"type": "image_url", "image_url": None, "uuid": "u1"}, ("image_url", None)),
        ({"type": "image_url", "image_url": {}, "uuid": "u1"}, ("image_url", None)),
        (
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/a.png"},
                "uuid": "u1",
            },
            ("image_url", "https://example.com/a.png"),
        ),
        (
            {"type": "input_image", "image_url": None, "uuid": "u1"},
            ("image_url", None),
        ),
        ({"type": "audio_url", "audio_url": None, "uuid": "u1"}, ("audio_url", None)),
        ({"type": "video_url", "video_url": {}, "uuid": "u1"}, ("video_url", None)),
        (
            {"type": "image_embeds", "image_embeds": None, "uuid": "u1"},
            ("image_embeds", None),
        ),
        (
            {
                "type": "video_embeds",
                "video_embeds": None,
                "audio_embeds": None,
                "uuid": "u1",
            },
            ("video_embeds", None),
        ),
        (
            {
                "type": "input_audio",
                "input_audio": {"data": "", "format": "wav"},
                "uuid": "u1",
            },
            ("input_audio", {"data": "", "format": "wav"}),
        ),
        ({"image_url": None, "uuid": "u1"}, ("image_url", None)),
    ],
)
def test_parse_chat_message_content_mm_part_media_with_uuid(part, expected):
    assert parse_chat_message_content_mm_part(part) == expected
