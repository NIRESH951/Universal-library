"""Unit tests for config.py and mocked GroqChatClient."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from groq import APIConnectionError, AuthenticationError, RateLimitError

from config import (
    ConfigValidationError,
    get_model_context_limit,
    is_api_key_configured,
    validate_settings,
)
from groq_client import GroqChatClient, GroqClientError


def test_validate_settings_valid() -> None:
    settings = validate_settings(
        model="openai/gpt-oss-120b",
        context_window=8192,
        max_response_tokens=1024,
        temperature=0.7,
        system_prompt="  You are helpful.  ",
        safety_margin=256,
    )
    assert settings.model == "openai/gpt-oss-120b"
    assert settings.system_prompt == "You are helpful."
    assert settings.temperature == 0.7


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "   ", "context_window": 8192, "max_response_tokens": 512, "temperature": 0.7},
        {"model": "gemma2-9b-it", "context_window": 128, "max_response_tokens": 64, "temperature": 0.7},
        {"model": "gemma2-9b-it", "context_window": 8192, "max_response_tokens": 0, "temperature": 0.7},
        {"model": "gemma2-9b-it", "context_window": 8192, "max_response_tokens": 9000, "temperature": 0.7},
        {"model": "gemma2-9b-it", "context_window": 1024, "max_response_tokens": 900, "temperature": 0.7, "safety_margin": 200},
        {"model": "gemma2-9b-it", "context_window": 8192, "max_response_tokens": 512, "temperature": 2.5},
        {"model": "gemma2-9b-it", "context_window": 8192, "max_response_tokens": 512, "temperature": -0.1},
    ],
)
def test_validate_settings_invalid(kwargs: dict) -> None:
    with pytest.raises(ConfigValidationError):
        validate_settings(**kwargs)


def test_model_context_limits_differ() -> None:
    assert get_model_context_limit("gemma2-9b-it") == 8192
    assert get_model_context_limit("mixtral-8x7b-32768") == 32768
    assert get_model_context_limit("openai/gpt-oss-120b") == 131072
    assert get_model_context_limit("gemma2-9b-it", override=4096) == 4096


def test_is_api_key_configured_rejects_placeholders() -> None:
    assert is_api_key_configured("") is False
    assert is_api_key_configured("your_groq_api_key_here") is False
    assert is_api_key_configured("dummy_groq_key_for_unit_test") is True


def test_groq_client_rejects_placeholder_key() -> None:
    with pytest.raises(GroqClientError, match="missing or still set to a placeholder"):
        GroqChatClient(api_key="your_groq_api_key_here")


def test_groq_client_streaming_with_mock() -> None:
    mock_sdk = MagicMock()
    chunk1 = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))])
    chunk2 = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world!"))])
    mock_sdk.chat.completions.create.return_value = iter([chunk1, chunk2])

    client = GroqChatClient(client=mock_sdk)
    output = "".join(
        client.stream_chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
            model="openai/gpt-oss-120b",
            max_tokens=128,
            temperature=0.5,
        )
    )
    assert output == "Hello world!"
    mock_sdk.chat.completions.create.assert_called_once()


def test_groq_client_handles_auth_rate_limit_and_network_errors() -> None:
    mock_sdk = MagicMock()
    client = GroqChatClient(client=mock_sdk)

    fake_response = MagicMock()
    fake_response.status_code = 401
    mock_sdk.chat.completions.create.side_effect = AuthenticationError(
        message="Invalid key dummy_groq_key_for_unit_test",
        response=fake_response,
        body=None,
    )
    with pytest.raises(GroqClientError) as auth_exc:
        list(client.stream_chat_completion([], "openai/gpt-oss-120b", 64, 0.5))
    assert "dummy_groq_key_for_unit_test" not in str(auth_exc.value)
    assert "authentication failed" in str(auth_exc.value).lower()

    fake_rate_resp = MagicMock()
    fake_rate_resp.status_code = 429
    mock_sdk.chat.completions.create.side_effect = RateLimitError(
        message="Rate limit",
        response=fake_rate_resp,
        body=None,
    )
    with pytest.raises(GroqClientError, match="rate limit"):
        list(client.stream_chat_completion([], "openai/gpt-oss-120b", 64, 0.5))

    mock_sdk.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())
    with pytest.raises(GroqClientError, match="connect"):
        list(client.stream_chat_completion([], "openai/gpt-oss-120b", 64, 0.5))

