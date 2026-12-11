"""Application configuration, model metadata, and settings validation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DOTENV_PATH = PROJECT_ROOT / ".env"


class ConfigValidationError(ValueError):
    """Raised when user or environment configuration is invalid."""


@dataclass(frozen=True)
class GroqModelInfo:
    """Metadata describing a Groq-hosted LLM and its context limits."""

    model_id: str
    display_name: str
    context_window: int
    max_output_tokens: int


DEFAULT_MODEL_ID = "openai/gpt-oss-120b"
DEFAULT_UNKNOWN_CONTEXT_WINDOW = 8192
DEFAULT_UNKNOWN_MAX_OUTPUT = 2048
DEFAULT_SAFETY_MARGIN = 256
DEFAULT_MAX_RESPONSE_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.7
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise AI assistant. "
    "Answer clearly based on the conversation context."
)

# Model metadata sourced from Groq's documented production & preview models.
# Users may also enter custom model IDs or override the context window manually.
MODEL_REGISTRY: Dict[str, GroqModelInfo] = {
    "openai/gpt-oss-120b": GroqModelInfo(
        model_id="openai/gpt-oss-120b",
        display_name="OpenAI GPT-OSS 120B",
        context_window=131072,
        max_output_tokens=65536,
    ),
    "llama-3.1-8b-instant": GroqModelInfo(
        model_id="llama-3.1-8b-instant",
        display_name="Llama 3.1 8B Instant",
        context_window=131072,
        max_output_tokens=131072,
    ),
    "meta-llama/llama-4-scout-17b-16e-instruct": GroqModelInfo(
        model_id="meta-llama/llama-4-scout-17b-16e-instruct",
        display_name="Llama 4 Scout 17B",
        context_window=131072,
        max_output_tokens=8192,
    ),
    "meta-llama/llama-4-maverick-17b-128e-instruct": GroqModelInfo(
        model_id="meta-llama/llama-4-maverick-17b-128e-instruct",
        display_name="Llama 4 Maverick 17B",
        context_window=131072,
        max_output_tokens=8192,
    ),
    "qwen/qwen3-32b": GroqModelInfo(
        model_id="qwen/qwen3-32b",
        display_name="Qwen 3 32B",
        context_window=131072,
        max_output_tokens=40960,
    ),
    "gemma2-9b-it": GroqModelInfo(
        model_id="gemma2-9b-it",
        display_name="Gemma 2 9B IT",
        context_window=8192,
        max_output_tokens=8192,
    ),
    "mixtral-8x7b-32768": GroqModelInfo(
        model_id="mixtral-8x7b-32768",
        display_name="Mixtral 8x7B 32K",
        context_window=32768,
        max_output_tokens=32768,
    ),
}


@dataclass(frozen=True)
class EnvConfig:
    """Environment configuration loaded from .env and OS environment."""

    api_key: str
    default_model: str
    default_max_response_tokens: int
    default_temperature: float
    default_safety_margin: int


@dataclass(frozen=True)
class ChatSettings:
    """Validated runtime settings for a chat request."""

    model: str
    context_window: int
    max_response_tokens: int
    safety_margin: int
    temperature: float
    system_prompt: str


def get_model_info(model_id: str) -> Optional[GroqModelInfo]:
    """Return metadata for a known Groq model, or None if custom/unknown."""
    return MODEL_REGISTRY.get(model_id.strip())


def get_model_context_limit(model_id: str, override: Optional[int] = None) -> int:
    """Return the context window limit for a model, honoring an explicit override."""
    if override is not None:
        return int(override)
    info = get_model_info(model_id)
    if info is not None:
        return info.context_window
    return DEFAULT_UNKNOWN_CONTEXT_WINDOW


def get_model_max_output(model_id: str) -> int:
    """Return the maximum supported output tokens for a model."""
    info = get_model_info(model_id)
    if info is not None:
        return info.max_output_tokens
    return DEFAULT_UNKNOWN_MAX_OUTPUT


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def load_env_config(dotenv_path: Optional[str] = None) -> EnvConfig:
    """Load environment variables from project-root .env without exposing secrets."""
    resolved_path = Path(dotenv_path) if dotenv_path is not None else DEFAULT_DOTENV_PATH
    if resolved_path.exists():
        load_dotenv(dotenv_path=resolved_path, override=True)
    else:
        load_dotenv(override=False)

    api_key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
    default_model = (os.getenv("GROQ_MODEL") or DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    max_tokens = _parse_int_env("GROQ_MAX_RESPONSE_TOKENS", DEFAULT_MAX_RESPONSE_TOKENS)
    temperature = _parse_float_env("GROQ_TEMPERATURE", DEFAULT_TEMPERATURE)
    safety_margin = _parse_int_env("GROQ_SAFETY_MARGIN", DEFAULT_SAFETY_MARGIN)

    return EnvConfig(
        api_key=api_key,
        default_model=default_model,
        default_max_response_tokens=max_tokens,
        default_temperature=temperature,
        default_safety_margin=safety_margin,
    )


def is_api_key_configured(api_key: Optional[str] = None) -> bool:
    """Check whether a non-placeholder GROQ_API_KEY is available."""
    key = api_key if api_key is not None else load_env_config().api_key
    cleaned = key.strip()
    if not cleaned:
        return False
    placeholders = {
        "your_groq_api_key_here",
        "your-api-key-here",
        "changeme",
        "replace_me",
    }
    return cleaned.lower() not in placeholders


def validate_settings(
    model: str,
    context_window: int,
    max_response_tokens: int,
    temperature: float,
    system_prompt: str = "",
    safety_margin: int = DEFAULT_SAFETY_MARGIN,
) -> ChatSettings:
    """Validate all chat and context-window settings before making an API request."""
    cleaned_model = (model or "").strip()
    if not cleaned_model:
        raise ConfigValidationError("Model name must be a non-empty string.")

    if isinstance(context_window, bool) or not isinstance(context_window, int):
        raise ConfigValidationError("Context window must be an integer.")
    if context_window < 256:
        raise ConfigValidationError("Context window must be at least 256 tokens.")

    if isinstance(max_response_tokens, bool) or not isinstance(max_response_tokens, int):
        raise ConfigValidationError("Max response tokens must be an integer.")
    if max_response_tokens < 1:
        raise ConfigValidationError("Max response tokens must be at least 1.")

    model_info = get_model_info(cleaned_model)
    if model_info is not None and max_response_tokens > model_info.max_output_tokens:
        raise ConfigValidationError(
            f"Max response tokens ({max_response_tokens}) exceeds the limit "
            f"for {model_info.model_id} ({model_info.max_output_tokens})."
        )

    if isinstance(safety_margin, bool) or not isinstance(safety_margin, int):
        raise ConfigValidationError("Safety margin must be an integer.")
    if safety_margin < 0:
        raise ConfigValidationError("Safety margin cannot be negative.")

    available_input = context_window - max_response_tokens - safety_margin
    if available_input <= 0:
        raise ConfigValidationError(
            "Available input budget must be positive: "
            f"context_window ({context_window}) - max_response_tokens ({max_response_tokens}) "
            f"- safety_margin ({safety_margin}) = {available_input}."
        )

    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ConfigValidationError("Temperature must be a number.")
    temp_float = float(temperature)
    if temp_float < 0.0 or temp_float > 2.0:
        raise ConfigValidationError("Temperature must be between 0.0 and 2.0.")

    if not isinstance(system_prompt, str):
        raise ConfigValidationError("System instructions must be text.")

    return ChatSettings(
        model=cleaned_model,
        context_window=context_window,
        max_response_tokens=max_response_tokens,
        safety_margin=safety_margin,
        temperature=temp_float,
        system_prompt=system_prompt.strip(),
    )
