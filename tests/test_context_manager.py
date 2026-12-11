"""Unit tests for context_manager.py."""

from __future__ import annotations

import pytest

from context_manager import ContextBudgetError, ContextManager, TokenEstimator


def test_token_estimator_fallback_and_labels() -> None:
    fallback = TokenEstimator(force_fallback=True)
    assert "estimated" in fallback.method_label.lower()
    assert fallback.count_text_tokens("") == 0
    assert fallback.count_text_tokens("abcd") == 1
    assert fallback.count_text_tokens("abcdefgh") == 2

    msg_tokens = fallback.count_message_tokens({"role": "user", "content": "Hello world!"})
    assert msg_tokens > 4


def test_context_budget_calculation_varies_by_model() -> None:
    cm_gemma = ContextManager(
        model="gemma2-9b-it",
        reserved_output_tokens=1024,
        safety_margin=256,
        estimator=TokenEstimator(force_fallback=True),
    )
    assert cm_gemma.model_context_limit == 8192
    assert cm_gemma.available_input_budget == 8192 - 1024 - 256

    cm_oss = ContextManager(
        model="openai/gpt-oss-120b",
        reserved_output_tokens=1024,
        safety_margin=256,
        estimator=TokenEstimator(force_fallback=True),
    )
    assert cm_oss.model_context_limit == 131072
    assert cm_oss.available_input_budget == 131072 - 1024 - 256


def test_manual_context_override() -> None:
    cm = ContextManager(
        model="openai/gpt-oss-120b",
        context_limit_override=2048,
        reserved_output_tokens=512,
        safety_margin=128,
        estimator=TokenEstimator(force_fallback=True),
    )
    assert cm.model_context_limit == 2048
    assert cm.available_input_budget == 2048 - 512 - 128


def test_removes_oldest_complete_turns_and_preserves_system_and_latest_user() -> None:
    estimator = TokenEstimator(force_fallback=True)
    # Budget: 400 - 100 - 50 = 250 input tokens
    cm = ContextManager(
        model="gemma2-9b-it",
        system_prompt="You are a helpful assistant.",
        reserved_output_tokens=100,
        safety_margin=50,
        context_limit_override=400,
        estimator=estimator,
    )

    # Add 2 turns (~80+ tokens each) so total exceeds 250 tokens
    cm.add_message("user", "Turn 1 question " + ("alpha " * 50))
    cm.add_message("assistant", "Turn 1 answer " + ("beta " * 50))
    cm.add_message("user", "Turn 2 question " + ("gamma " * 50))
    cm.add_message("assistant", "Turn 2 answer " + ("delta " * 50))

    result = cm.prepare_request("Latest user question?")

    # System prompt must be preserved at index 0
    assert result.messages[0]["role"] == "system"
    assert result.messages[0]["content"] == "You are a helpful assistant."

    # Latest user message must be preserved at the end
    assert result.messages[-1]["role"] == "user"
    assert result.messages[-1]["content"] == "Latest user question?"

    # Oldest turn(s) must have been removed
    assert result.removed_in_last_trim >= 2
    assert result.total_removed_messages >= 2
    assert result.warning is not None
    assert "removed" in result.warning.lower()

    # Never exceed available input budget
    assert result.estimated_input_tokens <= result.available_input_budget


def test_oversized_user_message_is_truncated_within_budget() -> None:
    estimator = TokenEstimator(force_fallback=True)
    # Budget: 300 - 100 - 50 = 150 input tokens
    cm = ContextManager(
        model="gemma2-9b-it",
        system_prompt="Be concise.",
        reserved_output_tokens=100,
        safety_margin=50,
        context_limit_override=300,
        estimator=estimator,
    )

    huge_prompt = "word " * 500  # ~625+ tokens
    result = cm.prepare_request(huge_prompt)

    assert result.messages[0]["role"] == "system"
    assert result.messages[-1]["role"] == "user"
    assert result.user_message_truncated is True
    assert result.estimated_input_tokens <= result.available_input_budget
    assert result.warning is not None
    assert "truncated" in result.warning.lower()


def test_raises_when_system_prompt_exceeds_budget() -> None:
    estimator = TokenEstimator(force_fallback=True)
    cm = ContextManager(
        model="gemma2-9b-it",
        system_prompt="long system prompt " * 100,
        reserved_output_tokens=100,
        safety_margin=50,
        context_limit_override=260,
        estimator=estimator,
    )

    with pytest.raises(ContextBudgetError):
        cm.prepare_request("Hello")
