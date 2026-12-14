"""Tests for live-search intent routing and result normalization."""

from __future__ import annotations

import pytest

from web_search import _safe_result, needs_live_search, search_web


@pytest.mark.parametrize(
    "question",
    [
        "who is cm of tamilnadu",
        "who is the chief minister of tamilnadu",
        "Who is the CM of Tamil Nadu now?",
        "latest AI news",
        "current CEO of Google",
        "what is the weather today",
    ],
)
def test_current_or_time_sensitive_questions_require_live_search(question: str) -> None:
    assert needs_live_search(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "explain neural networks",
        "what is photosynthesis",
        "explain how a transformer works",
        "summarize this document",
    ],
)
def test_stable_knowledge_questions_do_not_require_live_search(question: str) -> None:
    assert needs_live_search(question) is False


def test_empty_question_does_not_require_live_search() -> None:
    assert needs_live_search("   ") is False


def test_safe_result_accepts_http_source_and_normalizes_fields() -> None:
    result = _safe_result(
        {
            "title": "Example source",
            "href": "https://example.com/news",
            "body": "Current information from the source.",
            "date": "2026-12-14",
        }
    )
    assert result is not None
    assert result["title"] == "Example source"
    assert result["url"] == "https://example.com/news"
    assert result["content"] == "Current information from the source."
    assert result["published_date"] == "2026-12-14"


def test_safe_result_rejects_non_http_urls() -> None:
    assert _safe_result({"title": "Bad", "url": "javascript:alert(1)", "body": "x"}) is None


def test_search_web_uses_provider_and_returns_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    import web_search

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    expected = [{
        "title": "Live result",
        "url": "https://example.com/live",
        "content": "Fresh result content",
        "published_date": "2026-12-14",
        "source": "example.com",
    }]
    monkeypatch.setattr(web_search, "_search_ddgs", lambda query, max_results: expected)

    assert search_web("who is the CM of Tamil Nadu") == expected
