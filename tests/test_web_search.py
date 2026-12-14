"""Tests for ATLAS live-search intent, freshness routing, and safe results."""

from __future__ import annotations

import pytest

import web_search
from web_search import (
    _build_search_queries,
    _office_context,
    _safe_result,
    needs_live_search,
    search_web,
    LiveSearchError,
)


@pytest.mark.parametrize(
    "question",
    [
        "who is cm of tamilnadu",
        "who is the chief minister of tamilnadu",
        "Who is the CM of Tamil Nadu now?",
        "who is the Prime Minister of India",
        "current CEO of Google",
        "latest AI news",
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


def test_current_office_question_is_expanded_with_year_and_official_search() -> None:
    queries, office = _build_search_queries("Who is CM of Tamil Nadu now?")
    assert office == ("chief minister", "Tamil Nadu")
    assert len(queries) == 2
    assert "2026" in queries[0]
    assert "official government" in queries[0]
    assert "site:gov.in" in queries[1]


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


def test_search_web_requires_relevant_source_for_current_office(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    expected = [{
        "title": "Council of Ministers | Tamil Nadu Government Portal",
        "url": "https://www.tn.gov.in/minister_list.php",
        "content": "Thiru C. Joseph Vijay — Honourable Chief Minister of Tamil Nadu.",
        "published_date": "",
        "source": "tn.gov.in",
    }]
    monkeypatch.setattr(web_search, "_search_ddgs", lambda query, max_results: expected)
    monkeypatch.setattr(web_search, "_search_ddgs_news", lambda query, max_results: [])

    results = search_web("Who is CM of Tamil Nadu now?")
    assert results
    assert results[0]["url"] == "https://www.tn.gov.in/minister_list.php"


def test_search_web_fails_closed_when_office_is_not_confirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    unrelated = [{
        "title": "Tamil Nadu politics overview",
        "url": "https://example.com/tamil-nadu-politics",
        "content": "Political parties and election history.",
        "published_date": "2025-01-01",
        "source": "example.com",
    }]
    monkeypatch.setattr(web_search, "_search_ddgs", lambda query, max_results: unrelated)
    monkeypatch.setattr(web_search, "_search_ddgs_news", lambda query, max_results: [])

    with pytest.raises(LiveSearchError, match="will not guess"):
        search_web("Who is CM of Tamil Nadu now?")
