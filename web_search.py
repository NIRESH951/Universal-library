"""Live web-search routing for ATLAS.

Uses Tavily when TAVILY_API_KEY is configured; otherwise uses DDGS metasearch.
Search results are treated as untrusted reference data by the answer-generation prompt.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class LiveSearchError(RuntimeError):
    """Raised when a live-search request cannot return usable results."""


_LIVE_TIME_TERMS = (
    "today", "tonight", "tomorrow", "yesterday", "right now", "currently",
    "current", "now", "latest", "recent", "breaking", "news", "weather",
    "forecast", "temperature", "price", "pricing", "stock", "share price",
    "exchange rate", "interest rate", "this week", "this month", "this year",
    "as of today", "as of now", "at present", "currently serving", "incumbent",
)

_CURRENT_OFFICE_TERMS = (
    "cm", "chief minister", "prime minister", "president", "ceo", "governor",
    "mayor", "chief minister", "minister", "chief justice", "chairman",
    "chairperson", "leader of opposition", "leader of the opposition",
)


def needs_live_search(question: str) -> bool:
    """Return True for time-sensitive questions and questions about current office holders."""
    text = " ".join((question or "").lower().split())
    if not text:
        return False

    if any(term in text for term in _LIVE_TIME_TERMS):
        return True
    current_year = datetime.now(timezone.utc).year
    if str(current_year) in text or str(current_year + 1) in text:
        return True

    words = set(re.findall(r"[a-z0-9]+", text))
    asks_who = any(phrase in text for phrase in ("who is", "who's", "who was appointed", "who currently"))
    has_office = any(term in text for term in _CURRENT_OFFICE_TERMS)

    # Current office-holder questions must search even when the user omits "current" or "now".
    if asks_who and has_office:
        return True

    # Also catch shorthand queries such as "CM of Tamil Nadu".
    if "cm" in words and ("of" in words or "tamilnadu" in text or "tamil nadu" in text):
        return True
    if "chief" in words and "minister" in words and ("of" in words or "who" in words):
        return True
    if ("ceo" in words or "president" in words or "governor" in words) and "of" in words:
        return True

    return False


def _safe_result(raw: dict[str, Any]) -> dict[str, str] | None:
    """Normalize one provider result and reject non-web URLs."""
    url = str(raw.get("url") or raw.get("href") or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    title = str(raw.get("title") or "Untitled source").strip()
    content = str(
        raw.get("content") or raw.get("body") or raw.get("snippet") or raw.get("description") or ""
    ).strip()
    published = (
        raw.get("published_date") or raw.get("publishedDate") or raw.get("date")
        or raw.get("published") or raw.get("pubDate") or ""
    )
    source = raw.get("source") or parsed.netloc
    if not content:
        content = "No searchable excerpt was provided by the search provider."

    return {
        "title": title[:300],
        "url": url,
        "content": content[:5000],
        "published_date": str(published).strip()[:100] if published else "",
        "source": str(source).strip()[:200],
    }


def _search_tavily(query: str, max_results: int) -> list[dict[str, str]]:
    """Use Tavily's Search API when the user configures a key."""
    api_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if not api_key:
        return []

    payload = {
        "query": query,
        "topic": "news" if _is_news_query(query) else "general",
        "search_depth": "basic",
        "max_results": max_results,
        "include_answer": False,
        "include_published_date": True,
        "max_age_hours": 0,
        "country": "india",
    }
    request = Request(
        "https://api.tavily.com/search",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        # Do not expose the request headers or configured API key in the UI.
        raise LiveSearchError(f"Tavily search returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        raise LiveSearchError("Could not connect to the Tavily live-search service.") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise LiveSearchError("Tavily returned an unreadable search response.") from exc

    results = [_safe_result(item) for item in result.get("results", []) if isinstance(item, dict)]
    return [item for item in results if item][:max_results]


def _is_news_query(query: str) -> bool:
    text = query.lower()
    return any(term in text for term in ("news", "headlines", "breaking", "latest updates"))


def _search_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
    """Use DDGS metasearch as the no-API-key search provider."""
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise LiveSearchError(
            "The DDGS search package is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    try:
        with DDGS(timeout=15) as search_client:
            if _is_news_query(query):
                raw_results = search_client.news(query, max_results=max_results)
            else:
                raw_results = search_client.text(query, max_results=max_results)
    except Exception as exc:
        raise LiveSearchError(
            f"The live web search provider is unavailable ({type(exc).__name__}). Try again or configure TAVILY_API_KEY."
        ) from exc

    results = [_safe_result(item) for item in (raw_results or []) if isinstance(item, dict)]
    return [item for item in results if item][:max_results]


def search_web(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Search the live web and return normalized, linkable sources.

    Tavily is preferred when configured. DDGS is the no-key fallback. The function
    never substitutes the local document index for failed live search.
    """
    cleaned_query = " ".join((query or "").split())
    if not cleaned_query:
        raise LiveSearchError("Please enter a question to search.")

    limit = max(1, min(int(max_results), 10))
    errors: list[str] = []

    if (os.getenv("TAVILY_API_KEY") or "").strip():
        try:
            results = _search_tavily(cleaned_query, limit)
            if results:
                return results
            errors.append("Tavily returned no usable sources")
        except LiveSearchError as exc:
            errors.append(str(exc))

    try:
        results = _search_ddgs(cleaned_query, limit)
        if results:
            return results
        errors.append("DDGS returned no usable sources")
    except LiveSearchError as exc:
        errors.append(str(exc))

    detail = "; ".join(errors) if errors else "No search results were returned."
    raise LiveSearchError(
        f"I couldn't verify this question with live web sources. {detail} "
        "ATLAS did not use older uploaded documents as a substitute."
    )
