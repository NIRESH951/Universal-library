"""Live web search for ATLAS with India-aware and current-office-holder routing.

Search results are treated as untrusted evidence. Current office-holder questions
receive query expansion, India-region search, a recent-news cross-check, and a
relevance check so unrelated/stale snippets are not sent to the answer model.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


class LiveSearchError(RuntimeError):
    """Raised when live search cannot provide usable, relevant sources."""


_LIVE_TIME_TERMS = (
    "today", "tonight", "tomorrow", "yesterday", "right now", "currently",
    "current", "now", "latest", "recent", "breaking", "news", "weather",
    "forecast", "temperature", "price", "pricing", "stock", "share price",
    "exchange rate", "interest rate", "this week", "this month", "this year",
    "as of today", "as of now", "at present", "currently serving", "incumbent",
)

_OFFICE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("chief minister", re.compile(r"\b(?:cm|chief\s+minister)\b", re.I)),
    ("prime minister", re.compile(r"\b(?:pm|prime\s+minister)\b", re.I)),
    ("president", re.compile(r"\bpresident\b", re.I)),
    ("governor", re.compile(r"\bgovernor\b", re.I)),
    ("chief executive officer", re.compile(r"\b(?:ceo|chief\s+executive\s+officer)\b", re.I)),
    ("mayor", re.compile(r"\bmayor\b", re.I)),
    ("chief justice", re.compile(r"\bchief\s+justice\b", re.I)),
    ("leader of opposition", re.compile(r"\bleader\s+of\s+(?:the\s+)?opposition\b", re.I)),
)

_OFFICIAL_SUFFIXES = (
    ".gov.in", ".nic.in", ".gov", ".gov.uk", ".gov.au", ".govt.nz",
    ".gob.mx", ".go.jp", ".go.kr",
)


def current_date_label() -> str:
    """Return the current date in the app's primary (India) timezone."""
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %Z")


def _current_year() -> int:
    return datetime.now(ZoneInfo("Asia/Kolkata")).year


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def _office_context(question: str) -> tuple[str, str] | None:
    """Extract a current office and its likely subject/location from a question."""
    text = " ".join((question or "").split())
    if not text:
        return None

    office = next((name for name, pattern in _OFFICE_PATTERNS if pattern.search(text)), None)
    if not office:
        return None

    # Keep the subject after of/in/for and remove temporal/question punctuation.
    match = re.search(r"\b(?:of|in|for)\s+(.+)$", text, flags=re.I)
    subject = ""
    if match:
        subject = match.group(1)
        subject = re.split(
            r"\b(?:now|today|currently|at present|as of|right now|please)\b|[?.!,;]",
            subject,
            maxsplit=1,
            flags=re.I,
        )[0].strip(" \t\r\n?!.:,;")
        # Remove leading question fillers if a malformed phrase was captured.
        subject = re.sub(r"^(?:the\s+)?", "", subject, flags=re.I).strip()
    return office, subject


def needs_live_search(question: str) -> bool:
    """Return True for time-sensitive facts and questions about current office holders."""
    text = " ".join((question or "").lower().split())
    if not text:
        return False

    if any(term in text for term in _LIVE_TIME_TERMS):
        return True

    if str(_current_year()) in text or str(_current_year() + 1) in text:
        return True

    office = _office_context(text)
    if office:
        asks_who = any(
            phrase in text
            for phrase in ("who is", "who's", "who was appointed", "who currently", "name of")
        )
        if asks_who or office[1]:
            return True

    return False


def _build_search_queries(question: str) -> tuple[list[str], tuple[str, str] | None]:
    """Expand a current-office question into direct and official-source queries."""
    year = _current_year()
    office = _office_context(question)
    if office:
        role, subject = office
        subject_part = f" of {subject}" if subject else ""
        authority_hint = (
            "official government source" if role in {
                "chief minister", "prime minister", "president", "governor",
                "mayor", "chief justice", "leader of opposition",
            } else "official organization source"
        )
        primary = f"current {role}{subject_part} {authority_hint} as of {year}"
        queries = [primary]
        if subject:
            if role in {"chief minister", "prime minister", "president", "governor", "mayor", "chief justice", "leader of opposition"}:
                queries.append(f'site:gov.in OR site:nic.in "{subject}" "{role}" {year}')
            else:
                queries.append(f'"{subject}" "{role}" official leadership page {year}')
        # A recent-news query is separately sent to the provider's news endpoint.
        return queries, office

    # Date-stamp broad current-affairs queries to reduce stale search-engine matches.
    text = " ".join((question or "").split())
    if any(term in text.lower() for term in _LIVE_TIME_TERMS):
        return [f"{text} as of {current_date_label()}"], None
    return [text], None


def _safe_result(raw: dict[str, Any]) -> dict[str, str] | None:
    """Normalize a provider result and reject non-web URLs."""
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
        "content": content[:7000],
        "published_date": str(published).strip()[:100] if published else "",
        "source": str(source).strip()[:200],
    }


def _is_news_query(query: str) -> bool:
    text = query.lower()
    return any(term in text for term in ("news", "headlines", "breaking", "latest updates"))


def _search_tavily(query: str, max_results: int, *, current_office: bool = False) -> list[dict[str, str]]:
    """Use Tavily with live page fetching; apply a date window to news searches."""
    api_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if not api_key:
        return []

    news_mode = _is_news_query(query)
    payload: dict[str, Any] = {
        "query": query,
        "topic": "news" if news_mode else "general",
        "search_depth": "advanced" if current_office else "basic",
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": "text",
        "max_age_hours": 0,
        "country": "india",
    }
    # Current office-holders can be confirmed on evergreen official pages, so do not
    # impose a publication-date filter on that query. A news query is date-bounded.
    if _is_news_query(query):
        payload["time_range"] = "month"
        payload["filter_by_published_date"] = True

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
        with urlopen(request, timeout=35) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise LiveSearchError(f"Tavily search returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        raise LiveSearchError("Could not connect to the Tavily live-search service.") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise LiveSearchError("Tavily returned an unreadable search response.") from exc

    results = [_safe_result(item) for item in result.get("results", []) if isinstance(item, dict)]
    return [item for item in results if item][:max_results]


def _search_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
    """Search the web using DDGS with India-focused search-region settings."""
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise LiveSearchError(
            "The DDGS search package is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    region = (os.getenv("DDGS_REGION") or "in-en").strip() or "in-en"
    try:
        with DDGS(timeout=20) as search_client:
            raw_results = search_client.text(
                query,
                region=region,
                safesearch="moderate",
                max_results=max_results,
                backend="auto",
            )
    except Exception as exc:
        raise LiveSearchError(
            f"The live web text-search provider is unavailable ({type(exc).__name__}). "
            "Try again or configure TAVILY_API_KEY."
        ) from exc

    results = [_safe_result(item) for item in (raw_results or []) if isinstance(item, dict)]
    return [item for item in results if item][:max_results]


def _search_ddgs_news(query: str, max_results: int) -> list[dict[str, str]]:
    """Search recent news (last month) as a cross-check for office-holder changes."""
    try:
        from ddgs import DDGS
    except ImportError:
        return []

    region = (os.getenv("DDGS_REGION") or "in-en").strip() or "in-en"
    try:
        with DDGS(timeout=20) as search_client:
            raw_results = search_client.news(
                query,
                region=region,
                safesearch="moderate",
                timelimit="m",
                max_results=max_results,
                backend="auto",
            )
    except Exception:
        # News is a cross-check; the main text search may still be sufficient.
        return []

    results = [_safe_result(item) for item in (raw_results or []) if isinstance(item, dict)]
    return [item for item in results if item][:max_results]


def _is_official_source(hit: dict[str, str]) -> bool:
    host = (urlparse(hit.get("url", "")).hostname or "").lower().rstrip(".")
    return any(host == suffix.lstrip(".") or host.endswith(suffix) for suffix in _OFFICIAL_SUFFIXES)


def _office_result_matches(hit: dict[str, str], office: tuple[str, str]) -> bool:
    role, subject = office
    haystack = " ".join((hit.get("title", ""), hit.get("content", ""), hit.get("url", ""))).lower()
    if role == "chief minister":
        role_match = "chief minister" in haystack or re.search(r"\bcm\b", haystack) is not None
    elif role == "prime minister":
        role_match = "prime minister" in haystack or re.search(r"\bpm\b", haystack) is not None
    elif role == "chief executive officer":
        role_match = "chief executive officer" in haystack or re.search(r"\bceo\b", haystack) is not None
    else:
        role_match = role in haystack
    if not role_match:
        return False
    if not subject:
        return True

    normalized_subject = _normalize_text(subject)
    normalized_haystack = _normalize_text(haystack)
    if normalized_subject and normalized_subject in normalized_haystack:
        return True

    # Common geographic aliases used by official Indian websites.
    aliases = {
        "tamilnadu": ("tamilnadu", "tn.gov.in", "neva.gov.in"),
        "tamilnaduindia": ("tamilnadu", "tn.gov.in", "neva.gov.in"),
        "india": ("india", "pmindia.gov.in"),
    }
    return any(alias in normalized_haystack for alias in aliases.get(normalized_subject, ()))


def _is_authoritative_for_office(hit: dict[str, str], office: tuple[str, str]) -> bool:
    """Recognize government domains or the named organization's own domain."""
    if _is_official_source(hit):
        return True
    role, subject = office
    if role == "chief executive officer" and subject:
        host = (urlparse(hit.get("url", "")).hostname or "").lower()
        normalized_subject = _normalize_text(subject)
        return bool(normalized_subject and normalized_subject in _normalize_text(host))
    return False


def _dedupe_and_rank(
    results: list[dict[str, str]], office: tuple[str, str] | None = None
) -> list[dict[str, str]]:
    """Deduplicate URLs and place official/organization sources before others."""
    unique: dict[str, dict[str, str]] = {}
    for hit in results:
        key = hit.get("url", "").split("#", 1)[0].rstrip("/").lower()
        if key and key not in unique:
            unique[key] = hit
    values = list(unique.values())
    if office:
        values.sort(key=lambda hit: (
            not _is_authoritative_for_office(hit, office),
            not bool(hit.get("published_date")),
        ))
    else:
        values.sort(key=lambda hit: (not _is_official_source(hit), not bool(hit.get("published_date"))))
    return values


def search_web(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Fetch current, relevant web sources or raise instead of falling back to RAG."""
    cleaned_query = " ".join((query or "").split())
    if not cleaned_query:
        raise LiveSearchError("Please enter a question to search.")

    limit = max(1, min(int(max_results), 10))
    queries, office = _build_search_queries(cleaned_query)
    collected: list[dict[str, str]] = []
    errors: list[str] = []

    # Tavily is preferred when configured. For office-holder questions, verify that
    # at least one result actually mentions the office and subject before using it.
    if (os.getenv("TAVILY_API_KEY") or "").strip():
        try:
            tavily_results = _search_tavily(queries[0], max(limit, 8), current_office=bool(office))
            collected.extend(tavily_results)
            if office and not any(_office_result_matches(hit, office) for hit in collected):
                errors.append("Tavily results did not explicitly confirm the requested office and subject")
        except LiveSearchError as exc:
            errors.append(str(exc))

    # Always supplement with India-region DDGS for current office-holder queries,
    # and use it as the no-key provider for other live questions.
    if not collected or (
        office
        and not any(
            _office_result_matches(hit, office) and _is_authoritative_for_office(hit, office)
            for hit in collected
        )
    ):
        for search_query in queries:
            try:
                collected.extend(_search_ddgs(search_query, max(limit, 8)))
            except LiveSearchError as exc:
                errors.append(str(exc))

        if office:
            role, subject = office
            news_query = " ".join(part for part in (subject, role, str(_current_year()), "appointment OR current") if part)
            collected.extend(_search_ddgs_news(news_query, max(4, limit)))

    results = _dedupe_and_rank(collected, office)
    if office:
        relevant = [hit for hit in results if _office_result_matches(hit, office)]
        authoritative = [hit for hit in relevant if _is_authoritative_for_office(hit, office)]
        if not relevant:
            detail = "; ".join(errors) if errors else "Search returned results, but none confirmed the requested office and subject."
            raise LiveSearchError(
                "I couldn't verify the current office-holder from relevant live sources. "
                f"{detail} ATLAS will not guess from its training data or older documents."
            )
        # Do not send unrelated pages to the model; prefer an official source when found.
        results = authoritative + [hit for hit in relevant if hit not in authoritative]

    if not results:
        detail = "; ".join(errors) if errors else "No search results were returned."
        raise LiveSearchError(
            "I couldn't verify this question with live web sources. "
            f"{detail} ATLAS did not use older uploaded documents as a substitute."
        )

    return results[:limit]
