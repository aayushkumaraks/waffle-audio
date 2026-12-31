"""DuckDuckGo Search integration for web query fallbacks and information retrieval."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from constants import DUCKDUCKGO_BACKEND, DUCKDUCKGO_TIMEOUT, is_benchmark_enabled

logger = logging.getLogger(__name__)


try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None


def clean_conversational_query(query: str) -> str:
    """Strip conversational filler, greetings, and stop question phrasing for search engines."""
    q = (query or "").strip()
    q = re.sub(r"\btool[\s_-]*calls?\b\s*,?\s*", "", q, flags=re.I)
    q = re.sub(
        r"^(hey|hello|hi|please|waffle|so|um|uh|can you|could you|would you)\b\s*",
        "",
        q,
        flags=re.I,
    )
    q = re.sub(
        r"^(check\s+(the\s+)?(web|internet|online)\s+(for\s+)?|search\s+(the\s+)?(web|internet|online)\s+(for\s+)?|find\s+(recent|latest)\s+(for\s+)?|look\s*up\s+(for\s+)?)",
        "",
        q,
        flags=re.I,
    )
    q = re.sub(
        r"^(who\s+is\s+(the\s+)?|what\s+is\s+(the\s+)?|where\s+is\s+(the\s+)?|when\s+was\s+(the\s+)?|tell\s+me\s+(about\s+)?|can\s+you\s+(check\s+|tell\s+me\s+)?|check\s+(the\s+)?|search\s+(for\s+)?)",
        "",
        q,
        flags=re.I,
    )
    q = re.sub(
        r"\b(right\s+now|at\s+this\s+moment|presently|currently|setting|today|please)\b",
        "",
        q,
        flags=re.I,
    )
    q = re.sub(r"[?!,;:]", "", q)
    q = re.sub(r"(?<!\d)\.|\.(?!\d)", "", q)
    return re.sub(r"\s+", " ", q).strip()


def is_news_query(query: str) -> bool:
    """Check if query is asking for news, headlines, or breaking updates."""
    return bool(re.search(r"\b(news|headline|headlines|breaking|updates?)\b", query, flags=re.I))


def _location_present(text: str, location: str) -> bool:
    """Return True if location (or its primary city token) already appears in text."""
    norm_text = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
    norm_loc = re.sub(r"[^a-z0-9]+", " ", (location or "").lower()).strip()
    if not norm_loc or norm_loc in norm_text:
        return True
    primary = re.sub(r"[^a-z0-9]+", " ", location.split(",")[0].lower()).strip()
    if len(primary) >= 3 and primary in norm_text:
        return True
    return False


class DuckDuckGoSearch:
    """Wrapper around DuckDuckGo search (via duckduckgo_search or ddgs) with spoken-friendly text formatting."""

    def __init__(
        self,
        max_results: int = 4,
        timeout: float = DUCKDUCKGO_TIMEOUT,
        backend: str = DUCKDUCKGO_BACKEND,
    ) -> None:
        self.max_results = max_results
        self.timeout = timeout
        self.backend = backend

    def _run_text_search(self, ddgs: Any, query: str, limit: int) -> list[dict[str, Any]]:
        """Run text search using configured backend, falling back once to 'auto' if needed."""
        try:
            results = list(ddgs.text(query, max_results=limit, backend=self.backend))
            if results:
                return results
        except Exception:
            if self.backend == "auto":
                raise
            logger.debug(
                "ddgs.text failed for '%s' with backend='%s'; retrying with backend='auto'.",
                query,
                self.backend,
            )
        if self.backend != "auto":
            return list(ddgs.text(query, max_results=limit, backend="auto"))
        return []

    def search(self, query: str, max_results: int | None = None) -> str:
        """Perform a web search and format results for LLM consumption.

        Returns a concise plain-text summary suitable for the speech assistant.
        """
        t_start = time.perf_counter()
        query = (query or "").strip()
        if not query:
            return "No search query provided."

        # 1. Authoritative real-time date and time interception
        date_time_pattern = re.compile(
            r"\b(today('?s)? date|current date|what date is it|what is today's date|what day is (it|today)|current time|what time is it)\b",
            re.I,
        )
        if date_time_pattern.search(query):
            import zoneinfo
            from datetime import datetime
            from constants import USER_TIMEZONE
            tz = None
            if USER_TIMEZONE:
                try:
                    tz = zoneinfo.ZoneInfo(USER_TIMEZONE)
                except Exception:
                    pass
            now = datetime.now(tz=tz).astimezone(tz=tz) if tz else datetime.now().astimezone()
            date_str = now.strftime("%A, %B %d, %Y")
            time_str = now.strftime("%I:%M %p")
            if is_benchmark_enabled():
                elapsed = time.perf_counter() - t_start
                logger.info("[SEARCH BENCHMARK] Instant authoritative date/time query resolved in %.4fs: '%s'", elapsed, query)
            return f"Current authoritative date and time: Today is {date_str}, and the current local time is {time_str}."

        if DDGS is None:
            return "DuckDuckGo search encountered an issue: neither 'ddgs' nor 'duckduckgo_search' is installed."

        limit = max_results or self.max_results
        results: list[dict[str, Any]] = []
        is_news = is_news_query(query)
        cleaned = clean_conversational_query(query)

        # Inject user location into generic weather or local queries if not already present
        from constants import USER_LOCATION
        if USER_LOCATION and re.search(r"^\b(weather|forecast|current weather|news|headlines)\b", cleaned, re.I):
            if not _location_present(cleaned, USER_LOCATION):
                cleaned = f"{cleaned} in {USER_LOCATION}"

        logger.info("[SEARCH] Querying DuckDuckGo: '%s' (cleaned: '%s', is_news: %s, limit: %d)", query, cleaned, is_news, limit)
        last_error: Exception | None = None
        try:
            with DDGS(timeout=self.timeout) as ddgs:
                # 1. For news queries, try ddgs.news first
                if is_news:
                    for candidate in (query, cleaned):
                        if not candidate:
                            continue
                        try:
                            news_res = list(ddgs.news(candidate, max_results=limit))
                            if news_res:
                                results = news_res
                                break
                        except Exception as e:
                            last_error = e
                            logger.debug("ddgs.news failed for '%s': %s", candidate, e)

                # 2. Try standard text search
                if not results:
                    try:
                        results = self._run_text_search(ddgs, query, limit)
                    except Exception as e:
                        last_error = e
                        logger.debug("ddgs.text failed for '%s': %s", query, e)

                # 3. If no results or error, try cleaned query text search
                if not results and cleaned and cleaned.lower() != query.lower():
                    try:
                        results = self._run_text_search(ddgs, cleaned, limit)
                    except Exception as e:
                        last_error = e
                        logger.debug("ddgs.text cleaned failed for '%s': %s", cleaned, e)

                # 4. If still no results and was a news query, try text search for candidate + 'news'
                if not results and is_news and cleaned:
                    news_text_query = f"{cleaned} news" if "news" not in cleaned.lower() else cleaned
                    try:
                        results = self._run_text_search(ddgs, news_text_query, limit)
                    except Exception as e:
                        last_error = e
                        logger.debug("ddgs.text news fallback failed for '%s': %s", news_text_query, e)

        except Exception as exc:
            if is_benchmark_enabled():
                elapsed = time.perf_counter() - t_start
                logger.warning("[SEARCH BENCHMARK] DuckDuckGo search error for '%s' after %.3fs: %s", query, elapsed, exc)
            return f"DuckDuckGo search encountered an issue: {exc}"

        if not results:
            if is_benchmark_enabled():
                elapsed = time.perf_counter() - t_start
                if last_error is not None and "no results found" not in str(last_error).lower():
                    logger.warning("[SEARCH BENCHMARK] DuckDuckGo search yielded error for '%s' after %.3fs: %s", query, elapsed, last_error)
                else:
                    logger.info("[SEARCH BENCHMARK] DuckDuckGo search found 0 results for '%s' in %.3fs", query, elapsed)
            if last_error is not None and "no results found" not in str(last_error).lower():
                return f"DuckDuckGo search encountered an issue: {last_error}"
            return f"No search results found for query: '{query}'."

        formatted_lines = [f"Search results for '{query}':"]
        for idx, item in enumerate(results[:limit], start=1):
            title = str(item.get("title") or "").strip()
            body = str(item.get("body") or "").strip()
            # Allow rich snippet up to 1000 characters so essential answers are preserved
            if len(body) > 1000:
                body = body[:997] + "..."
            formatted_lines.append(f"{idx}. {title}: {body}")

        formatted = "\n".join(formatted_lines)
        if is_benchmark_enabled():
            elapsed = time.perf_counter() - t_start
            logger.info(
                "[SEARCH BENCHMARK] DuckDuckGo query '%s' executed in %.3fs (%d results, size=%d chars)",
                query,
                elapsed,
                len(results),
                len(formatted),
            )
        return formatted
