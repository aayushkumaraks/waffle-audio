"""Built-in Yahoo Finance live stock quote lookup tool."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import httpx

from constants import is_benchmark_enabled

logger = logging.getLogger(__name__)

_YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
_YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0"}
_TICKER_RE = re.compile(r"^[A-Za-z]{1,5}([.-][A-Za-z]{1,2})?$")
_QUOTE_TYPE_PRIORITY = {
    "EQUITY": 0,
    "ETF": 1,
    "INDEX": 2,
    "CRYPTOCURRENCY": 3,
}


class StockQuoteLookup:
    """Fetches live stock quotes from Yahoo Finance public JSON endpoints."""

    def __init__(
        self,
        timeout: float = 8.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout = timeout
        self._client = client

    def _get(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._client is not None:
            resp = self._client.get(
                url,
                params=params,
                headers=_DEFAULT_HEADERS,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        with httpx.Client(headers=_DEFAULT_HEADERS, timeout=self.timeout) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()

    def _resolve_symbol(self, query: str) -> str | None:
        """Resolve a company name or ticker query into the best Yahoo Finance symbol."""
        q = (query or "").strip()
        if not q:
            return None
        try:
            data = self._get(_YAHOO_SEARCH_URL, params={"q": q, "quotesCount": 5})
        except Exception as exc:
            logger.debug("Yahoo Finance symbol search failed for '%s': %s", q, exc)
            return q.upper() if _TICKER_RE.match(q) else None

        quotes = data.get("quotes") or []
        preferred = [
            item
            for item in quotes
            if item.get("symbol") and item.get("quoteType") in _QUOTE_TYPE_PRIORITY
        ]
        if preferred:
            preferred.sort(key=lambda item: _QUOTE_TYPE_PRIORITY[item["quoteType"]])
            return str(preferred[0]["symbol"])

        # Skip FUTURE unless it is the only quote returned.
        non_future = [item for item in quotes if item.get("symbol") and item.get("quoteType") != "FUTURE"]
        if non_future:
            return str(non_future[0]["symbol"])
        if quotes and quotes[0].get("symbol"):
            return str(quotes[0]["symbol"])

        if _TICKER_RE.match(q):
            return q.upper()
        return None

    @staticmethod
    def _format_price(value: float, currency: str) -> str:
        if currency.upper() == "USD":
            return f"${value:,.2f} USD"
        return f"{value:,.2f} {currency}" if currency else f"{value:,.2f}"

    def get_quote(self, query: str) -> str:
        """Look up and format a concise spoken-friendly live stock quote."""
        t_start = time.perf_counter()
        q = (query or "").strip()
        if not q:
            return "No stock name or ticker provided."

        symbol = self._resolve_symbol(q)
        if not symbol:
            return f"No live public stock quote found for '{q}'."

        try:
            data = self._get(
                _YAHOO_CHART_URL.format(symbol=symbol),
                params={"interval": "1d", "range": "1d"},
            )
        except Exception as exc:
            logger.warning("Yahoo Finance chart lookup failed for '%s' (%s): %s", q, symbol, exc)
            return f"Could not fetch live stock quote for '{q}'."

        chart = data.get("chart") or {}
        results = chart.get("result") or []
        if not results:
            return f"No live public stock quote found for '{q}'."

        meta = results[0].get("meta") or {}
        price = meta.get("regularMarketPrice")
        if price is None:
            return f"No live public stock quote found for '{q}'."

        name = meta.get("shortName") or meta.get("longName") or symbol
        out_symbol = meta.get("symbol") or symbol
        currency = str(meta.get("currency") or "USD")
        exchange = meta.get("fullExchangeName") or meta.get("exchangeName") or ""
        prev_close = meta.get("chartPreviousClose")
        change_pct = meta.get("regularMarketChangePercent")

        price_str = self._format_price(float(price), currency)
        location_part = f" on {exchange}" if exchange else ""
        detail = ""
        if change_pct is not None:
            pct = float(change_pct)
            direction = "up" if pct >= 0 else "down"
            if prev_close is not None:
                prev_str = self._format_price(float(prev_close), currency)
                detail = f" ({direction} {abs(pct):.2f} percent from previous close of {prev_str})"
            else:
                detail = f" ({direction} {abs(pct):.2f} percent)"

        formatted = f"{name} ({out_symbol}){location_part}: {price_str}{detail}."
        if is_benchmark_enabled():
            logger.info(
                "[FINANCE BENCHMARK] Yahoo Finance quote '%s' -> '%s' in %.3fs",
                q,
                out_symbol,
                time.perf_counter() - t_start,
            )
        return formatted
