"""Global pytest safeguards ensuring all LLM and external HTTP calls are simulated."""
from __future__ import annotations

import urllib.request

import httpx
import pytest

_ALLOWED_IN_MEMORY_TRANSPORTS = frozenset(
    {
        "_TestClientTransport",
        "ASGITransport",
        "WSGITransport",
        "MockTransport",
    }
)


@pytest.fixture(autouse=True)
def block_unmocked_llm_http_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail fast if any test attempts a real outbound HTTP/LLM request."""
    orig_send = httpx.Client.send
    orig_async_send = httpx.AsyncClient.send

    def _guarded_send(self: httpx.Client, request: httpx.Request, *args, **kwargs):
        if type(self._transport).__name__ in _ALLOWED_IN_MEMORY_TRANSPORTS:
            return orig_send(self, request, *args, **kwargs)
        raise RuntimeError(
            f"Unmocked outbound HTTP/LLM call blocked in test: {request.method} {request.url}"
        )

    async def _guarded_async_send(self: httpx.AsyncClient, request: httpx.Request, *args, **kwargs):
        if type(self._transport).__name__ in _ALLOWED_IN_MEMORY_TRANSPORTS:
            return await orig_async_send(self, request, *args, **kwargs)
        raise RuntimeError(
            f"Unmocked outbound async HTTP/LLM call blocked in test: {request.method} {request.url}"
        )

    def _guarded_urlopen(url, *args, **kwargs):
        raise RuntimeError(f"Unmocked urllib HTTP/LLM call blocked in test: {url}")

    monkeypatch.setattr(httpx.Client, "send", _guarded_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", _guarded_async_send)
    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
