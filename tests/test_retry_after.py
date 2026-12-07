"""HTTP 429 must honour the Retry-After header, not a hardcoded second.

Regression guard: ``_post`` returned only the parsed body, so the 429 branch
looked for headers *inside the JSON error document* and never found them --
every rate-limited retry waited the 1.0 s default no matter what the server
asked for.  These tests run a real local HTTP server that answers 429 with
``Retry-After: 7`` and measure the actual wait.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import pytest

from cooperative_distillation.providers.base import ChatOptions, ProviderError
from cooperative_distillation.providers.openai_compatible import (
    OpenAICompatibleProvider)


class _RateLimited(BaseHTTPRequestHandler):
    retry_after: Optional[str] = "7"

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        self.send_response(429)
        if self.retry_after is not None:
            self.send_header("Retry-After", self.retry_after)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"error": "slow down"}).encode("utf-8"))

    def log_message(self, *args: object) -> None:
        pass


def _server(retry_after: Optional[str]):
    handler = type("Handler", (_RateLimited,), {"retry_after": retry_after})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _provider(server: ThreadingHTTPServer) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url="http://127.0.0.1:%d/v1" % server.server_address[1],
        model="test-model", name="rate-limited", max_retries=0,
        timeout_seconds=10.0)


def test_retry_after_seven_seconds_is_actually_waited():
    server = _server("7")
    try:
        started = time.monotonic()
        with pytest.raises(ProviderError):
            _provider(server).chat([{"role": "user", "content": "hi"}],
                                   ChatOptions(max_tokens=8))
        elapsed = time.monotonic() - started
    finally:
        server.shutdown()
    # the server asked for 7 s; the old code waited the 1.0 s default
    assert elapsed >= 6.5, "waited %.1f s, Retry-After: 7 was ignored" % elapsed
    assert elapsed < 20.0


def test_without_the_header_the_default_stays_one_second():
    server = _server(None)
    try:
        started = time.monotonic()
        with pytest.raises(ProviderError):
            _provider(server).chat([{"role": "user", "content": "hi"}],
                                   ChatOptions(max_tokens=8))
        elapsed = time.monotonic() - started
    finally:
        server.shutdown()
    assert 0.8 <= elapsed < 5.0


def test_the_header_is_capped_at_twenty_seconds():
    server = _server("3600")
    provider = _provider(server)
    # do not really wait 20 s: prove the parsed value, not the wall clock
    try:
        import cooperative_distillation.providers.openai_compatible as mod
        delays = []
        real_sleep = time.sleep

        class _Clock:
            @staticmethod
            def sleep(seconds: float) -> None:
                delays.append(seconds)

            @staticmethod
            def monotonic() -> float:
                return time.monotonic()

        original = mod.time
        mod.time = _Clock  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError):
                provider.chat([{"role": "user", "content": "hi"}],
                              ChatOptions(max_tokens=8))
        finally:
            mod.time = original
            real_sleep(0)
    finally:
        server.shutdown()
    assert delays and delays[0] == 20.0
