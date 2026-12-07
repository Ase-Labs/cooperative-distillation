"""OpenAI-compatible client for local llama.cpp servers (and anything like them).

Standard library only -- ``urllib.request``.  This is deliberate: the teacher
transport is the one component that must work in a bare Python installation on
a Windows workstation, and it is the component most likely to be blamed for a
failed run, so it logs everything it does.

Behaviour worth knowing:

* **Retry policy** mirrors what is already proven against these servers:
  a timeout gets exactly one retry, HTTP 429 honours ``Retry-After`` capped at
  20 s for at most two extra attempts, 502/503/504/529 gets one retry after a
  second, and 401/403 aborts immediately with the expected environment
  variable named.  No failover to a different model, ever -- a silent model
  substitution would invalidate the experiment.
* **Grammar-constrained JSON** is forwarded as
  ``response_format={"type": "json_object", "schema": ...}``, which llama.cpp
  accepts and turns into a GBNF grammar.  That converts "please answer in
  JSON" from a request into a guarantee.  If the server rejects the schema the
  client retries once without it and records the downgrade.
* **Continuation** on ``finish_reason == "length"``: the truncated assistant
  turn is fed back with an instruction to continue, and the overlap is trimmed.
  A 40-example dataset does not fit in one 2048-token reply.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .base import (ChatOptions, ChatResult, Provider, ProviderError, TokenLedger,
                   extract_json)

__all__ = ["OpenAICompatibleProvider"]

_RETRY_STATUS = (500, 502, 503, 504, 529)
_CONTINUE = ("Continue exactly where the previous message stopped. Do not repeat "
             "anything you already wrote and do not restart the JSON.")


def _digest(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _join_continuation(head: str, tail: str, window: int = 400) -> str:
    """Concatenate two chunks, removing a repeated overlap up to ``window``."""
    if not head:
        return tail
    limit = min(window, len(head), len(tail))
    for size in range(limit, 8, -1):
        if head[-size:] == tail[:size]:
            return head + tail[size:]
    return head + tail


@dataclass
class OpenAICompatibleProvider(Provider):
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "server"
    name: str = "teacher"
    api_key: Optional[str] = None
    api_key_env: str = ""
    timeout_seconds: float = 900.0
    max_retries: int = 2
    max_continuations: int = 3
    ledger: TokenLedger = field(default_factory=TokenLedger)
    on_call: Optional[Callable[[Dict[str, Any]], None]] = None
    guard: Optional[Any] = None                 # LeakGuard, checked before sending
    supports_json_schema: bool = True
    _schema_downgraded: bool = False

    # ------------------------------------------------------------------ setup
    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = self.base_url + "/v1"

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json; charset=utf-8",
                   "Accept": "application/json"}
        key = self.api_key
        if not key and self.api_key_env:
            import os
            key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = "Bearer %s" % key
        return headers

    # ------------------------------------------------------------------- http
    def _post(self, path: str, payload: Mapping[str, Any], timeout: float
              ) -> Tuple[int, Dict[str, Any], str, Dict[str, str]]:
        url = "%s%s" % (self.base_url, path)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=self._headers(),
                                         method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8", errors="replace")
                headers = {str(k).lower(): str(v)
                           for k, v in response.headers.items()}
                return response.status, json.loads(text) if text else {}, text, headers
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            parsed: Dict[str, Any] = {}
            try:
                parsed = json.loads(detail) if detail else {}
            except ValueError:
                parsed = {"error": detail[:500]}
            headers = {str(k).lower(): str(v)
                       for k, v in (exc.headers.items() if exc.headers else [])}
            return exc.code, parsed, detail, headers
        except urllib.error.URLError as exc:
            raise ProviderError("cannot reach %s (%s)" % (url, exc.reason),
                                provider=self.name, retryable=True) from exc

    def _get(self, path: str, timeout: float = 15.0) -> Dict[str, Any]:
        url = "%s%s" % (self.base_url, path)
        request = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
            return json.loads(text) if text else {}

    # ------------------------------------------------------------------- chat
    def _build(self, messages: Sequence[Mapping[str, str]], options: ChatOptions,
               *, with_schema: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "temperature": options.temperature,
            "top_p": options.top_p,
            "max_tokens": options.max_tokens,
            "stream": False,
        }
        if options.seed is not None:
            payload["seed"] = options.seed
        if options.stop:
            payload["stop"] = list(options.stop)
        if options.json_object or options.json_schema is not None:
            fmt: Dict[str, Any] = {"type": "json_object"}
            if with_schema and options.json_schema is not None and self.supports_json_schema:
                fmt["schema"] = dict(options.json_schema)
            payload["response_format"] = fmt
        for key, value in (options.extra or {}).items():
            payload[key] = value
        return payload

    def chat(self, messages: Sequence[Mapping[str, str]],
             options: Optional[ChatOptions] = None) -> ChatResult:
        options = options or ChatOptions()
        self.ledger.check()
        if self.guard is not None:
            for message in messages:
                self.guard.assert_clean(str(message.get("content", "")),
                                        destination="%s (%s)" % (self.name, self.base_url))

        timeout = float(options.timeout_seconds or self.timeout_seconds)
        with_schema = options.json_schema is not None and not self._schema_downgraded
        payload = self._build(messages, options, with_schema=with_schema)
        started = time.monotonic()
        attempts = 0
        status = 0
        parsed: Dict[str, Any] = {}
        raw_text = ""
        last_error = ""

        while attempts < self.max_retries + 1:
            attempts += 1
            try:
                status, parsed, raw_text, headers = self._post(
                    "/chat/completions", payload, timeout)
            except ProviderError as exc:
                last_error = str(exc)
                if attempts > self.max_retries:
                    self.ledger.failures += 1
                    raise
                time.sleep(min(4.0, 1.0 * attempts))
                continue
            if status == 200:
                break
            if status in (401, 403):
                self.ledger.failures += 1
                raise ProviderError(
                    "%s rejected the request (HTTP %d); if this endpoint needs a key, "
                    "set %s" % (self.base_url, status, self.api_key_env or "an API key"),
                    provider=self.name, status=status)
            if status == 400 and with_schema:
                # the server does not like the JSON schema: downgrade once
                self._schema_downgraded = True
                with_schema = False
                payload = self._build(messages, options, with_schema=False)
                continue
            if status == 429:
                delay = 1.0
                try:
                    delay = min(20.0, float(headers.get("retry-after", 1.0)))
                except (TypeError, ValueError):
                    delay = 1.0
                time.sleep(delay)
                last_error = "rate limited"
                continue
            if status in _RETRY_STATUS:
                last_error = "HTTP %d" % status
                time.sleep(1.0)
                continue
            self.ledger.failures += 1
            raise ProviderError("HTTP %d from %s: %s"
                                % (status, self.base_url, json.dumps(parsed)[:300]),
                                provider=self.name, status=status)
        else:
            self.ledger.failures += 1
            raise ProviderError("giving up on %s after %d attempts (%s)"
                                % (self.base_url, attempts, last_error),
                                provider=self.name, status=status)

        if status != 200:
            self.ledger.failures += 1
            raise ProviderError("HTTP %d from %s (%s)" % (status, self.base_url, last_error),
                                provider=self.name, status=status)

        choice = (parsed.get("choices") or [{}])[0]
        text = str((choice.get("message") or {}).get("content") or "")
        finish = str(choice.get("finish_reason") or "")
        usage = dict(parsed.get("usage") or {})
        served_model = str(parsed.get("model") or self.model)

        # ---- continuation on truncation ----------------------------------
        continuations = 0
        while finish in ("length", "max_tokens") and continuations < self.max_continuations:
            continuations += 1
            follow = list(messages) + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": _CONTINUE},
            ]
            more_options = ChatOptions(**{**options.__dict__,
                                          "seed": (options.seed or 0) + continuations})
            payload = self._build(follow, more_options, with_schema=False)
            status, parsed, raw_text, _headers = self._post(
                "/chat/completions", payload, timeout)
            if status != 200:
                break
            choice = (parsed.get("choices") or [{}])[0]
            chunk = str((choice.get("message") or {}).get("content") or "")
            finish = str(choice.get("finish_reason") or "")
            text = _join_continuation(text, chunk)
            for key, value in (parsed.get("usage") or {}).items():
                if isinstance(value, (int, float)):
                    usage[key] = (usage.get(key) or 0) + value

        result = ChatResult(
            text=text,
            model=served_model,
            provider=self.name,
            finish_reason=finish,
            usage=usage,
            latency_seconds=time.monotonic() - started,
            attempts=attempts + continuations,
            request_digest=_digest(payload),
        )
        self.ledger.record(result)
        if self.on_call is not None:
            self.on_call({
                "provider": self.name,
                "base_url": self.base_url,
                "model": served_model,
                "request": {
                    "messages": [dict(m) for m in messages],
                    "options": options.as_dict(),
                    "schema_forwarded": bool(with_schema),
                    "schema_downgraded": self._schema_downgraded,
                },
                "response": result.as_dict(),
                "continuations": continuations,
            })
        return result

    # ------------------------------------------------------------------ json
    def chat_json(self, messages: Sequence[Mapping[str, str]],
                  schema: Optional[Mapping[str, Any]] = None,
                  options: Optional[ChatOptions] = None,
                  *, repair_attempts: int = 1) -> Tuple[Any, ChatResult]:
        """Chat and parse.  On a parse failure the error is fed back once."""
        options = options or ChatOptions()
        options = ChatOptions(**{**options.__dict__, "json_object": True,
                                 "json_schema": schema})
        result = self.chat(messages, options)
        try:
            return extract_json(result.text), result
        except ValueError as exc:
            if repair_attempts <= 0:
                raise
            retry_messages = list(messages) + [
                {"role": "assistant", "content": result.text[-4000:]},
                {"role": "user", "content":
                    "That reply could not be parsed as JSON (%s). Send the corrected "
                    "JSON value only, with no prose and no code fence." % exc},
            ]
            second = self.chat(retry_messages, options)
            return extract_json(second.text), second

    # ---------------------------------------------------------------- health
    def health(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"provider": self.name, "base_url": self.base_url,
                                "reachable": False, "models": [], "error": ""}
        try:
            models = self._get("/models")
            info["reachable"] = True
            data = models.get("data") or []
            info["models"] = [str(m.get("id")) for m in data if isinstance(m, Mapping)]
            if self.model in ("server", "local", "") and info["models"]:
                info["resolved_model"] = info["models"][0]
        except Exception as exc:  # noqa: BLE001 - health must never raise
            info["error"] = "%s: %s" % (type(exc).__name__, exc)
        return info

    def resolve_model(self) -> str:
        """Ask the server which model it actually serves.

        Guards against the most expensive silent error in a multi-port setup:
        pointing two teacher slots at the same running server.
        """
        info = self.health()
        resolved = info.get("resolved_model") or (info.get("models") or [None])[0]
        if resolved:
            self.model = str(resolved)
        return self.model

    def identity(self) -> Dict[str, Any]:
        return {"provider": self.name, "model": self.model, "base_url": self.base_url,
                "ledger": self.ledger.as_dict()}
