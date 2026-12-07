"""Provider contract shared by local llama.cpp servers, mocks and cloud models."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["ChatOptions", "ChatResult", "TokenLedger", "Provider", "ProviderError",
           "extract_json", "JsonRepairError"]


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, provider: str = "", status: Optional[int] = None,
                 retryable: bool = False) -> None:
        super().__init__(message)
        self.provider = provider
        self.status = status
        self.retryable = retryable


class JsonRepairError(ValueError):
    pass


@dataclass
class ChatOptions:
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 2048
    seed: Optional[int] = 42
    stop: Sequence[str] = ()
    json_object: bool = False
    json_schema: Optional[Mapping[str, Any]] = None
    timeout_seconds: Optional[float] = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["stop"] = list(self.stop)
        d["json_schema_present"] = self.json_schema is not None
        d.pop("json_schema", None)
        d.pop("extra", None)
        return d


@dataclass
class ChatResult:
    text: str
    model: str
    provider: str
    finish_reason: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    latency_seconds: float = 0.0
    attempts: int = 1
    raw: Optional[Dict[str, Any]] = None
    request_digest: str = ""

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens") or 0)

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens") or 0)

    @property
    def total_tokens(self) -> int:
        return int(self.usage.get("total_tokens")
                   or (self.prompt_tokens + self.completion_tokens))

    @property
    def truncated(self) -> bool:
        return self.finish_reason in ("length", "max_tokens")

    def as_dict(self, *, include_text: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "latency_seconds": round(self.latency_seconds, 3),
            "attempts": self.attempts,
            "truncated": self.truncated,
            "request_digest": self.request_digest,
        }
        if include_text:
            out["text"] = self.text
        return out


@dataclass
class TokenLedger:
    """Per-provider token and call accounting with an optional hard budget.

    A single micro-round asks a 30B teacher for a diagnosis, a 40-example
    dataset, a full critique and a revision.  Without a ledger the first
    surprise is the wall-clock, and the second is a truncated JSON reply that
    silently drops half a dataset.  Both are cheaper to see than to debug.
    """

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    truncations: int = 0
    retries: int = 0
    failures: int = 0
    max_calls: Optional[int] = None
    max_tokens: Optional[int] = None

    def record(self, result: ChatResult) -> None:
        self.calls += 1
        self.prompt_tokens += result.prompt_tokens
        self.completion_tokens += result.completion_tokens
        self.seconds += result.latency_seconds
        self.retries += max(0, result.attempts - 1)
        if result.truncated:
            self.truncations += 1

    def check(self) -> None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise ProviderError("call budget exhausted (%d calls)" % self.calls)
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            raise ProviderError("token budget exhausted (%d tokens)" % self.total_tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 2),
            "truncations": self.truncations,
            "retries": self.retries,
            "failures": self.failures,
        }


class Provider:
    """Minimal interface every teacher/student backend implements."""

    name: str = "provider"
    model: str = "unknown"

    def chat(self, messages: Sequence[Mapping[str, str]],
             options: Optional[ChatOptions] = None) -> ChatResult:
        raise NotImplementedError

    def health(self) -> Dict[str, Any]:
        return {"reachable": True, "provider": self.name, "model": self.model}

    def identity(self) -> Dict[str, Any]:
        return {"provider": self.name, "model": self.model}


# --------------------------------------------------------------------------
# JSON extraction and repair
# --------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def _strip_fences(text: str) -> str:
    match = _FENCE.search(text or "")
    return match.group(1) if match else (text or "")


def _balanced_slice(text: str) -> Optional[str]:
    """Return the first balanced {...} or [...] block, ignoring braces in strings."""
    start = None
    opener = closer = ""
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            opener, closer = ch, "}" if ch == "{" else "]"
            break
    if start is None:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
_LINE_COMMENT = re.compile(r"^\s*//.*$", re.MULTILINE)


def extract_json(text: str) -> Any:
    """Best-effort recovery of a JSON value from a chat completion.

    Local models under a grammar usually return clean JSON; without one they
    add a sentence, a code fence, a trailing comma or a ``// note``.  Repairs
    are applied in increasing order of aggressiveness and every step is
    reversible in the log, so a failure can be traced to the raw text that
    caused it.
    """
    candidates: List[str] = []
    raw = (text or "").strip()
    if raw:
        candidates.append(raw)
    fenced = _strip_fences(raw).strip()
    if fenced and fenced != raw:
        candidates.append(fenced)
    for base in list(candidates):
        block = _balanced_slice(base)
        if block:
            candidates.append(block.strip())
    repaired: List[str] = []
    for cand in candidates:
        cleaned = _LINE_COMMENT.sub("", cand)
        cleaned = _TRAILING_COMMA.sub(r"\1", cleaned)
        if cleaned != cand:
            repaired.append(cleaned.strip())
    for cand in candidates + repaired:
        try:
            return json.loads(cand)
        except ValueError:
            continue
    raise JsonRepairError(
        "no JSON value could be recovered from %d characters of output; first 200: %r"
        % (len(text or ""), (text or "")[:200]))
