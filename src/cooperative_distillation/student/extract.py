"""Getting runnable code out of a small model's answer.

A 0.5B model asked for "the corrected function in a code block" complies maybe
four times out of five.  The remaining fifth decides a large part of the
measured score, so extraction is a measurement instrument and is treated as
one: the strategy that succeeded is recorded per item, and an answer that
yields no parseable function is scored zero rather than skipped -- an
unparseable answer is a failure of the model, not a gap in the data.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

__all__ = ["Extraction", "extract_code"]

_FENCED = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.DOTALL)
_FENCE_OPEN = re.compile(r"```(?:python|py|Python)?\s*\n(.*)$", re.DOTALL)


@dataclass
class Extraction:
    code: str
    strategy: str
    parses: bool
    has_entry_point: bool
    blocks_found: int = 0
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {"strategy": self.strategy, "parses": self.parses,
                "has_entry_point": self.has_entry_point,
                "blocks_found": self.blocks_found, "chars": len(self.code),
                "note": self.note}


def _defines(code: str, entry_point: str) -> bool:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == entry_point:
            return True
    return False


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def _dedent_if_needed(code: str) -> str:
    lines = [l for l in code.splitlines() if l.strip()]
    if lines and all(l.startswith((" ", "\t")) for l in lines):
        import textwrap
        return textwrap.dedent(code)
    return code


def extract_code(answer: str, entry_point: str) -> Extraction:
    """Try, in order: fenced blocks, unterminated fence, raw text, def-slice."""
    text = answer or ""
    blocks = [b.strip() for b in _FENCED.findall(text)]
    candidates: List[Tuple[str, str]] = [("fenced_block_%d" % i, b)
                                         for i, b in enumerate(blocks)]
    open_fence = _FENCE_OPEN.search(text)
    if open_fence:
        candidates.append(("unterminated_fence", open_fence.group(1).strip()))
    candidates.append(("raw_text", text.strip()))

    # last resort: from the first ``def``/``import``/``class`` to the end
    marker = None
    for pattern in (r"^\s*(?:import|from)\s+\w", r"^\s*def\s+\w", r"^\s*class\s+\w"):
        found = re.search(pattern, text, re.MULTILINE)
        if found and (marker is None or found.start() < marker):
            marker = found.start()
    if marker is not None:
        candidates.append(("def_slice", text[marker:].strip()))

    best: Optional[Extraction] = None
    for strategy, code in candidates:
        if not code:
            continue
        code = _dedent_if_needed(code)
        parses = _parses(code)
        entry = _defines(code, entry_point) if parses else False
        candidate = Extraction(code=code, strategy=strategy, parses=parses,
                               has_entry_point=entry, blocks_found=len(blocks))
        if parses and entry:
            return candidate
        rank = (parses, entry)
        if best is None or rank > (best.parses, best.has_entry_point):
            best = candidate
    if best is None:
        return Extraction(code="", strategy="none", parses=False,
                          has_entry_point=False, blocks_found=0,
                          note="answer contained no code")
    if not best.has_entry_point:
        best.note = "no definition of %r found" % entry_point
    elif not best.parses:
        best.note = "extracted text does not parse"
    return best
