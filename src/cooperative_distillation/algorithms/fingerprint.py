"""Fingerprints for text and for code.

Duplicate detection and contamination detection both need the same primitive:
a cheap, order-insensitive signature that says "these two things are nearly
the same".  Doing it on raw strings is not enough for code -- renaming a
variable or reflowing a line produces a completely different string but the
identical program.  So there are two layers:

* **surface layer** -- token shingles, MinHash, SimHash.  Catches paraphrase
  and copy-with-edits in instructions and prose.
* **structural layer** -- the Python AST with identifiers and literals
  canonicalised.  Catches "same program, different names", which is exactly
  the form near-duplicate training examples take when a model is asked for
  forty variations of one idea.

All hashing uses blake2b with an explicit salt so signatures are stable across
processes and Python versions (``hash()`` is not).
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "tokenize",
    "shingles",
    "stable_hash",
    "minhash",
    "jaccard_from_minhash",
    "jaccard",
    "simhash",
    "hamming",
    "containment",
    "canonical_code",
    "ast_fingerprint",
    "node_profile",
    "Signature",
    "signature_of",
]

_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|[^\sA-Za-z_0-9]")
_DEFAULT_PERMS = 64


def stable_hash(text: str, salt: int = 0) -> int:
    h = hashlib.blake2b(text.encode("utf-8"), digest_size=8,
                        salt=str(salt).encode("utf-8")[:16])
    return int.from_bytes(h.digest(), "big")


def tokenize(text: str) -> List[str]:
    return _WORD.findall(text or "")


def shingles(text: str, k: int = 5) -> Set[str]:
    toks = tokenize(text.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def minhash(items: Iterable[str], perms: int = _DEFAULT_PERMS) -> List[int]:
    pool = list(items)
    if not pool:
        return [0] * perms
    sig: List[int] = []
    for p in range(perms):
        sig.append(min(stable_hash(s, salt=p) for s in pool))
    return sig


def jaccard_from_minhash(a: Sequence[int], b: Sequence[int]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if a[i] == b[i]) / float(n)


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def containment(needle: Set[str], haystack: Set[str]) -> float:
    """Fraction of ``needle`` contained in ``haystack``.

    Asymmetric on purpose: a short training example fully contained in a long
    held-out task is contamination even though the Jaccard index is small.
    """
    if not needle:
        return 0.0
    return len(needle & haystack) / float(len(needle))


def simhash(text: str, bits: int = 64) -> int:
    vector = [0] * bits
    for tok in tokenize(text.lower()):
        h = stable_hash(tok)
        for i in range(bits):
            vector[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(bits):
        if vector[i] > 0:
            out |= (1 << i)
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# --------------------------------------------------------------------------
# structural layer
# --------------------------------------------------------------------------

class _BindingCollector(ast.NodeVisitor):
    """Collect every name the module binds itself.

    Only locally bound names may be renamed.  A name that is merely *loaded* --
    ``int``, ``len``, ``json``, a module-level constant -- carries meaning:
    ``int(x)`` and ``len(x)`` are different programs and must not collapse onto
    the same fingerprint.  Renaming everything was the earlier behaviour and it
    made a quarter of a varied dataset look like duplicates.
    """

    def __init__(self) -> None:
        self.bound: Set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bound.add(node.id)
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        self.bound.add(node.arg)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:  # noqa: N802
        if node.name:
            self.bound.add(node.name)
        self.generic_visit(node)


class _Canonicaliser(ast.NodeTransformer):
    """Rename locally bound identifiers to positional slots; blank out literals."""

    def __init__(self, bound: Optional[Set[str]] = None) -> None:
        self.names: Dict[str, str] = {}
        self.functions: Dict[str, str] = {}
        self.bound: Set[str] = set(bound or ())

    def _slot(self, name: str, table: Dict[str, str], prefix: str) -> str:
        if name not in table:
            table[name] = "%s%d" % (prefix, len(table))
        return table[name]

    def visit_Name(self, node: ast.Name) -> ast.AST:  # noqa: N802
        if node.id in self.bound:
            node.id = self._slot(node.id, self.names, "v")
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._slot(node.arg, self.names, "v")
        node.annotation = None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:  # noqa: N802
        node.name = self._slot(node.name, self.functions, "f")
        node.returns = None
        node.decorator_list = []
        # drop the docstring
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:] or [ast.Pass()]
        return self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:  # noqa: N802
        if node.name:
            node.name = self._slot(node.name, self.names, "v")
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:  # noqa: N802
        node.name = self._slot(node.name, self.functions, "c")
        node.decorator_list = []
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:  # noqa: N802
        if isinstance(node.value, str):
            node.value = "S"
        elif isinstance(node.value, bool):
            pass
        elif isinstance(node.value, (int, float, complex)):
            node.value = 0
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:  # noqa: N802
        # keep attribute names: ``.append`` vs ``.pop`` is semantic
        return self.generic_visit(node)


def canonical_code(code: str) -> Optional[str]:
    """AST dump with identifiers and literals canonicalised.

    Returns ``None`` if the code does not parse -- callers then fall back to
    the surface layer instead of pretending to have a structural signature.
    """
    try:
        tree = ast.parse(code or "")
    except (SyntaxError, ValueError, RecursionError):
        return None
    try:
        collector = _BindingCollector()
        collector.visit(tree)
        tree = _Canonicaliser(collector.bound).visit(tree)
        ast.fix_missing_locations(tree)
        return ast.dump(tree, annotate_fields=False, include_attributes=False)
    except (RecursionError, AttributeError, TypeError):
        return None


def ast_fingerprint(code: str) -> Optional[str]:
    canon = canonical_code(code)
    if canon is None:
        return None
    return hashlib.blake2b(canon.encode("utf-8"), digest_size=16).hexdigest()


def node_profile(code: str) -> Dict[str, int]:
    """Multiset of AST node types plus a few semantic markers.

    Used as the feature vector for failure clustering: it captures "this
    solution used a bare except and a return inside a loop" without depending
    on any wording.
    """
    out: Dict[str, int] = {}
    try:
        tree = ast.parse(code or "")
    except (SyntaxError, ValueError, RecursionError):
        return out
    for node in ast.walk(tree):
        key = type(node).__name__
        out[key] = out.get(key, 0) + 1
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                out["marker:bare_except"] = out.get("marker:bare_except", 0) + 1
            elif isinstance(node.type, ast.Name):
                out["except:" + node.type.id] = out.get("except:" + node.type.id, 0) + 1
            elif isinstance(node.type, ast.Tuple):
                for elt in node.type.elts:
                    if isinstance(elt, ast.Name):
                        out["except:" + elt.id] = out.get("except:" + elt.id, 0) + 1
        if isinstance(node, ast.Raise):
            out["marker:raise"] = out.get("marker:raise", 0) + 1
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            out["call:" + node.func.id] = out.get("call:" + node.func.id, 0) + 1
        if isinstance(node, ast.Attribute):
            out["attr:" + node.attr] = out.get("attr:" + node.attr, 0) + 1
    return out


# --------------------------------------------------------------------------
# combined signature
# --------------------------------------------------------------------------

@dataclass
class Signature:
    key: str
    text: str
    code: str
    shingles: Set[str]
    minhash: List[int]
    simhash: int
    ast_hash: Optional[str]
    exact_hash: str

    def similarity(self, other: "Signature") -> Dict[str, float]:
        return {
            "minhash_jaccard": jaccard_from_minhash(self.minhash, other.minhash),
            "shingle_jaccard": jaccard(self.shingles, other.shingles),
            "containment": containment(self.shingles, other.shingles),
            "simhash_similarity": 1.0 - hamming(self.simhash, other.simhash) / 64.0,
            "ast_identical": 1.0 if (self.ast_hash and self.ast_hash == other.ast_hash)
            else 0.0,
            "exact_identical": 1.0 if self.exact_hash == other.exact_hash else 0.0,
        }

    def score(self, other: "Signature") -> float:
        """Single conservative similarity number: the strongest signal wins."""
        s = self.similarity(other)
        if s["exact_identical"] or s["ast_identical"]:
            return 1.0
        return max(s["minhash_jaccard"], s["shingle_jaccard"], s["containment"],
                   max(0.0, (s["simhash_similarity"] - 0.5) * 2.0))


def signature_of(key: str, text: str, code: str = "", *, k: int = 5,
                 perms: int = _DEFAULT_PERMS) -> Signature:
    blob = (text or "") + "\n" + (code or "")
    sh = shingles(blob, k=k)
    return Signature(
        key=key,
        text=text or "",
        code=code or "",
        shingles=sh,
        minhash=minhash(sh, perms=perms),
        simhash=simhash(blob),
        ast_hash=ast_fingerprint(code) if code else None,
        exact_hash=hashlib.blake2b(
            re.sub(r"\s+", " ", blob.strip()).encode("utf-8"), digest_size=16).hexdigest(),
    )
