"""Identity of a student *state*, not of a student.

A version string that stays ``student-v0.0`` while adapters are attached,
detached and rolled back is worse than no version string: it makes four
genuinely different models look like one row in the learning profile, and
nothing downstream can tell which measurement belonged to which weights.

So a state has three parts:

``base_checkpoint_id``  what the untouched weights are.  Derived from the
                        checkpoint's own files (config plus weight and tokenizer
                        digests where they are cheap to read), never from the
                        directory name -- two directories can hold the same
                        model and one directory can be replaced in place.
``adapter_chain``       the ordered list of adapters currently applied, each
                        with the digest of its actual weight file.  Order
                        matters: base+A+B is not base+B+A.
``student_state_id``    a deterministic hash over the base identity, the chain
                        and the parent state.  Two states are the same state
                        exactly when every one of those agrees.

Because the parent state flows into the hash, the chain is tamper-evident in
the same way the artifact manifest is: re-training round 2 from a different
round-1 adapter produces a different state id even if the file names match.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["AdapterRef", "StudentState", "checkpoint_identity",
           "checkpoint_report", "full_checkpoint_digest",
           "adapter_reference", "digest_directory", "BASE_STATE_PARENT"]

BASE_STATE_PARENT = "base"

#: files worth hashing for a checkpoint identity.  Weight files are hashed by
#: size and mtime-independent content prefix, because a full SHA-256 over a
#: multi-gigabyte safetensors file on every round would dominate the runtime.
_IDENTITY_FILES = ("config.json", "generation_config.json", "tokenizer_config.json")
_WEIGHT_SUFFIXES = (".safetensors", ".bin")
_PREFIX_BYTES = 1 << 20        # 1 MiB from the head of each weight shard


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_fingerprint(path: Path, *, prefix_bytes: Optional[int] = None) -> str:
    """Content digest, optionally over a prefix plus the exact byte length.

    A prefix digest plus the length is not a cryptographic guarantee, but it is
    strong enough to notice a swapped or re-trained checkpoint and it costs
    milliseconds instead of minutes.  Full digests are used for adapter files,
    which are small.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return "missing"
    hasher = hashlib.sha256()
    hasher.update(str(size).encode("utf-8"))
    try:
        with path.open("rb") as handle:
            if prefix_bytes is None:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(block)
            else:
                hasher.update(handle.read(prefix_bytes))
    except OSError:
        return "unreadable"
    return hasher.hexdigest()


def digest_directory(directory: str | Path, *, full: bool = True) -> Dict[str, str]:
    """Per-file digests of a checkpoint or adapter directory."""
    root = Path(directory)
    out: Dict[str, str] = {}
    if not root.exists():
        return out
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        if path.suffix in _WEIGHT_SUFFIXES:
            out[path.name] = _file_fingerprint(
                path, prefix_bytes=None if full else _PREFIX_BYTES)
        elif path.name in _IDENTITY_FILES or path.suffix == ".json":
            out[path.name] = _file_fingerprint(path)
    return out


#: full-digest cache: model_path -> (marker, digest).  The marker is the file
#: list with sizes and mtimes; if it moved, the cache entry is stale.
_FULL_DIGEST_CACHE: Dict[str, Tuple[str, str]] = {}


def _cache_marker(root: Path) -> str:
    """File list, sizes, nanosecond mtimes -- and a content probe per file.

    Whole-second mtimes miss a rewrite inside the same second; ``st_mtime_ns``
    plus a small head-and-tail sample closes that gap without re-reading
    gigabytes.  The marker only decides cache validity: a false *miss* costs a
    re-hash, a false hit would cost correctness, so the marker over-includes.
    """
    rows = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        stat = path.stat()
        probe = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                probe.update(handle.read(65536))
                if stat.st_size > 65536:
                    handle.seek(max(0, stat.st_size - 65536))
                    probe.update(handle.read(65536))
        except OSError:
            probe.update(b"unreadable")
        rows.append("%s|%d|%d|%s" % (path.name, stat.st_size,
                                     getattr(stat, "st_mtime_ns",
                                             int(stat.st_mtime * 1e9)),
                                     probe.hexdigest()))
    return _sha256("\n".join(rows).encode("utf-8"))


def full_checkpoint_digest(model_path: str | Path,
                           *, cache_file: Optional[str | Path] = None) -> str:
    """One complete SHA-256 over every shard and configuration file.

    A prefix hash notices a swapped checkpoint; it does not *prove* identity --
    two files can share a first MiB.  For the small trainable students this
    project uses, hashing everything once is minutes at worst, so the full
    digest is computed once and cached against the file list, sizes and mtimes.
    Reports must call this ``full_digest`` and the prefix form
    ``weak_fingerprint``; the weak form is never a cryptographic claim.
    """
    root = Path(model_path)
    if not root.exists():
        return ""
    marker = _cache_marker(root)
    cached = _FULL_DIGEST_CACHE.get(str(root))
    if cached and cached[0] == marker:
        return cached[1]
    if cache_file is None:
        cache_file = root / ".cdist_full_digest.json"
    cache_path = Path(cache_file)
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("marker") == marker and payload.get("digest"):
                _FULL_DIGEST_CACHE[str(root)] = (marker, payload["digest"])
                return str(payload["digest"])
        except (OSError, ValueError):
            pass
    entries: Dict[str, str] = {}
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.name == cache_path.name:
            continue
        if path.suffix in _WEIGHT_SUFFIXES or path.suffix == ".json" \
                or path.name in _IDENTITY_FILES:
            entries[path.name] = _file_fingerprint(path)   # full, no prefix
    digest = _sha256(json.dumps(entries, sort_keys=True).encode("utf-8"))
    _FULL_DIGEST_CACHE[str(root)] = (marker, digest)
    try:
        cache_path.write_text(json.dumps({"marker": marker, "digest": digest,
                                          "files": len(entries)}),
                              encoding="utf-8")
    except OSError:
        pass
    return digest


def checkpoint_report(model_path: str | Path, *, label: str = "",
                      compute_full: bool = True) -> Dict[str, Any]:
    """Both identities, named for what they are."""
    root = Path(model_path)
    weak = checkpoint_identity(root, label=label)
    out: Dict[str, Any] = {
        "weak_fingerprint": weak,
        "weak_fingerprint_note": ("size plus 1 MiB prefix per weight shard; "
                                  "detects swaps, is NOT a cryptographic "
                                  "identity proof"),
        "full_digest": "",
        "full_digest_note": "complete SHA-256 over all shards and config files",
    }
    if compute_full and root.exists():
        out["full_digest"] = full_checkpoint_digest(root)
    return out


def checkpoint_identity(model_path: str | Path, *, label: str = "") -> str:
    """Stable identity of a base checkpoint.

    Falls back to ``label:path`` when the directory does not exist -- which is
    the normal case for a simulated or server-backed student, where there is no
    local checkpoint to hash.  The fallback is marked so a report cannot mistake
    it for a verified identity.
    """
    root = Path(model_path)
    if not root.exists():
        return "unverified:%s" % (label or root.name or str(root))
    parts: Dict[str, Any] = {"name": root.name}
    config = root / "config.json"
    if config.is_file():
        try:
            payload = json.loads(config.read_text(encoding="utf-8"))
            parts["architectures"] = payload.get("architectures")
            parts["hidden_size"] = payload.get("hidden_size")
            parts["num_hidden_layers"] = payload.get("num_hidden_layers")
            parts["vocab_size"] = payload.get("vocab_size")
        except (OSError, ValueError):
            parts["config"] = "unreadable"
    parts["files"] = digest_directory(root, full=False)
    digest = _sha256(json.dumps(parts, sort_keys=True).encode("utf-8"))
    return "%s:%s" % (label or root.name, digest[:24])


@dataclass(frozen=True)
class AdapterRef:
    adapter_id: str
    digest: str
    path: str = ""
    lora_rank: Optional[int] = None
    lora_alpha: Optional[int] = None
    lora_dropout: Optional[float] = None
    target_modules: Sequence[str] = ()

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"adapter_id": self.adapter_id, "digest": self.digest}
        if self.path:
            out["path"] = self.path
        structural = {"lora_rank": self.lora_rank, "lora_alpha": self.lora_alpha,
                      "lora_dropout": self.lora_dropout,
                      "target_modules": list(self.target_modules)}
        if any(v not in (None, []) for v in structural.values()):
            out["structural"] = structural
        return out

    def structural_signature(self) -> Dict[str, Any]:
        return {"lora_rank": self.lora_rank, "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "target_modules": sorted(self.target_modules)}


def adapter_reference(path: str | Path, *, adapter_id: str = "") -> AdapterRef:
    """Read an adapter directory into a reference including its LoRA structure."""
    root = Path(path)
    digests = digest_directory(root, full=True)
    payload: Dict[str, Any] = {}
    config = root / "adapter_config.json"
    if config.is_file():
        try:
            payload = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
    targets = payload.get("target_modules") or []
    if isinstance(targets, str):
        targets = [targets]
    return AdapterRef(
        adapter_id=adapter_id or root.name,
        digest=_sha256(json.dumps(digests, sort_keys=True).encode("utf-8"))[:32]
        if digests else "empty",
        path=str(root),
        lora_rank=payload.get("r"),
        lora_alpha=payload.get("lora_alpha"),
        lora_dropout=payload.get("lora_dropout"),
        target_modules=tuple(sorted(str(t) for t in targets)),
    )


@dataclass
class StudentState:
    base_checkpoint_id: str
    adapter_chain: List[AdapterRef] = field(default_factory=list)
    parent_state_id: str = BASE_STATE_PARENT
    backend: str = ""
    label: str = ""

    # ------------------------------------------------------------------ identity
    @property
    def student_state_id(self) -> str:
        payload = {
            "base_checkpoint_id": self.base_checkpoint_id,
            "adapter_chain": [a.as_dict() for a in self.adapter_chain],
            "parent_state_id": self.parent_state_id,
        }
        return "sha256:" + _sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8"))[:32]

    @property
    def is_base(self) -> bool:
        return not self.adapter_chain

    def extend(self, adapter: AdapterRef) -> "StudentState":
        """State after applying one more adapter on top of this one."""
        return StudentState(
            base_checkpoint_id=self.base_checkpoint_id,
            adapter_chain=list(self.adapter_chain) + [adapter],
            parent_state_id=self.student_state_id,
            backend=self.backend, label=self.label)

    @classmethod
    def from_chain(cls, base_checkpoint_id: str, refs: Sequence[AdapterRef], *,
                   backend: str = "", label: str = "") -> "StudentState":
        """Fold a list of adapters into a state, chaining the parent ids."""
        state = cls(base_checkpoint_id=base_checkpoint_id, backend=backend,
                    label=label)
        for ref in refs:
            state = state.extend(ref)
        return state

    def base_state(self) -> "StudentState":
        """The same base checkpoint with nothing attached."""
        return StudentState(base_checkpoint_id=self.base_checkpoint_id,
                            adapter_chain=[], parent_state_id=BASE_STATE_PARENT,
                            backend=self.backend, label=self.label)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "student_state_id": self.student_state_id,
            "base_checkpoint_id": self.base_checkpoint_id,
            "adapter_chain": [a.as_dict() for a in self.adapter_chain],
            "parent_state_id": self.parent_state_id,
            "depth": len(self.adapter_chain),
            "backend": self.backend,
            "label": self.label,
        }

    def short(self) -> str:
        return "%s@%s" % (self.label or self.base_checkpoint_id.split(":")[0],
                          self.student_state_id.split(":")[1][:10])

    def structural_signature(self) -> Optional[Dict[str, Any]]:
        """LoRA structure of the chain's tip, or None for a base state."""
        if not self.adapter_chain:
            return None
        return self.adapter_chain[-1].structural_signature()
