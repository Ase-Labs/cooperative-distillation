"""Append-only run storage with a tamper-evident hash chain.

Section 17 asks for four things that ordinary logging does not give:
failed rounds are kept, negative results are not removed, every accepted
change is reversible, and each decision is stored with its justification.
A directory of JSON files satisfies the letter of that and none of the spirit,
because nothing stops a later edit.

So every artifact write appends one line to ``manifest.jsonl`` containing the
artifact's SHA-256 and the hash of the previous manifest entry.  Verifying the
chain is one pass over the directory (:meth:`RunStore.verify`).  A silently
edited or deleted round shows up as a broken link, not as a plausible history.

Layout::

    runs/<experiment_id>/
      manifest.jsonl            hash chain over everything below
      preregistration.json      frozen thresholds + digest
      experiment.json           resolved configuration
      baseline/                 evaluation of the untouched student
      round_001/
        01_diagnosis.json  02_hypothesis.json  03_design.json
        04_review.json     05_revision.json    06_validation.json
        07_training.json   08_evaluation.json  09_decision.json
        10_proposal.json   dataset.jsonl       teacher_calls.jsonl
      report/
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["sha256_bytes", "sha256_json", "canonical_json", "RunStore",
           "ManifestEntry", "ChainError"]

GENESIS = "0" * 64


class ChainError(RuntimeError):
    pass


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


@dataclass
class ManifestEntry:
    seq: int
    path: str
    sha256: str
    bytes: int
    kind: str
    prev: str
    link: str
    recorded_at: str
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "seq": self.seq, "path": self.path, "sha256": self.sha256,
            "bytes": self.bytes, "kind": self.kind, "prev": self.prev,
            "link": self.link, "recorded_at": self.recorded_at, "note": self.note,
        }


class RunStore:
    """Filesystem-backed, append-only artifact store for one experiment."""

    MANIFEST = "manifest.jsonl"

    def __init__(self, root: str | os.PathLike[str], *, clock=None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                     time.gmtime()))
        self._manifest_path = self.root / self.MANIFEST
        if not self._manifest_path.exists():
            self._manifest_path.write_text("", encoding="utf-8")

    # ------------------------------------------------------------- internals
    def _entries(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self._manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def _tip(self) -> Tuple[int, str]:
        entries = self._entries()
        if not entries:
            return 0, GENESIS
        last = entries[-1]
        return int(last["seq"]), str(last["link"])

    def _append(self, relative: str, digest: str, size: int, kind: str,
                note: str) -> ManifestEntry:
        seq, prev = self._tip()
        seq += 1
        link = sha256_bytes(("%s|%s|%s|%d" % (prev, relative, digest, seq)).encode("utf-8"))
        entry = ManifestEntry(seq=seq, path=relative, sha256=digest, bytes=size,
                              kind=kind, prev=prev, link=link,
                              recorded_at=self._clock(), note=note)
        with self._manifest_path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(entry.as_dict()) + "\n")
        return entry

    def _resolve(self, relative: str) -> Path:
        target = (self.root / relative).resolve()
        root = self.root.resolve()
        if root != target and root not in target.parents:
            raise ValueError("refusing to write outside the run directory: %r" % relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    # ---------------------------------------------------------------- public
    def write_json(self, relative: str, payload: Any, *, kind: str = "json",
                   note: str = "", overwrite: bool = False) -> ManifestEntry:
        target = self._resolve(relative)
        if target.exists() and not overwrite:
            raise FileExistsError(
                "%s already exists; artifacts are append-only. Write a new "
                "revision (e.g. %s) instead of overwriting."
                % (relative, relative.replace(".json", ".rev2.json")))
        blob = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True,
                          default=str).encode("utf-8")
        target.write_bytes(blob)
        return self._append(relative, sha256_json(payload), len(blob), kind, note)

    def write_revision(self, relative: str, payload: Any, *, note: str = "",
                       kind: str = "json") -> ManifestEntry:
        """Write a summary that a later process may legitimately recompute.

        Round artifacts are facts and must never move.  A comparison across arms
        is not a fact but a *view*, and a resumed run produces a newer one.
        Overwriting would erase what the earlier process concluded, so each view
        is written beside the last: ``comparison.json``, ``comparison.rev2.json``,
        and so on.  The manifest keeps them all, and the hash chain still covers
        every one.
        """
        target = self.root / relative
        if not target.exists():
            return self.write_json(relative, payload, note=note, kind=kind)
        stem, _, suffix = relative.rpartition(".")
        revision = 2
        while (self.root / ("%s.rev%d.%s" % (stem, revision, suffix))).exists():
            revision += 1
        return self.write_json("%s.rev%d.%s" % (stem, revision, suffix), payload,
                               note=note or "recomputed view", kind=kind)

    def write_jsonl(self, relative: str, rows: Iterable[Mapping[str, Any]], *,
                    kind: str = "jsonl", note: str = "",
                    overwrite: bool = False) -> ManifestEntry:
        target = self._resolve(relative)
        if target.exists() and not overwrite:
            raise FileExistsError("%s already exists; artifacts are append-only" % relative)
        lines = [canonical_json(dict(r)) for r in rows]
        blob = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        target.write_bytes(blob)
        return self._append(relative, sha256_bytes(blob), len(blob), kind, note)

    def append_jsonl(self, relative: str, row: Mapping[str, Any]) -> None:
        """Append without touching the manifest; seal with :meth:`seal`.

        Used for high-frequency streams (every teacher call).  The manifest gets
        one entry when the stream is sealed at the end of the step.
        """
        target = self._resolve(relative)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(dict(row)) + "\n")

    def seal(self, relative: str, *, kind: str = "stream", note: str = ""
             ) -> Optional[ManifestEntry]:
        target = self._resolve(relative)
        if not target.exists():
            return None
        blob = target.read_bytes()
        return self._append(relative, sha256_bytes(blob), len(blob), kind, note)

    def write_text(self, relative: str, text: str, *, kind: str = "text",
                   note: str = "", overwrite: bool = False) -> ManifestEntry:
        target = self._resolve(relative)
        if target.exists() and not overwrite:
            raise FileExistsError("%s already exists; artifacts are append-only" % relative)
        blob = text.encode("utf-8")
        target.write_bytes(blob)
        return self._append(relative, sha256_bytes(blob), len(blob), kind, note)

    def read_json(self, relative: str) -> Any:
        return json.loads((self.root / relative).read_text(encoding="utf-8"))

    def read_jsonl(self, relative: str) -> List[Dict[str, Any]]:
        path = self.root / relative
        if not path.exists():
            return []
        out: List[Dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def exists(self, relative: str) -> bool:
        return (self.root / relative).exists()

    def path(self, relative: str) -> Path:
        return self.root / relative

    # -------------------------------------------------------------- integrity
    def verify(self) -> Dict[str, Any]:
        """Recompute the chain and every artifact digest.

        A path may be recorded more than once -- a view like ``comparison.json``
        is legitimately rewritten when a resumed process recomputes it, and each
        rewrite appends its own manifest entry.  The chain still covers every
        version, so nothing can be removed from the history; what is compared
        against the bytes on disk is the *newest* entry for that path.  An older
        entry whose content has since been superseded is not a tampering signal,
        a broken link is.
        """
        problems: List[str] = []
        prev = GENESIS
        seen = 0
        entries = self._entries()
        latest: Dict[str, int] = {}
        for entry in entries:
            latest[str(entry.get("path"))] = int(entry.get("seq", 0))
        for entry in entries:
            seen += 1
            current_version = latest.get(str(entry.get("path"))) == \
                int(entry.get("seq", 0))
            expected_link = sha256_bytes(
                ("%s|%s|%s|%d" % (prev, entry["path"], entry["sha256"],
                                  int(entry["seq"]))).encode("utf-8"))
            if entry.get("prev") != prev:
                problems.append("entry %s: prev hash does not match the chain"
                                % entry.get("seq"))
            if entry.get("link") != expected_link:
                problems.append("entry %s: link hash mismatch" % entry.get("seq"))
            target = self.root / entry["path"]
            if not target.exists():
                problems.append("entry %s: artifact %s is missing"
                                % (entry.get("seq"), entry["path"]))
            elif not current_version:
                pass                    # superseded by a later recorded revision
            else:
                blob = target.read_bytes()
                digest = sha256_bytes(blob)
                if entry["kind"] == "json":
                    try:
                        digest = sha256_json(json.loads(blob.decode("utf-8")))
                    except (ValueError, UnicodeDecodeError):
                        pass
                if digest != entry["sha256"]:
                    problems.append("entry %s: %s was modified after recording"
                                    % (entry.get("seq"), entry["path"]))
            prev = str(entry.get("link"))
        return {"entries": seen, "intact": not problems, "problems": problems,
                "tip": prev}

    def manifest(self) -> List[Dict[str, Any]]:
        return self._entries()

    # ---------------------------------------------------------------- rounds
    def round_dir(self, index: int) -> str:
        return "round_%03d" % int(index)

    def rounds(self) -> List[str]:
        return sorted(p.name for p in self.root.glob("round_*") if p.is_dir())
