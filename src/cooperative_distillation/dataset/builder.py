"""Assembling the final micro-dataset from validated candidates.

After validation there are usually more accepted examples than the round
budget, and the naive answer -- take the first N -- discards the only cheap
lever at this size: what the set covers.  So selection is submodular
(:mod:`..algorithms.selection`) under the per-type quotas from the round
configuration, and the ordering is a deliberate curriculum rather than the order
the model happened to emit.

The written artifact is JSONL in the plain ``instruction`` / ``input`` /
``output`` shape that every LoRA trainer reads, plus a sidecar with the full
provenance of each row: which teacher proposed it, what the critic said, which
failure cluster it addresses, and its selection trace.  The training file stays
boring; the provenance stays complete.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..algorithms.fingerprint import signature_of
from ..algorithms.proposal import EXAMPLE_TYPES, RoundConfig
from ..algorithms.selection import Candidate, SelectionResult, curriculum_order, select_examples
from ..artifacts import sha256_json

__all__ = ["BuiltDataset", "DatasetBuilder"]


@dataclass
class BuiltDataset:
    rows: List[Dict[str, Any]]
    provenance: List[Dict[str, Any]]
    selection: Optional[SelectionResult]
    composition: Dict[str, int]
    difficulty: Dict[str, int]
    order: List[str]
    digest: str
    shortfall: Dict[str, int]
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "size": len(self.rows),
            "composition": self.composition,
            "difficulty": self.difficulty,
            "order": self.order,
            "digest": self.digest,
            "shortfall": self.shortfall,
            "selection": self.selection.as_dict() if self.selection else None,
            "notes": self.notes,
        }

    def training_rows(self) -> List[Dict[str, Any]]:
        return [{"instruction": r["instruction"], "input": r.get("input", ""),
                 "output": r["output"], "example_id": r["example_id"]}
                for r in self.rows]

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for row in self.training_rows():
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return target


class DatasetBuilder:
    #: the eight protocol example types collapsed onto the four surrogate buckets
    BUCKET_OF = {
        "direct_solution": "direct_solution",
        "error_correction": "error_correction",
        "counterexample": "counterexample",
        "comparison": "counterexample",
        "edge_case": "counterexample",
        "transfer": "transfer",
        "minimal_variation": "error_correction",
        "combination": "transfer",
    }

    def __init__(self, *, difficulty_center: float = 2.5,
                 difficulty_spread: float = 0.5):
        self.difficulty_center = float(difficulty_center)
        self.difficulty_spread = float(difficulty_spread)

    def bucket(self, example_type: str) -> str:
        return self.BUCKET_OF.get(str(example_type), "error_correction")

    def build(
        self,
        examples: Sequence[Mapping[str, Any]],
        config: RoundConfig,
        *,
        cluster_of: Optional[Mapping[str, str]] = None,
        select: bool = True,
    ) -> BuiltDataset:
        cluster_of = dict(cluster_of or {})
        notes: List[str] = []
        candidates = [
            Candidate(
                key=str(e.get("example_id")),
                bucket=self.bucket(e.get("example_type", "")),
                difficulty=int(e.get("difficulty") or 2),
                signature=signature_of(
                    str(e.get("example_id")),
                    "%s\n%s" % (e.get("instruction") or "", e.get("input") or ""),
                    str(e.get("target_answer") or "")),
                cluster=cluster_of.get(str(e.get("example_id")), ""),
                quality=1.0 if str(e.get("review_status")).lower() in
                ("accepted", "accept") else 0.8,
            )
            for e in examples
        ]
        by_id = {str(e.get("example_id")): dict(e) for e in examples}

        quotas = config.counts()
        available: Dict[str, int] = {}
        for cand in candidates:
            available[cand.bucket] = available.get(cand.bucket, 0) + 1
        effective = {b: min(q, available.get(b, 0)) for b, q in quotas.items()}
        missing = {b: quotas[b] - effective[b] for b in quotas if quotas[b] > effective[b]}
        if missing:
            notes.append("quota shortfall after validation: %s" % json.dumps(missing))
            # redistribute the shortfall to buckets that still have candidates
            spare = sum(missing.values())
            for bucket in sorted(available, key=lambda b: -(available[b] - effective.get(b, 0))):
                room = available[bucket] - effective.get(bucket, 0)
                take = min(room, spare)
                if take > 0:
                    effective[bucket] = effective.get(bucket, 0) + take
                    spare -= take
                if spare <= 0:
                    break
            if spare > 0:
                notes.append("dataset is %d examples smaller than requested" % spare)

        selection: Optional[SelectionResult] = None
        if select and candidates:
            selection = select_examples(
                candidates, effective,
                difficulty_center=self.difficulty_center,
                difficulty_spread=self.difficulty_spread)
            chosen_ids = selection.selected
        else:
            chosen_ids = [c.key for c in candidates]

        chosen = [by_id[cid] for cid in chosen_ids if cid in by_id]
        order_index = curriculum_order(
            [{"example_type": self.bucket(e.get("example_type", "")),
              "difficulty": int(e.get("difficulty") or 2)} for e in chosen])
        ordered = [chosen[i] for i in order_index if i < len(chosen)]
        # curriculum_order may repeat the hardest tier; keep the first occurrence
        seen: set = set()
        unique: List[Mapping[str, Any]] = []
        for example in ordered:
            eid = str(example.get("example_id"))
            if eid in seen:
                continue
            seen.add(eid)
            unique.append(example)

        rows: List[Dict[str, Any]] = []
        provenance: List[Dict[str, Any]] = []
        composition: Dict[str, int] = {}
        difficulty: Dict[str, int] = {}
        for position, example in enumerate(unique, start=1):
            eid = str(example.get("example_id"))
            rows.append({
                "example_id": eid,
                "instruction": str(example.get("instruction") or ""),
                "input": str(example.get("input") or ""),
                "output": str(example.get("target_answer") or ""),
            })
            bucket = self.bucket(example.get("example_type", ""))
            composition[bucket] = composition.get(bucket, 0) + 1
            difficulty[str(example.get("difficulty"))] = \
                difficulty.get(str(example.get("difficulty")), 0) + 1
            provenance.append({
                "position": position,
                "example_id": eid,
                "example_type": example.get("example_type"),
                "bucket": bucket,
                "difficulty": example.get("difficulty"),
                "skill": example.get("skill"),
                "teaching_reason": example.get("teaching_reason"),
                "source_teacher": example.get("source_teacher"),
                "review_status": example.get("review_status"),
                "review_notes": example.get("review_notes"),
                "cluster": cluster_of.get(eid, ""),
                "entry_point": example.get("entry_point"),
            })

        return BuiltDataset(
            rows=rows,
            provenance=provenance,
            selection=selection,
            composition=dict(sorted(composition.items())),
            difficulty=dict(sorted(difficulty.items())),
            order=[r["example_id"] for r in rows],
            digest=sha256_json([{k: r[k] for k in ("instruction", "input", "output")}
                                for r in rows]),
            shortfall=dict(selection.shortfall) if selection else {},
            notes=notes,
        )
