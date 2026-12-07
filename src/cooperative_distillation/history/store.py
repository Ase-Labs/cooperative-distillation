"""Learning history in SQLite, plus the empirical learning profile.

The database is append-only by construction: there is no ``UPDATE`` and no
``DELETE`` anywhere in this module.  A superseded row is not edited; a new row
with a higher ``revision`` is inserted, and readers take the highest revision.
That is what makes "failed rounds stay, negative results are not removed"
(section 17, rules 6 and 7) a property of the schema rather than a habit.

:meth:`LearningHistory.profile` produces section 12's empirical profile.  It is
written to be *cautious on purpose*: every statement carries the number of
rounds it rests on, and nothing is asserted from a single observation.  Three
rounds is not a law about the architecture -- it is a note about this checkpoint,
and the wording says so.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..algorithms.stats import mean, spearman, stddev

__all__ = ["LearningHistory"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    target_skill  TEXT NOT NULL,
    student       TEXT NOT NULL,
    teachers      TEXT NOT NULL,
    thresholds    TEXT NOT NULL,
    preregistration_digest TEXT NOT NULL,
    evidence_class TEXT NOT NULL DEFAULT 'REAL',
    config        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rounds (
    row_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    arm           TEXT NOT NULL,
    round_index   INTEGER NOT NULL,
    revision      INTEGER NOT NULL DEFAULT 1,
    recorded_at   TEXT NOT NULL,
    designer      TEXT NOT NULL,
    critic        TEXT NOT NULL,
    student_version TEXT NOT NULL,
    parent_adapter  TEXT,
    adapter_id      TEXT,
    hypothesis    TEXT NOT NULL,
    target_category TEXT NOT NULL,
    config        TEXT NOT NULL,
    dataset       TEXT NOT NULL,
    validation    TEXT NOT NULL,
    training      TEXT NOT NULL,
    evaluation    TEXT NOT NULL,
    decision      TEXT NOT NULL,
    attribution   TEXT,
    proposal      TEXT,
    evidence_class TEXT NOT NULL DEFAULT 'REAL',
    UNIQUE(experiment_id, arm, round_index, revision)
);

CREATE TABLE IF NOT EXISTS item_outcomes (
    row_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    arm           TEXT NOT NULL,
    round_index   INTEGER NOT NULL,
    phase         TEXT NOT NULL,
    pool          TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    seed          INTEGER NOT NULL,
    score         REAL NOT NULL,
    passed        INTEGER NOT NULL,
    status        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS teacher_calls (
    row_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    arm           TEXT NOT NULL,
    round_index   INTEGER NOT NULL,
    step          TEXT NOT NULL,
    role          TEXT NOT NULL,
    model         TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    seconds       REAL NOT NULL DEFAULT 0,
    truncated     INTEGER NOT NULL DEFAULT 0,
    digest        TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_rounds_lookup
    ON rounds(experiment_id, arm, round_index, revision);
CREATE INDEX IF NOT EXISTS idx_items_lookup
    ON item_outcomes(experiment_id, arm, round_index, pool);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


class LearningHistory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path))
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(_SCHEMA)
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    # ------------------------------------------------------------ experiments
    def record_experiment(self, *, experiment_id: str, created_at: str,
                          target_skill: str, student: Mapping[str, Any],
                          teachers: Mapping[str, Any],
                          thresholds: Mapping[str, Any],
                          preregistration_digest: str,
                          config: Mapping[str, Any],
                          evidence_class: str = "REAL") -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO experiments (experiment_id, created_at, "
            "target_skill, student, teachers, thresholds, preregistration_digest, "
            "evidence_class, config) VALUES (?,?,?,?,?,?,?,?,?)",
            (experiment_id, created_at, target_skill, _json(student), _json(teachers),
             _json(thresholds), preregistration_digest, evidence_class, _json(config)))
        self.connection.commit()

    # ---------------------------------------------------------------- rounds
    def next_revision(self, experiment_id: str, arm: str, round_index: int) -> int:
        cursor = self.connection.execute(
            "SELECT MAX(revision) AS r FROM rounds WHERE experiment_id=? AND arm=? "
            "AND round_index=?", (experiment_id, arm, round_index))
        row = cursor.fetchone()
        return int((row["r"] or 0) + 1)

    def record_round(self, payload: Mapping[str, Any]) -> int:
        revision = self.next_revision(str(payload["experiment_id"]),
                                      str(payload["arm"]),
                                      int(payload["round_index"]))
        self.connection.execute(
            "INSERT INTO rounds (experiment_id, arm, round_index, revision, "
            "recorded_at, designer, critic, student_version, parent_adapter, "
            "adapter_id, hypothesis, target_category, config, dataset, validation, "
            "training, evaluation, decision, attribution, proposal, evidence_class) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (payload["experiment_id"], payload["arm"], payload["round_index"], revision,
             payload.get("recorded_at", ""), payload.get("designer", ""),
             payload.get("critic", ""), payload.get("student_version", ""),
             payload.get("parent_adapter"), payload.get("adapter_id"),
             payload.get("hypothesis", ""), payload.get("target_category", ""),
             _json(payload.get("config")), _json(payload.get("dataset")),
             _json(payload.get("validation")), _json(payload.get("training")),
             _json(payload.get("evaluation")), _json(payload.get("decision")),
             _json(payload.get("attribution")), _json(payload.get("proposal")),
             payload.get("evidence_class", "REAL")))
        self.connection.commit()
        return revision

    def record_items(self, *, experiment_id: str, arm: str, round_index: int,
                     phase: str, pool: str, records: Iterable[Any]) -> None:
        rows = [(experiment_id, arm, round_index, phase, pool, r.task_id, r.seed,
                 float(r.score), 1 if r.passed else 0, r.status) for r in records]
        self.connection.executemany(
            "INSERT INTO item_outcomes (experiment_id, arm, round_index, phase, pool, "
            "task_id, seed, score, passed, status) VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        self.connection.commit()

    def record_teacher_call(self, *, experiment_id: str, arm: str, round_index: int,
                            step: str, role: str, model: str, prompt_tokens: int,
                            completion_tokens: int, seconds: float, truncated: bool,
                            digest: str = "") -> None:
        self.connection.execute(
            "INSERT INTO teacher_calls (experiment_id, arm, round_index, step, role, "
            "model, prompt_tokens, completion_tokens, seconds, truncated, digest) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (experiment_id, arm, round_index, step, role, model, int(prompt_tokens),
             int(completion_tokens), float(seconds), 1 if truncated else 0, digest))
        self.connection.commit()

    # ----------------------------------------------------------------- reads
    def rounds(self, experiment_id: str, arm: Optional[str] = None
               ) -> List[Dict[str, Any]]:
        query = ("SELECT * FROM rounds WHERE experiment_id=? "
                 + ("AND arm=? " if arm else "")
                 + "ORDER BY arm, round_index, revision")
        params: Tuple[Any, ...] = (experiment_id, arm) if arm else (experiment_id,)
        latest: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for row in self.connection.execute(query, params):
            record = dict(row)
            for key in ("config", "dataset", "validation", "training", "evaluation",
                        "decision", "attribution", "proposal"):
                try:
                    record[key] = json.loads(record[key]) if record[key] else None
                except (ValueError, TypeError):
                    record[key] = None
            latest[(record["arm"], int(record["round_index"]))] = record
        return [latest[k] for k in sorted(latest)]

    def token_usage(self, experiment_id: str) -> Dict[str, Any]:
        cursor = self.connection.execute(
            "SELECT role, SUM(prompt_tokens) p, SUM(completion_tokens) c, "
            "SUM(seconds) s, COUNT(*) n, SUM(truncated) t FROM teacher_calls "
            "WHERE experiment_id=? GROUP BY role", (experiment_id,))
        out: Dict[str, Any] = {"by_role": {}, "total_tokens": 0, "total_seconds": 0.0,
                               "calls": 0, "truncations": 0}
        for row in cursor:
            total = int(row["p"] or 0) + int(row["c"] or 0)
            out["by_role"][row["role"]] = {
                "calls": int(row["n"] or 0), "prompt_tokens": int(row["p"] or 0),
                "completion_tokens": int(row["c"] or 0), "total_tokens": total,
                "seconds": round(float(row["s"] or 0.0), 1),
                "truncations": int(row["t"] or 0)}
            out["total_tokens"] += total
            out["total_seconds"] += float(row["s"] or 0.0)
            out["calls"] += int(row["n"] or 0)
            out["truncations"] += int(row["t"] or 0)
        out["total_seconds"] = round(out["total_seconds"], 1)
        return out

    # --------------------------------------------------------------- profile
    def profile(self, experiment_id: str, arm: Optional[str] = None
                ) -> Dict[str, Any]:
        """Section 12's empirical learning profile, with its own error bars."""
        rounds = [r for r in self.rounds(experiment_id, arm)
                  if r.get("decision") and r.get("config")]
        entries: List[Dict[str, Any]] = []
        for record in rounds:
            decision = record["decision"] or {}
            metrics = decision.get("metrics") or {}
            config = record["config"] or {}
            dataset = record["dataset"] or {}
            training = record["training"] or {}
            entries.append({
                "round_index": record["round_index"],
                "arm": record["arm"],
                "student_version": record["student_version"],
                "skill": record.get("target_category"),
                "dataset_size": int(dataset.get("size") or config.get("dataset_size") or 0),
                "effective_size": (dataset.get("diversity") or {}).get("effective_size"),
                "dataset_composition": dataset.get("composition") or {},
                "difficulty": dataset.get("difficulty") or {},
                "training": {
                    "learning_rate": (training.get("config") or {}).get("learning_rate"),
                    "epochs": (training.get("config") or {}).get("epochs"),
                    "lora_rank": (training.get("config") or {}).get("lora_rank"),
                    "lora_alpha": (training.get("config") or {}).get("lora_alpha"),
                },
                "teaching_strategy": config.get("teaching_strategy"),
                "outcome": {
                    "target_delta": (metrics.get("target") or {}).get("delta"),
                    "transfer_delta": (metrics.get("transfer") or {}).get("delta"),
                    "retention_delta": (metrics.get("retention") or {}).get("delta"),
                },
                "decision": decision.get("status"),
                "reason_codes": decision.get("reason_codes") or [],
                "cause": (record.get("attribution") or {}).get("cause"),
                "evidence_class": record.get("evidence_class", "REAL"),
            })

        observations: List[str] = []
        caution = ("Every statement below describes this checkpoint and these runs. "
                   "It is not a claim about the architecture or about small models "
                   "in general.")

        def deltas(key: str) -> List[float]:
            return [float(e["outcome"][key]) for e in entries
                    if e["outcome"].get(key) is not None]

        target = deltas("target_delta")
        transfer = deltas("transfer_delta")

        if len(entries) >= 3:
            sizes = [float(e["dataset_size"]) for e in entries if e["dataset_size"]]
            if len(sizes) >= 3 and len(target) == len(sizes):
                rho = spearman(sizes, target)
                if abs(rho) >= 0.5:
                    observations.append(
                        "dataset size and target gain correlate %s (Spearman %.2f over "
                        "%d rounds)" % ("positively" if rho > 0 else "negatively",
                                        rho, len(sizes)))
            lrs = [float(e["training"]["learning_rate"]) for e in entries
                   if e["training"].get("learning_rate")]
            rets = deltas("retention_delta")
            if len(lrs) >= 3 and len(rets) == len(lrs):
                rho = spearman(lrs, rets)
                if rho <= -0.5:
                    observations.append(
                        "higher learning rates go with larger retention loss "
                        "(Spearman %.2f over %d rounds)" % (rho, len(lrs)))
            by_strategy: Dict[str, List[float]] = {}
            for entry in entries:
                if entry["outcome"].get("target_delta") is not None:
                    by_strategy.setdefault(str(entry["teaching_strategy"]), []).append(
                        float(entry["outcome"]["target_delta"]))
            ranked = sorted(((k, mean(v), len(v)) for k, v in by_strategy.items()),
                            key=lambda t: -t[1])
            if len(ranked) >= 2 and ranked[0][2] >= 2:
                observations.append(
                    "strategy '%s' produced the largest mean target gain (%.3f over %d "
                    "rounds) ahead of '%s' (%.3f)"
                    % (ranked[0][0], ranked[0][1], ranked[0][2], ranked[1][0], ranked[1][1]))
            repeats = [e for e in entries if e["decision"] == "REPEAT"]
            if repeats:
                observations.append("%d round(s) were classified REPEAT: the direction "
                                    "was right but the intervention was too small"
                                    % len(repeats))
            saturating = [e for e in entries if "CAUSE_CAPACITY" in e["reason_codes"]]
            if saturating:
                observations.append("saturation was diagnosed in round(s) %s"
                                    % ", ".join(str(e["round_index"]) for e in saturating))
        else:
            observations.append("fewer than three completed rounds: no pattern is "
                               "stated yet")

        accepted = [e for e in entries if e["decision"] == "ACCEPT"]
        return {
            "experiment_id": experiment_id,
            "arm": arm,
            "rounds_recorded": len(entries),
            "accepted_rounds": len(accepted),
            "entries": entries,
            "observations": observations,
            "caution": caution,
            "mean_target_delta": round(mean(target), 6) if target else None,
            "sd_target_delta": round(stddev(target), 6) if len(target) > 1 else None,
            "mean_transfer_delta": round(mean(transfer), 6) if transfer else None,
            "distinct_strategies": len({e["teaching_strategy"] for e in entries}),
            "distinct_training_configs": len({
                (e["training"].get("learning_rate"), e["training"].get("epochs"),
                 e["training"].get("lora_rank")) for e in entries}),
            "evidence_classes": sorted({e["evidence_class"] for e in entries}),
        }

    # ---------------------------------------------------------- adapter chain
    def adapter_chain(self, experiment_id: str, arm: str) -> List[Dict[str, Any]]:
        """Which adapter each round started from, so a rollback has a target."""
        return [{"round_index": r["round_index"], "parent_adapter": r["parent_adapter"],
                 "adapter_id": r["adapter_id"],
                 "status": (r["decision"] or {}).get("status"),
                 "kept": bool((r["decision"] or {}).get("keep_adapter"))}
                for r in self.rounds(experiment_id, arm)]
