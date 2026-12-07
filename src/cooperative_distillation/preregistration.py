"""Pre-registration of the success criteria.

Plan section 17, rule 9: the teacher models may not change the success
thresholds during a run.  In practice the more likely offender is not a model
but a human at 2am who nudges ``minimum_transfer_gain`` from 0.03 to 0.01 and
forgets.  Both are handled the same way.

Before round 1 the thresholds, pool sizes, pool fingerprints, seeds and the
student checkpoint identity are written once and hashed.  Every later round
recomputes the hash and compares.  A mismatch does not raise -- it is recorded
and turns the round's decision into ``REVISE_DATA`` with the
``PREREGISTRATION_MISMATCH`` code, because a silently failing guard is worse
than a loud one and a crash would tempt someone to delete the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .artifacts import RunStore, canonical_json, sha256_json

__all__ = ["Preregistration", "freeze", "check"]

FILENAME = "preregistration.json"


@dataclass
class Preregistration:
    experiment_id: str
    target_skill: str
    thresholds: Dict[str, Any]
    pool_sizes: Dict[str, int]
    pool_digests: Dict[str, str]
    student: Dict[str, Any]
    teachers: Dict[str, Any]
    training_defaults: Dict[str, Any]
    seeds: Dict[str, int]
    max_rounds: int
    control_arms: List[str]
    created_at: str = ""
    schema: str = "cooperative-distillation-preregistration-v1"
    digest: str = ""

    def payload(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("digest", None)
        return d

    def compute_digest(self) -> str:
        return sha256_json(self.payload())

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["digest"] = self.digest or self.compute_digest()
        return d


def freeze(store: RunStore, prereg: Preregistration) -> Preregistration:
    """Write the pre-registration once.  Refuses to overwrite."""
    prereg.digest = prereg.compute_digest()
    if store.exists(FILENAME):
        existing = store.read_json(FILENAME)
        if existing.get("digest") != prereg.digest:
            raise FileExistsError(
                "a different pre-registration already exists for this run "
                "(%s != %s); start a new experiment id instead of changing the "
                "criteria mid-run" % (existing.get("digest", "")[:12],
                                      prereg.digest[:12]))
        return prereg
    store.write_json(FILENAME, prereg.as_dict(), kind="json",
                     note="frozen success criteria")
    return prereg


def check(store: RunStore, live_thresholds: Mapping[str, Any],
          *, live_pool_digests: Optional[Mapping[str, str]] = None
          ) -> Dict[str, Any]:
    """Compare the criteria in use against the frozen ones."""
    if not store.exists(FILENAME):
        return {"ok": False, "reason": "no pre-registration found",
                "differences": [], "digest": None}
    frozen = store.read_json(FILENAME)
    diffs: List[Dict[str, Any]] = []
    frozen_th = frozen.get("thresholds", {}) or {}
    for key in sorted(set(frozen_th) | set(live_thresholds)):
        a, b = frozen_th.get(key), live_thresholds.get(key)
        if isinstance(a, float) and isinstance(b, float):
            if abs(a - b) > 1e-12:
                diffs.append({"field": "thresholds.%s" % key, "frozen": a, "live": b})
        elif a != b:
            diffs.append({"field": "thresholds.%s" % key, "frozen": a, "live": b})
    if live_pool_digests is not None:
        frozen_pools = frozen.get("pool_digests", {}) or {}
        for pool in sorted(set(frozen_pools) | set(live_pool_digests)):
            a, b = frozen_pools.get(pool), live_pool_digests.get(pool)
            if a != b:
                diffs.append({"field": "pool_digests.%s" % pool, "frozen": a, "live": b})
    # recompute the frozen digest to catch edits to the file itself
    body = dict(frozen)
    stored_digest = body.pop("digest", None)
    recomputed = sha256_json(body)
    tampered = stored_digest != recomputed
    if tampered:
        diffs.append({"field": "preregistration.digest", "frozen": stored_digest,
                      "live": recomputed})
    return {
        "ok": not diffs,
        "reason": "" if not diffs else "criteria in use differ from the frozen set",
        "differences": diffs,
        "digest": stored_digest,
        "recomputed_digest": recomputed,
        "file_tampered": tampered,
    }
