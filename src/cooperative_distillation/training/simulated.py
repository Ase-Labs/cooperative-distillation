"""A surrogate world in which the loop can be tested against known truth.

This backend trains nothing.  It advances the latent ability of
:class:`~cooperative_distillation.student.runner.SimulatedAbility` according to
an explicit response model, and emits the same telemetry a real trainer emits.

Why it earns its place: the algorithms in this project make claims -- that the
attribution recovers the cause, that the proposal engine walks toward better
configurations, that the decision cascade refuses underpowered rounds.  Those
claims are testable only against a world whose truth is known.  Here it is:

``effective size``   ``log1p(n_eff / 12)`` -- diminishing returns, and it uses
                     the *effective* size after duplicate collapse, so a
                     dataset of forty near-identical items teaches like six.
``difficulty match`` Gaussian around the current ability; items far above or
                     below the ability band contribute little.
``learning rate``    unimodal in ``log10(lr)`` with its peak at 1e-4; too low
                     does nothing, too high damages retention.
``epochs``           saturating, with a penalty past three.
``rank``             mild logarithmic benefit.
``transfer``         the share of the gain that reaches *sibling* categories,
                     driven by diversity and by the counterexample/transfer
                     share.  This is the quantity the whole experiment is about,
                     so the simulator makes it depend on exactly the levers the
                     protocol manipulates.
``retention``        damaged by high learning rate x epochs x narrowness.
``ceiling``          a hard cap per category, so repeated rounds saturate and
                     the "capacity limit" branch of the attribution has
                     something real to detect.
``memorisation``     when duplicate share is high, the exact structures of the
                     training targets are memorised, which inflates held-out
                     items that share that structure -- the failure mode the
                     memorisation detector exists to catch.

Every result carries ``evidence_class = "SIMULATION"``.  None of these numbers
say anything about a real model.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..algorithms.fingerprint import ast_fingerprint, signature_of
from ..algorithms.dedup import diversity_report
from ..student.runner import SimulatedAbility
from .base import TrainingBackend, TrainingConfig, TrainingResult

__all__ = ["SimulatedTrainer", "SIBLINGS"]

#: which failure categories count as neighbours for transfer purposes
SIBLINGS: Dict[str, Sequence[str]] = {
    "wrong_exception_type": ("incomplete_exception_tuple", "missing_exception_handler",
                             "bare_except"),
    "incomplete_exception_tuple": ("wrong_exception_type", "undifferentiated_handling"),
    "missing_exception_handler": ("wrong_exception_type", "bare_except"),
    "bare_except": ("wrong_exception_scope", "wrong_exception_type"),
    "wrong_exception_scope": ("bare_except", "wrong_handler_level",
                              "success_path_inside_try"),
    "undifferentiated_handling": ("incomplete_exception_tuple", "wrong_handler_level"),
    "wrong_handler_level": ("wrong_exception_scope", "undifferentiated_handling"),
    "success_path_inside_try": ("wrong_exception_scope",),
    "finally_swallows_result": ("missing_cleanup",),
    "missing_cleanup": ("finally_swallows_result",),
    "exception_type_lost": ("retry_swallows_final_error", "errors_swallowed"),
    "errors_swallowed": ("bare_except", "exception_type_lost"),
    "retry_swallows_final_error": ("exception_type_lost",),
    "assert_used_for_validation": ("missing_exception_handler",),
}


def _unit(*parts: Any) -> float:
    blob = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(blob, digest_size=8).digest(), "big") \
        / float(1 << 64)


@dataclass
class SimulatedTrainer(TrainingBackend):
    name: str = "simulated"
    evidence_class: str = "SIMULATION"

    gain_scale: float = 0.62
    transfer_base: float = 0.25
    transfer_from_diversity: float = 0.55
    retention_scale: float = 0.10
    memorisation_threshold: float = 0.22
    noise: float = 0.05
    category_of: Mapping[str, str] = field(default_factory=dict)
    ability: Optional[SimulatedAbility] = None
    #: Where the adapter is written.  A simulated adapter that exists only in
    #: memory cannot survive a process restart, which would make the resume path
    #: quietly start from the base model after an accepted round.  So it is
    #: written like a real one, and read back the same way.
    adapters_dir: str = "models/adapters"

    # ------------------------------------------------------------ persistence
    def _persist(self, state: SimulatedAbility, adapter_id: str,
                 config: TrainingConfig) -> str:
        """Write the adapter so a later process can load exactly this state."""
        import json
        from pathlib import Path

        target = Path(self.adapters_dir) / adapter_id
        try:
            target.mkdir(parents=True, exist_ok=True)
            (target / "simulated_adapter.json").write_text(
                json.dumps({"backend": self.name, "adapter_id": adapter_id,
                            "ability": state.persistable()},
                           indent=2, sort_keys=True), encoding="utf-8")
            (target / "adapter_config.json").write_text(
                json.dumps({"r": config.lora_rank, "lora_alpha": config.lora_alpha,
                            "lora_dropout": config.lora_dropout,
                            "target_modules": list(config.target_modules),
                            "peft_type": "SIMULATED"},
                           indent=2, sort_keys=True), encoding="utf-8")
            (target / "training_config.json").write_text(
                json.dumps(config.as_dict(), indent=2, sort_keys=True),
                encoding="utf-8")
        except OSError:                          # pragma: no cover - read-only disk
            return ""
        return str(target)

    @staticmethod
    def load_adapter(path: str) -> SimulatedAbility:
        """Read back what :meth:`_persist` wrote."""
        import json
        from pathlib import Path

        payload = json.loads(
            (Path(path) / "simulated_adapter.json").read_text(encoding="utf-8"))
        return SimulatedAbility.from_dict(payload["ability"])

    # ------------------------------------------------------------- responses
    @staticmethod
    def _size_response(effective: float) -> float:
        return math.log1p(max(0.0, effective) / 12.0) / math.log1p(4.0)

    @staticmethod
    def _lr_response(lr: float) -> float:
        exponent = math.log10(max(1e-9, lr))
        return math.exp(-((exponent + 4.0) ** 2) / 0.42)

    @staticmethod
    def _epoch_response(epochs: int) -> float:
        base = 1.0 - math.exp(-epochs / 1.5)
        return base * (0.85 if epochs > 3 else 1.0)

    @staticmethod
    def _rank_response(rank: int) -> float:
        return min(1.0, math.log2(max(2, rank)) / 5.0 + 0.4)

    @staticmethod
    def _difficulty_match(mean_difficulty: float, theta: float) -> float:
        # difficulty 1..4 mapped onto logits the same way the IRT helper does
        target = (mean_difficulty - 2.5) * 0.8
        return math.exp(-((target - theta) ** 2) / 1.6)

    # ----------------------------------------------------------------- train
    def train(self, rows: Sequence[Mapping[str, Any]], config: TrainingConfig, *,
              adapter_id: str, base_adapter: Any = None) -> TrainingResult:
        ability: SimulatedAbility = (base_adapter if isinstance(base_adapter, SimulatedAbility)
                                     else (self.ability or SimulatedAbility()))
        state = ability.clone(adapter_id)

        if not rows:
            path = self._persist(state, adapter_id, config)
            return TrainingResult(adapter=state, adapter_id=adapter_id,
                                  backend=self.name, config=config,
                                  evidence_class=self.evidence_class,
                                  adapter_path=path,
                                  warnings=["empty dataset: nothing changed"])

        signatures = [signature_of(str(r.get("example_id", i)),
                                   "%s\n%s" % (r.get("instruction", ""),
                                               r.get("input", "")),
                                   str(r.get("output", "")))
                      for i, r in enumerate(rows)]
        diversity = diversity_report(signatures)
        effective = diversity.effective_size
        duplicate_share = diversity.duplicate_share

        categories: Dict[str, int] = {}
        difficulties: List[float] = []
        for row in rows:
            eid = str(row.get("example_id", ""))
            category = self.category_of.get(eid, str(row.get("skill_category") or ""))
            if not category:
                category = self._guess_category(str(row.get("output") or ""))
            categories[category] = categories.get(category, 0) + 1
            difficulties.append(float(row.get("difficulty") or 2))
        mean_difficulty = math.fsum(difficulties) / len(difficulties)

        dominant = max(categories.items(), key=lambda kv: (kv[1], kv[0]))[0]
        theta_now = state.theta(dominant)

        magnitude = (self.gain_scale
                     * self._size_response(effective)
                     * self._lr_response(config.learning_rate)
                     * self._epoch_response(config.epochs)
                     * self._rank_response(config.lora_rank)
                     * self._difficulty_match(mean_difficulty, theta_now))
        jitter = (_unit("gain", adapter_id, config.seed) - 0.5) * 2.0 * self.noise
        magnitude = max(0.0, magnitude + jitter)

        # transfer share: diversity plus the counterexample/transfer proportion
        variety = max(0.0, 1.0 - diversity.mean_pairwise_similarity)
        broadening = sum(1 for r in rows
                         if str(r.get("bucket") or "") in ("counterexample", "transfer"))
        broadening_share = broadening / len(rows) if rows else 0.0
        transfer_share = min(0.95, self.transfer_base
                             + self.transfer_from_diversity * variety * 0.6
                             + 0.35 * broadening_share)

        headroom = max(0.0, state.ceiling - theta_now)
        applied = min(magnitude, headroom)
        saturated = magnitude > headroom + 1e-9

        for category, count in categories.items():
            weight = count / float(len(rows))
            state.per_category[category] = state.per_category.get(category, 0.0) \
                + applied * (0.5 + 0.5 * weight)
        for sibling in SIBLINGS.get(dominant, ()):  # transfer to neighbours
            state.per_category[sibling] = state.per_category.get(sibling, 0.0) \
                + applied * transfer_share

        # retention damage: aggressive optimisation on a narrow set
        narrowness = min(1.0, duplicate_share + max(0.0, 0.6 - variety))
        damage = (self.retention_scale
                  * (config.learning_rate / 1e-4)
                  * (config.epochs / 2.0)
                  * (0.3 + 0.7 * narrowness))
        state.general_offset = state.general_offset - damage

        # memorisation: a redundant dataset gets learned by heart
        if duplicate_share >= self.memorisation_threshold or config.epochs >= 4:
            for row in rows:
                fingerprint = ast_fingerprint(str(row.get("output") or ""))
                if fingerprint:
                    state.memorised[fingerprint] = str(row.get("output") or "")

        # ---- telemetry ----------------------------------------------------
        steps = max(1, int(math.ceil(len(rows) / max(1, config.batch_size
                                                     * config.gradient_accumulation)))
                    * config.epochs)
        start_loss = 1.85 - 0.25 * min(1.0, effective / 40.0)
        # a dataset that is easy to fit (redundant) drops faster
        fit_speed = 0.35 + 0.5 * duplicate_share + 0.4 * self._lr_response(config.learning_rate)
        curve: List[float] = []
        for step in range(steps):
            progress = (step + 1) / steps
            loss = start_loss * math.exp(-fit_speed * progress * 2.2) + 0.28
            loss += (_unit("loss", adapter_id, step) - 0.5) * 0.03
            curve.append(round(loss, 5))
        val_curve: List[float] = []
        for epoch in range(config.epochs):
            progress = (epoch + 1) / max(1, config.epochs)
            base = start_loss * math.exp(-fit_speed * progress * 1.3) + 0.34
            overfit = 0.22 * max(0.0, progress - 0.5) * (0.4 + 1.6 * narrowness)
            val_curve.append(round(base + overfit, 5))
        grad_norms = [round(0.8 + 1.6 * self._lr_response(config.learning_rate)
                            * (_unit("grad", adapter_id, i)), 4)
                      for i in range(min(steps, 24))]
        if config.learning_rate > 3e-4:
            grad_norms = [round(g * (1.0 + 2.0 * _unit("spike", adapter_id, i)), 4)
                          for i, g in enumerate(grad_norms)]

        warnings: List[str] = ["simulated backend: no model was trained"]
        if saturated:
            warnings.append("ability ceiling for %r reached; further rounds on this "
                            "category will not help" % dominant)
        if duplicate_share >= self.memorisation_threshold:
            warnings.append("redundant dataset: training targets were memorised")

        state.chain.append({"adapter_id": adapter_id,
                            "digest": state.state_digest()})
        state.history.append({
            "adapter_id": adapter_id, "dominant_category": dominant,
            "applied_gain": round(applied, 4), "transfer_share": round(transfer_share, 4),
            "retention_damage": round(damage, 4), "effective_size": round(effective, 2),
            "saturated": saturated,
        })

        return TrainingResult(
            adapter=state,
            adapter_path=self._persist(state, adapter_id, config),
            adapter_id=adapter_id,
            backend=self.name,
            config=config,
            steps=steps,
            train_loss_first=curve[0],
            train_loss_final=curve[-1],
            val_loss_first=val_curve[0] if val_curve else None,
            val_loss_final=val_curve[-1] if val_curve else None,
            loss_curve=curve,
            val_curve=val_curve,
            grad_norms=grad_norms,
            seconds=0.0,
            trainable_parameters=config.lora_rank * 4 * 2048 * 2,
            total_parameters=494_000_000,
            tokens_seen=sum(len(str(r.get("instruction", "")) + str(r.get("output", "")))
                            for r in rows) // 4 * config.epochs,
            evidence_class=self.evidence_class,
            warnings=warnings,
        )

    @staticmethod
    def _guess_category(answer: str) -> str:
        lowered = answer.lower()
        if "except:" in lowered:
            return "bare_except"
        if "finally" in lowered:
            return "missing_cleanup"
        if "raise" in lowered and "from" in lowered:
            return "exception_type_lost"
        if lowered.count("except") > 1:
            return "undifferentiated_handling"
        if "except (" in lowered:
            return "incomplete_exception_tuple"
        return "wrong_exception_type"
