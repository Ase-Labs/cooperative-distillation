"""Adaptive proposal engine: what to try in the next round, and why.

This is the "Anpassung" half of the loop.  It answers one question -- given
everything measured so far, which dataset shape and which training
configuration should round *k+1* use -- and it answers it with an explicit,
inspectable chain:

1.  **Ladder** (rounds with fewer than ``min_observations`` results).
    A pre-registered space-filling initial design.  A surrogate model fitted
    to one or two points is worse than a good prior, so it is not used.
2.  **Rule layer** keyed on the previous decision and the diagnosed cause.
    ``REVISE_TRAINING`` must not be answered by shuffling the dataset
    composition, and ``REVISE_DATA`` must not be answered by nudging the
    learning rate.  The attribution posterior therefore *masks* which
    coordinates the search is allowed to move at all.
3.  **Constrained Bayesian optimisation** over the unmasked coordinates once
    enough rounds exist: a Matern 5/2 GP on the utility, a second GP on the
    retention delta, and expected improvement multiplied by the probability
    that the retention constraint holds.
4.  **Trust region** (TuRBO-style) so the search cannot leap across the space
    after a single lucky round, and shrinks toward the incumbent after
    failures.
5.  **Thompson sampling** over the discrete teaching strategies, which are
    categorical and belong in a bandit rather than in the GP.

Every proposal carries ``source``, ``rationale`` and ``changed`` so the
round report can state plainly what moved and on what grounds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .gp import GaussianProcess
from .stats import normal_cdf, normal_pdf

__all__ = [
    "EXAMPLE_TYPES",
    "TEACHING_STRATEGIES",
    "RoundConfig",
    "Observation",
    "TrustRegionState",
    "StrategyBandit",
    "DesignSpace",
    "Proposal",
    "ProposalEngine",
]

# The four composition buckets the surrogate optimises over.  The eight
# example types of the protocol are mapped onto these buckets by the dataset
# builder; the surrogate does not need eight correlated dimensions.
EXAMPLE_TYPES = ("direct_solution", "error_correction", "counterexample", "transfer")

TEACHING_STRATEGIES = (
    "contrastive_correction",
    "minimal_pairs",
    "worked_examples",
    "counterexample_heavy",
    "transfer_bridge",
)

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


# --------------------------------------------------------------------------
# configuration object
# --------------------------------------------------------------------------

@dataclass
class RoundConfig:
    """A complete, executable specification of one micro-round."""

    dataset_size: int = 40
    composition: Dict[str, float] = field(default_factory=lambda: {
        "direct_solution": 0.25,
        "error_correction": 0.35,
        "counterexample": 0.20,
        "transfer": 0.20,
    })
    difficulty_center: float = 2.5
    difficulty_spread: float = 0.5
    learning_rate: float = 1e-4
    epochs: int = 2
    lora_rank: int = 16
    lora_alpha: int = 32
    teaching_strategy: str = "contrastive_correction"
    # knobs the surrogate does not search over; the rule layer owns them
    repeat_runs: int = 3
    max_cluster_share: float = 0.25
    min_distinct_difficulties: int = 2

    def normalised(self) -> "RoundConfig":
        total = sum(max(0.0, v) for v in self.composition.values())
        comp = ({k: max(0.0, self.composition.get(k, 0.0)) / total for k in EXAMPLE_TYPES}
                if total > 0 else {k: 1.0 / len(EXAMPLE_TYPES) for k in EXAMPLE_TYPES})
        return RoundConfig(
            dataset_size=int(self.dataset_size),
            composition=comp,
            difficulty_center=float(self.difficulty_center),
            difficulty_spread=float(self.difficulty_spread),
            learning_rate=float(self.learning_rate),
            epochs=int(self.epochs),
            lora_rank=int(self.lora_rank),
            lora_alpha=int(self.lora_alpha),
            teaching_strategy=self.teaching_strategy,
            repeat_runs=int(self.repeat_runs),
            max_cluster_share=float(self.max_cluster_share),
            min_distinct_difficulties=int(self.min_distinct_difficulties),
        )

    def counts(self) -> Dict[str, int]:
        """Integer example counts per bucket, summing exactly to dataset_size."""
        cfg = self.normalised()
        raw = {k: cfg.composition[k] * cfg.dataset_size for k in EXAMPLE_TYPES}
        base = {k: int(math.floor(v)) for k, v in raw.items()}
        remainder = cfg.dataset_size - sum(base.values())
        order = sorted(EXAMPLE_TYPES, key=lambda k: (-(raw[k] - base[k]), k))
        for i in range(remainder):
            base[order[i % len(order)]] += 1
        return base

    def as_dict(self) -> Dict[str, object]:
        d = asdict(self.normalised())
        d["composition"] = {k: round(v, 4) for k, v in d["composition"].items()}
        d["learning_rate"] = float("%.3g" % d["learning_rate"])
        d["counts"] = self.counts()
        return d

    def diff(self, other: "RoundConfig") -> Dict[str, Dict[str, object]]:
        a, b = self.normalised(), other.normalised()
        out: Dict[str, Dict[str, object]] = {}
        for key in ("dataset_size", "difficulty_center", "difficulty_spread",
                    "learning_rate", "epochs", "lora_rank", "lora_alpha",
                    "teaching_strategy", "repeat_runs", "max_cluster_share"):
            va, vb = getattr(a, key), getattr(b, key)
            if isinstance(va, float):
                if abs(va - vb) > 1e-9:
                    out[key] = {"from": va, "to": vb}
            elif va != vb:
                out[key] = {"from": va, "to": vb}
        for k in EXAMPLE_TYPES:
            if abs(a.composition[k] - b.composition[k]) > 1e-6:
                out["composition." + k] = {"from": round(a.composition[k], 4),
                                           "to": round(b.composition[k], 4)}
        return out


@dataclass
class Observation:
    """One completed round, as the proposal engine sees it."""

    config: RoundConfig
    target_delta: float
    transfer_delta: float
    retention_delta: float
    decision: str = "INCONCLUSIVE"
    round_id: str = ""
    valid: bool = True          # False for invalidated rounds (leakage etc.)
    notes: str = ""

    def utility(self, w_target: float = 0.5, w_transfer: float = 0.5) -> float:
        return w_target * self.target_delta + w_transfer * self.transfer_delta


# --------------------------------------------------------------------------
# design space
# --------------------------------------------------------------------------

class DesignSpace:
    """Bijection between :class:`RoundConfig` and the unit cube.

    Bounds come from the experiment configuration so that the search can
    never propose something the protocol forbids (for example more than
    ``examples_per_round.maximum`` examples).
    """

    #: Coordinates whose value changes the *shape* of a LoRA adapter.  Once a
    #: round continues from a parent adapter these cannot move: PEFT would keep
    #: training the parent's rank while the report claimed the new one.
    STRUCTURAL_COORDS = ("log2_rank", "alpha_ratio")

    #: coordinate name -> (block, transform)
    COORDS = (
        ("dataset_size", "data"),
        ("mix_direct", "data"),
        ("mix_error_correction", "data"),
        ("mix_counterexample", "data"),
        ("difficulty_center", "data"),
        ("difficulty_spread", "data"),
        ("log10_lr", "training"),
        ("epochs", "training"),
        ("log2_rank", "training"),
        ("alpha_ratio", "training"),
    )

    def __init__(self, size_min: int = 20, size_max: int = 60,
                 lr_min: float = 1e-5, lr_max: float = 5e-4,
                 epochs_min: int = 1, epochs_max: int = 4,
                 rank_min: int = 4, rank_max: int = 32,
                 alpha_ratio_min: float = 1.0, alpha_ratio_max: float = 4.0,
                 difficulty_min: float = 1.0, difficulty_max: float = 4.0):
        self.size_min, self.size_max = int(size_min), int(size_max)
        self.lr_min, self.lr_max = float(lr_min), float(lr_max)
        self.epochs_min, self.epochs_max = int(epochs_min), int(epochs_max)
        self.rank_min, self.rank_max = int(rank_min), int(rank_max)
        self.alpha_min, self.alpha_max = float(alpha_ratio_min), float(alpha_ratio_max)
        self.diff_min, self.diff_max = float(difficulty_min), float(difficulty_max)

    # ------------------------------------------------------------------ dims
    @property
    def dim(self) -> int:
        return len(self.COORDS)

    def block_mask(self, blocks: Iterable[str], *,
                   frozen: Iterable[str] = ()) -> List[bool]:
        allowed = set(blocks)
        locked = set(frozen)
        return [block in allowed and name not in locked
                for name, block in self.COORDS]

    # ------------------------------------------------------------- transform
    @staticmethod
    def _lin(value: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return min(1.0, max(0.0, (value - lo) / (hi - lo)))

    @staticmethod
    def _unlin(unit: float, lo: float, hi: float) -> float:
        return lo + min(1.0, max(0.0, unit)) * (hi - lo)

    def encode(self, cfg: RoundConfig) -> List[float]:
        c = cfg.normalised()
        # stick-breaking on the simplex keeps the encoding a bijection
        p = [c.composition[k] for k in EXAMPLE_TYPES]
        rest = 1.0
        sticks: List[float] = []
        for i in range(3):
            sticks.append(0.0 if rest <= 1e-12 else min(1.0, max(0.0, p[i] / rest)))
            rest -= p[i]
        return [
            self._lin(c.dataset_size, self.size_min, self.size_max),
            sticks[0], sticks[1], sticks[2],
            self._lin(c.difficulty_center, self.diff_min, self.diff_max),
            min(1.0, max(0.0, c.difficulty_spread)),
            self._lin(math.log10(max(1e-9, c.learning_rate)),
                      math.log10(self.lr_min), math.log10(self.lr_max)),
            self._lin(c.epochs, self.epochs_min, self.epochs_max),
            self._lin(math.log2(max(1, c.lora_rank)),
                      math.log2(self.rank_min), math.log2(self.rank_max)),
            self._lin(c.lora_alpha / max(1, c.lora_rank), self.alpha_min, self.alpha_max),
        ]

    def decode(self, unit: Sequence[float], template: Optional[RoundConfig] = None
               ) -> RoundConfig:
        u = [min(1.0, max(0.0, float(v))) for v in unit]
        rest = 1.0
        p: List[float] = []
        for i in range(3):
            share = rest * u[1 + i]
            p.append(share)
            rest -= share
        p.append(max(0.0, rest))
        size = int(round(self._unlin(u[0], self.size_min, self.size_max)))
        lr = 10.0 ** self._unlin(u[6], math.log10(self.lr_min), math.log10(self.lr_max))
        epochs = int(round(self._unlin(u[7], self.epochs_min, self.epochs_max)))
        rank_pow = self._unlin(u[8], math.log2(self.rank_min), math.log2(self.rank_max))
        rank = int(2 ** int(round(rank_pow)))
        rank = min(self.rank_max, max(self.rank_min, rank))
        ratio = self._unlin(u[9], self.alpha_min, self.alpha_max)
        alpha = int(round(rank * ratio))
        base = template or RoundConfig()
        return RoundConfig(
            dataset_size=max(self.size_min, min(self.size_max, size)),
            composition={EXAMPLE_TYPES[i]: p[i] for i in range(4)},
            difficulty_center=round(self._unlin(u[4], self.diff_min, self.diff_max), 3),
            difficulty_spread=round(u[5], 3),
            learning_rate=float("%.3g" % lr),
            epochs=max(self.epochs_min, min(self.epochs_max, epochs)),
            lora_rank=rank,
            lora_alpha=max(rank, alpha),
            teaching_strategy=base.teaching_strategy,
            repeat_runs=base.repeat_runs,
            max_cluster_share=base.max_cluster_share,
            min_distinct_difficulties=base.min_distinct_difficulties,
        ).normalised()


# --------------------------------------------------------------------------
# trust region
# --------------------------------------------------------------------------

@dataclass
class TrustRegionState:
    """TuRBO-style trust region over the unit cube."""

    radius: float = 0.35
    radius_min: float = 0.05
    radius_max: float = 0.8
    success_streak: int = 0
    failure_streak: int = 0
    success_tolerance: int = 2
    failure_tolerance: int = 2
    restarts: int = 0

    def update(self, improved: bool) -> str:
        """Record a round outcome; returns the action taken."""
        if improved:
            self.success_streak += 1
            self.failure_streak = 0
            if self.success_streak >= self.success_tolerance:
                self.radius = min(self.radius_max, self.radius * 2.0)
                self.success_streak = 0
                return "expanded"
            return "kept"
        self.failure_streak += 1
        self.success_streak = 0
        if self.failure_streak >= self.failure_tolerance:
            self.radius = self.radius * 0.5
            self.failure_streak = 0
            if self.radius < self.radius_min:
                self.radius = self.radius_max * 0.5
                self.restarts += 1
                return "restarted"
            return "shrunk"
        return "kept"

    def as_dict(self) -> Dict[str, object]:
        return {"radius": round(self.radius, 4), "restarts": self.restarts,
                "success_streak": self.success_streak,
                "failure_streak": self.failure_streak}


# --------------------------------------------------------------------------
# categorical bandit over teaching strategies
# --------------------------------------------------------------------------

@dataclass
class StrategyBandit:
    """Thompson sampling with a Normal-Inverse-Gamma posterior per strategy.

    A strategy is a categorical choice with a continuous, noisy reward
    (realised utility).  With five rounds the estimator must be able to act
    on a single observation without collapsing onto it, which is what the
    NIG prior provides.
    """

    strategies: Sequence[str] = TEACHING_STRATEGIES
    m0: float = 0.0
    kappa0: float = 1.0
    a0: float = 1.5
    b0: float = 0.02
    rewards: Dict[str, List[float]] = field(default_factory=dict)

    def observe(self, strategy: str, reward: float) -> None:
        self.rewards.setdefault(strategy, []).append(float(reward))

    def posterior(self, strategy: str) -> Dict[str, float]:
        xs = self.rewards.get(strategy, [])
        n = len(xs)
        if n == 0:
            return {"m": self.m0, "kappa": self.kappa0, "a": self.a0, "b": self.b0,
                    "n": 0}
        xbar = math.fsum(xs) / n
        ss = math.fsum((x - xbar) ** 2 for x in xs)
        kappa = self.kappa0 + n
        m = (self.kappa0 * self.m0 + n * xbar) / kappa
        a = self.a0 + n / 2.0
        b = self.b0 + 0.5 * ss + (self.kappa0 * n * (xbar - self.m0) ** 2) / (2.0 * kappa)
        return {"m": m, "kappa": kappa, "a": a, "b": b, "n": n}

    def sample(self, strategy: str, rng: random.Random) -> float:
        p = self.posterior(strategy)
        # sigma^2 ~ InvGamma(a, b);  mu ~ N(m, sigma^2 / kappa)
        g = rng.gammavariate(p["a"], 1.0 / max(1e-9, p["b"]))
        sigma2 = 1.0 / max(1e-12, g)
        return rng.gauss(p["m"], math.sqrt(sigma2 / max(1e-9, p["kappa"])))

    def choose(self, seed: int) -> Tuple[str, Dict[str, float]]:
        rng = random.Random(seed)
        draws = {s: self.sample(s, rng) for s in self.strategies}
        best = max(self.strategies, key=lambda s: (draws[s], -len(self.rewards.get(s, []))))
        return best, {s: round(v, 6) for s, v in draws.items()}

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {s: {"pulls": len(self.rewards.get(s, [])),
                    "mean_reward": round(math.fsum(self.rewards[s]) / len(self.rewards[s]), 6)
                    if self.rewards.get(s) else 0.0}
                for s in self.strategies}


# --------------------------------------------------------------------------
# candidate generation
# --------------------------------------------------------------------------

def _radical_inverse(index: int, base: int) -> float:
    out = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        out += (i % base) * f
        i //= base
        f /= base
    return out


def halton(count: int, dim: int, skip: int = 17) -> List[List[float]]:
    """Deterministic Halton point set -- reproducible, no RNG state."""
    return [[_radical_inverse(i + skip, _PRIMES[d % len(_PRIMES)]) for d in range(dim)]
            for i in range(count)]


def _expected_improvement(mu: float, var: float, best: float, xi: float = 0.001) -> float:
    sd = math.sqrt(max(1e-12, var))
    if sd < 1e-9:
        return max(0.0, mu - best - xi)
    z = (mu - best - xi) / sd
    return (mu - best - xi) * normal_cdf(z) + sd * normal_pdf(z)


# --------------------------------------------------------------------------
# proposal
# --------------------------------------------------------------------------

@dataclass
class Proposal:
    config: RoundConfig
    source: str
    rationale: List[str]
    changed: Dict[str, Dict[str, object]]
    searched_blocks: List[str]
    acquisition: Optional[float] = None
    predicted_utility: Optional[float] = None
    predicted_retention: Optional[float] = None
    feasibility: Optional[float] = None
    trust_region: Dict[str, object] = field(default_factory=dict)
    structural_frozen: bool = False
    strategy_draws: Dict[str, float] = field(default_factory=dict)
    surrogate: Dict[str, object] = field(default_factory=dict)
    advice: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "config": self.config.as_dict(),
            "source": self.source,
            "rationale": self.rationale,
            "changed": self.changed,
            "searched_blocks": self.searched_blocks,
            "acquisition": None if self.acquisition is None else round(self.acquisition, 8),
            "predicted_utility": None if self.predicted_utility is None
            else round(self.predicted_utility, 6),
            "predicted_retention_delta": None if self.predicted_retention is None
            else round(self.predicted_retention, 6),
            "feasibility_probability": None if self.feasibility is None
            else round(self.feasibility, 4),
            "trust_region": self.trust_region,
            "structural_frozen": self.structural_frozen,
            "strategy_draws": self.strategy_draws,
            "surrogate": self.surrogate,
            "advice": self.advice,
        }


class ProposalEngine:
    """Produces the next :class:`RoundConfig` from the accumulated history."""

    def __init__(
        self,
        space: Optional[DesignSpace] = None,
        *,
        retention_margin: float = 0.02,
        w_target: float = 0.5,
        w_transfer: float = 0.5,
        min_observations: int = 3,
        candidates: int = 512,
        trust_region: Optional[TrustRegionState] = None,
        bandit: Optional[StrategyBandit] = None,
        loo_rmse_gate: float = 0.6,
    ):
        self.space = space or DesignSpace()
        self.retention_margin = float(retention_margin)
        self.w_target = float(w_target)
        self.w_transfer = float(w_transfer)
        self.min_observations = int(min_observations)
        self.candidates = int(candidates)
        self.tr = trust_region or TrustRegionState()
        self.bandit = bandit or StrategyBandit()
        self.loo_rmse_gate = float(loo_rmse_gate)

    # ------------------------------------------------------------ the ladder
    def ladder(self, index: int) -> RoundConfig:
        """Pre-registered space-filling initial design (three points)."""
        rungs = [
            RoundConfig(dataset_size=40, difficulty_center=2.5, difficulty_spread=0.5,
                        learning_rate=1e-4, epochs=2, lora_rank=16, lora_alpha=32,
                        composition={"direct_solution": 0.25, "error_correction": 0.35,
                                     "counterexample": 0.20, "transfer": 0.20}),
            RoundConfig(dataset_size=24, difficulty_center=2.0, difficulty_spread=0.3,
                        learning_rate=2e-4, epochs=3, lora_rank=8, lora_alpha=16,
                        composition={"direct_solution": 0.15, "error_correction": 0.50,
                                     "counterexample": 0.20, "transfer": 0.15}),
            RoundConfig(dataset_size=56, difficulty_center=3.0, difficulty_spread=0.8,
                        learning_rate=5e-5, epochs=2, lora_rank=32, lora_alpha=64,
                        composition={"direct_solution": 0.20, "error_correction": 0.25,
                                     "counterexample": 0.25, "transfer": 0.30}),
        ]
        return rungs[min(index, len(rungs) - 1)].normalised()

    # ---------------------------------------------------------- block masking
    @staticmethod
    def blocks_for(decision: str, cause: str) -> Tuple[List[str], List[str]]:
        """Which coordinate blocks may move, and why.

        This is the coupling between diagnosis and search that keeps the
        experiment interpretable: a training problem is answered with
        training moves only.
        """
        decision = (decision or "").upper()
        cause = (cause or "").lower()
        if decision == "REPEAT":
            return ["training"], ["repeat: keep the dataset, extend the intervention"]
        if decision == "ROLLBACK":
            return ["training"], ["rollback: shrink the intervention before touching data"]
        if decision == "REVISE_DATA" or cause == "data":
            return ["data"], ["cause=data: only dataset coordinates are unlocked"]
        if decision == "REVISE_TRAINING" or cause == "training":
            return ["training"], ["cause=training: only training coordinates are unlocked"]
        if cause == "measurement":
            return [], ["cause=measurement: configuration frozen, measurement strengthened"]
        if cause == "capacity":
            return ["data"], ["cause=capacity: decompose the skill, data coordinates only"]
        return ["data", "training"], ["no dominant cause: full space searched"]

    # ------------------------------------------------------------- rule layer
    def _rule_adjust(self, cfg: RoundConfig, decision: str, cause: str,
                     signals: Mapping[str, float],
                     structural_frozen: bool = False
                     ) -> Tuple[RoundConfig, List[str]]:
        out = RoundConfig(**{**asdict(cfg.normalised())})
        notes: List[str] = []
        decision = (decision or "").upper()
        cause = (cause or "").lower()

        if decision == "REPEAT":
            out.epochs = min(self.space.epochs_max, cfg.epochs + 1)
            notes.append("REPEAT: epochs %d -> %d, dataset unchanged"
                         % (cfg.epochs, out.epochs))
        elif decision == "ROLLBACK":
            out.learning_rate = max(self.space.lr_min, cfg.learning_rate * 0.5)
            out.epochs = max(self.space.epochs_min, cfg.epochs - 1)
            notes.append("ROLLBACK: learning rate halved, one epoch removed")
        elif cause == "training":
            if signals.get("train_loss_drop", 0.0) < 0.05:
                out.learning_rate = min(self.space.lr_max, cfg.learning_rate * 2.0)
                if structural_frozen:
                    notes.append("training loss barely moved: learning rate doubled "
                                 "(rank stays frozen inside the adapter chain)")
                else:
                    out.lora_rank = min(self.space.rank_max, cfg.lora_rank * 2)
                    out.lora_alpha = out.lora_rank * 2
                    notes.append("training loss barely moved: learning rate and "
                                 "rank doubled")
            else:
                out.epochs = min(self.space.epochs_max, cfg.epochs + 1)
                notes.append("training signal present but weak: one more epoch")
        elif cause == "data":
            out.dataset_size = min(self.space.size_max, int(round(cfg.dataset_size * 1.25)))
            comp = dict(out.composition)
            comp["counterexample"] = comp.get("counterexample", 0.2) + 0.10
            comp["transfer"] = comp.get("transfer", 0.2) + 0.10
            comp["direct_solution"] = max(0.05, comp.get("direct_solution", 0.25) - 0.20)
            out.composition = comp
            out.max_cluster_share = max(0.10, cfg.max_cluster_share - 0.05)
            out.difficulty_spread = min(1.0, cfg.difficulty_spread + 0.2)
            notes.append("cause=data: more counterexamples and transfer items, "
                         "tighter duplicate ceiling, wider difficulty band")
        elif cause == "measurement":
            out.repeat_runs = min(7, cfg.repeat_runs + 2)
            notes.append("cause=measurement: repeat runs %d -> %d, configuration frozen"
                         % (cfg.repeat_runs, out.repeat_runs))
        elif cause == "capacity":
            out.difficulty_center = max(self.space.diff_min, cfg.difficulty_center - 0.75)
            comp = dict(out.composition)
            comp["error_correction"] = comp.get("error_correction", 0.35) + 0.15
            comp["transfer"] = max(0.05, comp.get("transfer", 0.2) - 0.10)
            out.composition = comp
            notes.append("cause=capacity: easier sub-skill first, transfer share reduced")
        return out.normalised(), notes

    # ---------------------------------------------------------------- the BO
    def _bo(self, observations: Sequence[Observation], mask: Sequence[bool],
            incumbent: RoundConfig, seed: int
            ) -> Optional[Tuple[RoundConfig, Dict[str, object]]]:
        valid = [o for o in observations if o.valid]
        if len(valid) < self.min_observations:
            return None
        xs = [self.space.encode(o.config) for o in valid]
        ys = [o.utility(self.w_target, self.w_transfer) for o in valid]
        rs = [o.retention_delta for o in valid]

        gp_u = GaussianProcess(self.space.dim).fit(xs, ys)
        gp_r = GaussianProcess(self.space.dim).fit(xs, rs)
        loo = gp_u.loo_rmse()
        spread = max(ys) - min(ys)
        if loo is not None and spread > 1e-9 and loo > self.loo_rmse_gate * spread:
            return None  # surrogate is not informative yet

        centre = self.space.encode(incumbent)
        radius = self.tr.radius
        raw = halton(self.candidates, self.space.dim, skip=17 + 7 * seed % 997)
        cand: List[List[float]] = []
        for point in raw:
            c = list(centre)
            for d in range(self.space.dim):
                if mask[d]:
                    c[d] = min(1.0, max(0.0, centre[d] + (point[d] - 0.5) * 2.0 * radius))
            cand.append(c)
        # deterministic coordinate moves keep the report readable
        for d in range(self.space.dim):
            if not mask[d]:
                continue
            for step in (-radius, -radius / 2.0, radius / 2.0, radius):
                c = list(centre)
                c[d] = min(1.0, max(0.0, centre[d] + step))
                cand.append(c)

        best_feasible = max((y for y, r in zip(ys, rs) if r >= -self.retention_margin),
                            default=max(ys))
        scored: List[Tuple[float, List[float], float, float, float]] = []
        for c in cand:
            mu, var = gp_u.predict(c)
            mr, vr = gp_r.predict(c)
            sd_r = math.sqrt(max(1e-12, vr))
            feas = 1.0 - normal_cdf((-self.retention_margin - mr) / sd_r)
            ei = _expected_improvement(mu, var, best_feasible)
            scored.append((ei * feas, c, mu, mr, feas))
        scored.sort(key=lambda t: -t[0])
        acq, point, mu, mr, feas = scored[0]
        cfg = self.space.decode(point, template=incumbent)
        info = {
            "acquisition": acq,
            "predicted_utility": mu,
            "predicted_retention": mr,
            "feasibility": feas,
            "surrogate": {
                "utility_gp": gp_u.diagnostics(),
                "retention_gp": gp_r.diagnostics(),
                "loo_rmse": None if loo is None else round(loo, 6),
                "observations_used": len(valid),
                "best_feasible_utility": round(best_feasible, 6),
                "candidates_scored": len(cand),
            },
        }
        return cfg, info

    # -------------------------------------------------------------- interface
    def propose(
        self,
        observations: Sequence[Observation],
        *,
        last_decision: str = "",
        cause: str = "",
        signals: Optional[Mapping[str, float]] = None,
        target_difficulty: Optional[float] = None,
        seed: int = 1,
        advice: Optional[Sequence[str]] = None,
        structural_frozen: bool = False,
        frozen_structure: Optional[Mapping[str, Any]] = None,
    ) -> Proposal:
        signals = dict(signals or {})
        rationale: List[str] = []
        blocks, block_notes = self.blocks_for(last_decision, cause)
        rationale.extend(block_notes)
        frozen = self.space.STRUCTURAL_COORDS if structural_frozen else ()
        mask = self.space.block_mask(blocks, frozen=frozen)
        if structural_frozen:
            rationale.append(
                "rank and alpha are frozen: this round continues an existing "
                "adapter, and PEFT would keep training the parent's structure "
                "while the report claimed the new one")

        valid = [o for o in observations if o.valid]
        if not valid:
            cfg = self.ladder(0)
            rationale.append("no completed round yet: rung 1 of the pre-registered ladder")
            source = "ladder"
            info: Dict[str, object] = {}
            incumbent = cfg
        else:
            feasible = [o for o in valid if o.retention_delta >= -self.retention_margin]
            pool = feasible or valid
            incumbent = max(pool, key=lambda o: o.utility(self.w_target, self.w_transfer)).config
            bo = self._bo(valid, mask, incumbent, seed) if blocks else None
            if bo is not None:
                cfg, info = bo
                source = "constrained_bayesian_optimisation"
                rationale.append(
                    "surrogate over %d rounds; expected improvement weighted by "
                    "P(retention >= -%.3f) = %.2f"
                    % (info["surrogate"]["observations_used"], self.retention_margin,
                       info["feasibility"]))
            else:
                cfg, notes = self._rule_adjust(incumbent, last_decision, cause,
                                               signals, structural_frozen)
                rationale.extend(notes)
                if len(valid) < self.min_observations and not notes:
                    cfg = self.ladder(len(valid))
                    rationale.append("rung %d of the pre-registered ladder" % (len(valid) + 1))
                    source = "ladder"
                else:
                    source = "rule_layer"
                info = {}

        # difficulty target from the ability model overrides the search on that axis
        if target_difficulty is not None and "data" in blocks:
            before = cfg.difficulty_center
            cfg = RoundConfig(**{**asdict(cfg), "difficulty_center": float(target_difficulty)})
            cfg = cfg.normalised()
            rationale.append("difficulty centre %.2f -> %.2f from the ability model "
                             "(zone of proximal development)" % (before, target_difficulty))

        # structural parameters are pinned to the parent adapter, not to the
        # incumbent configuration -- those can differ after a rollback
        if structural_frozen:
            pinned = dict(frozen_structure or {})
            rank = int(pinned.get("lora_rank") or incumbent.lora_rank)
            alpha = int(pinned.get("lora_alpha") or incumbent.lora_alpha)
            cfg = RoundConfig(**{**asdict(cfg), "lora_rank": rank,
                                 "lora_alpha": alpha}).normalised()

        # categorical strategy from the bandit
        strategy, draws = self.bandit.choose(seed=seed * 7919 + 13)
        cfg = RoundConfig(**{**asdict(cfg), "teaching_strategy": strategy}).normalised()
        rationale.append("teaching strategy '%s' by Thompson sampling" % strategy)

        return Proposal(
            config=cfg,
            source=source,
            rationale=rationale,
            changed=incumbent.diff(cfg) if valid else {},
            searched_blocks=list(blocks),
            acquisition=info.get("acquisition"),
            predicted_utility=info.get("predicted_utility"),
            predicted_retention=info.get("predicted_retention"),
            feasibility=info.get("feasibility"),
            trust_region=self.tr.as_dict(),
            structural_frozen=bool(structural_frozen),
            strategy_draws=draws,
            surrogate=info.get("surrogate", {}),
            advice=list(advice or []),
        )

    # ------------------------------------------------------------ bookkeeping
    def register(self, observation: Observation) -> str:
        """Feed a completed round back into bandit and trust region."""
        utility = observation.utility(self.w_target, self.w_transfer)
        self.bandit.observe(observation.config.teaching_strategy, utility)
        improved = observation.decision.upper() in ("ACCEPT", "REPEAT")
        return self.tr.update(improved)
