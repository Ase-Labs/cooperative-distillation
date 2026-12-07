"""Measuring the student: repeated runs, executed code, item-level records.

Three choices here decide whether the later statistics mean anything.

**Repeats, not a single pass.**  A small model at temperature 0.2 does not give
the same answer twice.  Every pool is run ``repeat_runs`` times with different
seeds and the per-item score is the mean over repeats.  The spread across
repeats becomes the stability signal that the decision cascade uses to say
"the measurement moved, not the model".

**Item-level storage.**  Aggregate pass rates cannot be compared with a paired
test.  Every item's outcome is kept for every seed, which is what makes the
paired bootstrap, McNemar and the decisive-item analysis possible afterwards.

**An unusable answer scores zero.**  No code extracted, does not parse, wrong
entry point, timeout -- all zero, none of them skipped.  Skipping would quietly
raise the score of exactly the model that answers worst.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from ..algorithms.stats import mean, stability, stddev, wilson_interval
from ..sandbox.runner import ExecutionResult, SandboxRunner
from ..student.runner import Student, StudentAnswer
from ..tasks.model import Task

__all__ = ["ItemRecord", "PoolResult", "EvaluationEngine"]


@dataclass
class ItemRecord:
    task_id: str
    seed: int
    score: float
    passed: bool
    status: str
    failed_tests: List[str]
    exception_types: List[str]
    extraction_strategy: str
    parses: bool
    has_entry_point: bool
    latency_seconds: float
    tokens: int
    answer: str = ""
    code: str = ""

    def as_dict(self, *, include_text: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "task_id": self.task_id, "seed": self.seed,
            "score": round(self.score, 6), "passed": self.passed,
            "status": self.status, "failed_tests": self.failed_tests,
            "exception_types": self.exception_types,
            "extraction_strategy": self.extraction_strategy,
            "parses": self.parses, "has_entry_point": self.has_entry_point,
            "latency_seconds": round(self.latency_seconds, 4), "tokens": self.tokens,
        }
        if include_text:
            out["answer"] = self.answer
            out["code"] = self.code
        return out


@dataclass
class PoolResult:
    pool: str
    slice: str
    task_ids: List[str]
    per_seed: Dict[int, List[float]]          # seed -> score per task (aligned)
    item_scores: List[float]                  # mean test-pass fraction over seeds
    item_binary: List[float]                  # 1.0 if the majority of seeds solved it
    item_solved: List[float]                  # share of seeds that solved it outright
    records: List[ItemRecord]
    student_version: str
    repeats: int
    seconds: float = 0.0
    #: which weights produced these numbers.  A version string is not enough:
    #: base, base+adapter and a rolled-back state all report ``student-v0.0``.
    student_state_id: str = ""
    student_state: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ views
    @property
    def pass_rate(self) -> float:
        """Primary metric: the share of attempts that solved the task outright.

        All-or-nothing per attempt, averaged over the repeat runs -- the usual
        pass@1 estimator from k samples.  Partial test credit stays in
        ``item_scores`` for diagnosis but never drives a decision: a function
        that passes four of five tests is not fixed, and scoring it 0.8 would let
        a round succeed without repairing anything.  Averaging over attempts
        rather than taking a majority vote also keeps the paired variance small,
        which is what makes a modest effect detectable at these pool sizes.
        """
        return mean(self.item_solved)

    @property
    def partial_credit_rate(self) -> float:
        return mean(self.item_scores)

    def wilson(self, confidence: float = 0.95):
        return wilson_interval(math.fsum(self.item_solved), len(self.item_solved),
                               confidence)

    def stability(self) -> Dict[str, float]:
        return stability(list(self.per_seed.values()))

    def by_task(self) -> Dict[str, float]:
        return {tid: self.item_solved[i] for i, tid in enumerate(self.task_ids)}

    def by_task_partial(self) -> Dict[str, float]:
        return {tid: self.item_scores[i] for i, tid in enumerate(self.task_ids)}

    def failure_records(self, seed: Optional[int] = None) -> List[ItemRecord]:
        rows = [r for r in self.records if not r.passed]
        if seed is not None:
            rows = [r for r in rows if r.seed == seed]
        return rows

    def category_scores(self, tasks: Mapping[str, Task]) -> Dict[str, float]:
        buckets: Dict[str, List[float]] = {}
        for i, tid in enumerate(self.task_ids):
            task = tasks.get(tid)
            if task is None:
                continue
            buckets.setdefault(task.failure_category or task.family, []).append(
                self.item_solved[i])
        return {k: round(mean(v), 6) for k, v in sorted(buckets.items())}

    def extraction_summary(self) -> Dict[str, Any]:
        strategies: Dict[str, int] = {}
        unusable = 0
        for record in self.records:
            strategies[record.extraction_strategy] = \
                strategies.get(record.extraction_strategy, 0) + 1
            if not record.parses or not record.has_entry_point:
                unusable += 1
        return {"strategies": dict(sorted(strategies.items())),
                "unusable_answers": unusable,
                "unusable_share": round(unusable / len(self.records), 4)
                if self.records else 0.0}

    def as_dict(self) -> Dict[str, Any]:
        return {
            "pool": self.pool,
            "slice": self.slice,
            "student_version": self.student_version,
            "student_state_id": self.student_state_id,
            "student_state": self.student_state,
            "items": len(self.task_ids),
            "repeats": self.repeats,
            "pass_rate": round(self.pass_rate, 6),
            "pass_rate_wilson95": [round(v, 4) for v in self.wilson()],
            "majority_pass_rate": round(mean(self.item_binary), 6),
            "partial_credit_rate": round(self.partial_credit_rate, 6),
            "metric_definition": ("pass_rate = share of attempts that solved the task "
                                  "outright (all tests green), averaged over repeats"),
            "stability": self.stability(),
            "extraction": self.extraction_summary(),
            "seconds": round(self.seconds, 2),
            "per_seed_pass_rate": {str(seed): round(mean(scores), 6)
                                   for seed, scores in sorted(self.per_seed.items())},
        }


class EvaluationEngine:
    def __init__(self, runner: Optional[SandboxRunner] = None, *, workers: int = 4,
                 on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
                 keep_answers: bool = True):
        self.runner = runner or SandboxRunner()
        self.workers = max(1, int(workers))
        self.on_progress = on_progress or (lambda payload: None)
        self.keep_answers = keep_answers

    # --------------------------------------------------------------- one item
    def _evaluate_one(self, student: Student, task: Task, seed: int) -> ItemRecord:
        answer = student.answer(task, seed=seed)
        extraction = answer.extraction
        if not extraction.code or not extraction.parses or not extraction.has_entry_point:
            return ItemRecord(
                task_id=task.task_id, seed=seed, score=0.0, passed=False,
                status="unusable_answer",
                failed_tests=[t.get("id", "") for t in task.tests],
                exception_types=[], extraction_strategy=extraction.strategy,
                parses=extraction.parses, has_entry_point=extraction.has_entry_point,
                latency_seconds=answer.latency_seconds, tokens=answer.tokens,
                answer=answer.text if self.keep_answers else "",
                code=extraction.code if self.keep_answers else "")
        execution: ExecutionResult = self.runner.run(extraction.code, task.entry_point,
                                                    task.tests)
        return ItemRecord(
            task_id=task.task_id, seed=seed,
            score=execution.score, passed=execution.all_passed,
            status=execution.status, failed_tests=execution.failed_test_ids(),
            exception_types=execution.exception_types,
            extraction_strategy=extraction.strategy, parses=extraction.parses,
            has_entry_point=extraction.has_entry_point,
            latency_seconds=answer.latency_seconds, tokens=answer.tokens,
            answer=answer.text if self.keep_answers else "",
            code=extraction.code if self.keep_answers else "")

    # ------------------------------------------------------------------- pool
    def evaluate_pool(self, student: Student, tasks: Sequence[Task], *,
                      repeats: int = 3, base_seed: int = 1000,
                      label: str = "", slice_name: str = "") -> PoolResult:
        import time
        started = time.monotonic()
        task_ids = [t.task_id for t in tasks]
        index = {t.task_id: i for i, t in enumerate(tasks)}
        per_seed: Dict[int, List[float]] = {}
        solved_by_seed: Dict[int, List[float]] = {}
        records: List[ItemRecord] = []
        seeds = [base_seed + i for i in range(max(1, repeats))]
        # captured before the first answer: these numbers belong to this state
        state = student.state()

        for seed in seeds:
            scores = [0.0] * len(tasks)
            if self.workers > 1 and student.backend != "transformers":
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    results = list(pool.map(
                        lambda task: self._evaluate_one(student, task, seed), tasks))
            else:
                results = [self._evaluate_one(student, task, seed) for task in tasks]
            for record in results:
                scores[index[record.task_id]] = record.score
                records.append(record)
            per_seed[seed] = scores
            solved_by_seed[seed] = [1.0 if v >= 1.0 else 0.0 for v in scores]
            self.on_progress({"event": "pool_seed_done", "pool": label or "pool",
                              "slice": slice_name, "seed": seed,
                              "pass_rate": round(mean(scores), 4)})

        item_scores = [mean([per_seed[s][i] for s in seeds]) for i in range(len(tasks))]
        item_solved = [mean([solved_by_seed[s][i] for s in seeds])
                       for i in range(len(tasks))]
        item_binary = [1.0 if value > 0.5 else 0.0 for value in item_solved]
        return PoolResult(
            pool=label or (tasks[0].pool if tasks else "pool"),
            slice=slice_name or (tasks[0].slice if tasks else ""),
            task_ids=task_ids, per_seed=per_seed, item_scores=item_scores,
            item_binary=item_binary, item_solved=item_solved, records=records,
            student_version=student.version, repeats=len(seeds),
            seconds=time.monotonic() - started,
            student_state_id=state.student_state_id, student_state=state.as_dict())

    # ------------------------------------------------------------------ suite
    def evaluate_suite(self, student: Student, pools: Mapping[str, Sequence[Task]], *,
                       repeats: int = 3, base_seed: int = 1000
                       ) -> Dict[str, PoolResult]:
        out: Dict[str, PoolResult] = {}
        for name, tasks in pools.items():
            if not tasks:
                continue
            slice_name = tasks[0].slice
            out[name] = self.evaluate_pool(student, tasks, repeats=repeats,
                                           base_seed=base_seed, label=name,
                                           slice_name=slice_name)
        return out

    # ------------------------------------------------------------ diagnostics
    @staticmethod
    def align(before: PoolResult, after: PoolResult) -> Dict[str, List[float]]:
        """Align the primary (solved-fraction) outcomes on shared task ids."""
        b, a = before.by_task(), after.by_task()
        shared = [tid for tid in before.task_ids if tid in a]
        return {"task_ids": shared,
                "before": [b[tid] for tid in shared],
                "after": [a[tid] for tid in shared]}

    @staticmethod
    def align_partial(before: PoolResult, after: PoolResult) -> Dict[str, List[float]]:
        """Partial test credit -- diagnostic only, never used for a decision."""
        b, a = before.by_task_partial(), after.by_task_partial()
        shared = [tid for tid in before.task_ids if tid in a]
        return {"task_ids": shared, "before": [b[tid] for tid in shared],
                "after": [a[tid] for tid in shared]}

    @staticmethod
    def align_binary(before: PoolResult, after: PoolResult) -> Dict[str, List[float]]:
        """Majority-vote outcomes, kept for the discordance table."""
        bi = {tid: before.item_binary[i] for i, tid in enumerate(before.task_ids)}
        ai = {tid: after.item_binary[i] for i, tid in enumerate(after.task_ids)}
        shared = [tid for tid in before.task_ids if tid in ai]
        return {"task_ids": shared,
                "before": [bi[tid] for tid in shared],
                "after": [ai[tid] for tid in shared]}
