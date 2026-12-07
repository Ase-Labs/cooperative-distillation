"""The evaluation path must not deadlock, and must not leak processes.

The defect these tests exist for: ``SandboxRunner`` passed ``preexec_fn`` to
``subprocess``.  That callback runs in the child between ``fork`` and ``exec``,
in a process that inherited the parent's whole address space but only the
forking thread.  Any lock another thread held at the instant of the fork -- the
allocator's, the import lock -- stays held forever in the child, and the child
hangs before it ever reaches ``exec``.  ``EvaluationEngine`` forks from a
``ThreadPoolExecutor``, so the full suite would occasionally stop dead while the
same tests passed in isolation.

The fix is structural, not a longer timeout: the child imposes its own limits
after ``exec``, and a timed-out child is killed by process group so nothing it
spawned survives it.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Set

import pytest

from cooperative_distillation.evaluation.engine import EvaluationEngine
from cooperative_distillation.sandbox.runner import SandboxRunner
from cooperative_distillation.student.runner import SimulatedAbility, SimulatedStudent
from cooperative_distillation.tasks.generator import generate_pools

#: POSIX resource limits (RLIMIT_AS / RLIMIT_CPU) exist only off Windows; the
#: two tests that assert them are meaningful there and impossible here.  A
#: recorded skip is an honest "not proven on this platform", a red test is not.
posix_only = pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX resource limits do not exist on Windows")

SOLUTION = ("def handle(value):\n"
            "    try:\n"
            "        return int(value)\n"
            "    except (TypeError, ValueError):\n"
            "        return 0\n")
TESTS = [{"id": "t1", "args": ["3"], "expect_equals": 3},
         {"id": "t2", "args": ["x"], "expect_equals": 0}]

#: enough executions that a fork/thread deadlock has many chances to happen
STRESS_RUNS = 400
#: generous, but finite: the point is that it finishes, not that it is fast
STRESS_BUDGET_SECONDS = 300.0


def descendants() -> Set[int]:
    """Every process whose parent is this one, from /proc."""
    mine = os.getpid()
    found: Set[int] = set()
    proc = Path("/proc")
    if not proc.is_dir():                      # pragma: no cover - non-Linux
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # comm can contain spaces and parentheses; ppid is the field after ')'
        try:
            fields = stat[stat.rindex(")") + 1:].split()
            if int(fields[1]) == mine:
                found.add(int(entry.name))
        except (ValueError, IndexError):
            continue
    return found


# --------------------------------------------------------------------------
# the fix itself
# --------------------------------------------------------------------------

def test_the_runner_does_not_fork_with_a_python_callback():
    """A regression guard on the mechanism, not just on the symptom."""
    import inspect

    from cooperative_distillation.sandbox import backends, runner
    source = inspect.getsource(runner) + inspect.getsource(backends)
    assert "preexec_fn=" not in source, \
        "preexec_fn is back; it deadlocks when called from a thread pool"
    assert "start_new_session" in source


@posix_only
def test_the_child_imposes_its_own_limits():
    import json

    result = SandboxRunner(timeout_seconds=5.0, memory_mb=512).run(
        SOLUTION, "handle", TESTS)
    assert result.status == "passed"
    payload = json.loads([line for line in result.stdout.splitlines()
                          if line.startswith("{")][-1])
    limits = payload.get("limits") or {}
    assert limits.get("applied") is True
    assert limits["limits"]["RLIMIT_AS"] == 512 * 1024 * 1024
    assert limits["limits"]["RLIMIT_CPU"] > 0


@posix_only
def test_a_memory_limit_is_actually_enforced():
    result = SandboxRunner(timeout_seconds=15.0, memory_mb=128).run(
        "def handle(value):\n    return len(bytearray(400 * 1024 * 1024))\n",
        "handle", [{"id": "t", "args": [1], "expect_equals": 1}])
    assert result.status in ("failed", "error")
    text = " ".join([o.exception for o in result.outcomes]) + result.error
    assert "MemoryError" in text or result.status == "error"


def test_a_timeout_stops_the_whole_process_tree():
    before = descendants()
    started = time.monotonic()
    result = SandboxRunner(timeout_seconds=3.0).run(
        "import subprocess, sys, time\n"
        "def handle(value):\n"
        "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "    time.sleep(120)\n"
        "    return 0\n",
        "handle", [{"id": "t", "args": [1], "expect_equals": 0}])
    elapsed = time.monotonic() - started
    assert result.status == "timeout"
    assert elapsed < 20.0, "the timeout did not take effect: %.1f s" % elapsed
    time.sleep(1.0)
    leaked = descendants() - before
    assert not leaked, "processes survived the timeout: %s" % sorted(leaked)


# --------------------------------------------------------------------------
# the stress test the order asks for
# --------------------------------------------------------------------------

def test_execution_stress_no_deadlock():
    """Several hundred executions from a thread pool, under a global budget."""
    before = descendants()
    runner = SandboxRunner(timeout_seconds=10.0)
    started = time.monotonic()
    results: List[object] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(runner.run, SOLUTION, "handle", TESTS)
                   for _ in range(STRESS_RUNS)]
        for future in futures:
            remaining = STRESS_BUDGET_SECONDS - (time.monotonic() - started)
            assert remaining > 0, "the stress run exceeded its global budget"
            results.append(future.result(timeout=remaining))
    elapsed = time.monotonic() - started

    assert len(results) == STRESS_RUNS, "results went missing"
    assert all(r.status == "passed" for r in results), \
        "not every execution completed: %s" % sorted({r.status for r in results})
    assert elapsed < STRESS_BUDGET_SECONDS

    time.sleep(1.0)
    leaked = descendants() - before
    assert not leaked, "%d processes were left behind" % len(leaked)


def test_the_evaluation_engine_survives_repeated_pool_evaluations():
    """The same shape as the suite: an engine, its thread pool, many rounds."""
    pools = generate_pools(verify=False)
    tasks = pools["development"][:8]
    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    engine = EvaluationEngine(SandboxRunner(timeout_seconds=10.0), workers=4)
    before = descendants()
    started = time.monotonic()
    for index in range(6):
        result = engine.evaluate_pool(student, tasks, repeats=2,
                                      base_seed=1000 + index, label="stress")
        assert len(result.task_ids) == len(tasks)
    elapsed = time.monotonic() - started
    assert elapsed < STRESS_BUDGET_SECONDS
    time.sleep(1.0)
    assert not (descendants() - before)
