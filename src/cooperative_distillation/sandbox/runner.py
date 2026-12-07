"""Executing candidate code against unit tests in a separate process.

This is the ground truth of the whole experiment.  Section 4 chose Python bug
fixing precisely so that correctness is decided by running the program, not by
asking a language model whether it looks right, and section 17 rule 5 makes
that explicit: teacher verdicts never replace executable results.

Hardening, in order of how much it actually buys:

* separate process, no shell, ``stdin`` closed, hard wall-clock timeout;
* fresh temporary working directory per run, removed afterwards;
* environment scrubbed of anything that looks like a credential, plus
  ``CUDA_VISIBLE_DEVICES=-1`` so a stray import cannot take the GPU the
  training run needs, and ``PYTHONDONTWRITEBYTECODE=1``;
* POSIX resource limits (address space, CPU seconds, file size, subprocesses)
  when the platform provides them;
* captured output truncated so a runaway print loop cannot fill the disk.

What this is **not**: a security sandbox.  The code under test comes from a
model that was asked to fix a small function, and the tests come from this
repository -- but a model can still emit ``shutil.rmtree``.  Run experiments in
a container or a dedicated VM.  The docstring says so on purpose; the same
caveat is stated in ``docs/SICHERHEIT.md``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .backends import (ExecutionBackend, ExecutionLimits,  # noqa: F401
                       HostExecutionBackend, RawExecution)

__all__ = ["TestOutcome", "ExecutionResult", "SandboxRunner", "MAX_CAPTURE"]

MAX_CAPTURE = 20_000
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "COOKIE")

_HARNESS = r'''
import json, sys, traceback, math, os

def _apply_limits():
    """Impose this process's own limits.

    v0.1.1 set these from ``preexec_fn``, which runs between fork and exec in a
    process that inherited the parent's memory but only the forking thread.  Any
    lock another thread held at the moment of the fork -- the allocator's, the
    import lock -- is held forever in the child, and the child hangs before it
    ever reaches exec.  The evaluation engine forks from a thread pool, so this
    was a real deadlock, not a theoretical one.

    Applying the limits here instead is safe by construction: this code runs
    after exec, in a fresh single-threaded interpreter, and every limit below
    constrains what happens *next*, which is the whole point of setting them.
    """
    try:
        import resource
    except ImportError:
        return {"applied": False, "reason": "no POSIX resource module"}
    applied = {}
    memory_mb = int(os.environ.get("CDIST_LIMIT_MEMORY_MB") or 0)
    cpu_seconds = int(os.environ.get("CDIST_LIMIT_CPU_SECONDS") or 0)
    plan = []
    if memory_mb > 0:
        plan.append(("RLIMIT_AS", resource.RLIMIT_AS, memory_mb * 1024 * 1024))
    if cpu_seconds > 0:
        plan.append(("RLIMIT_CPU", resource.RLIMIT_CPU, cpu_seconds))
    plan.append(("RLIMIT_FSIZE", resource.RLIMIT_FSIZE, 32 * 1024 * 1024))
    if hasattr(resource, "RLIMIT_NPROC"):
        plan.append(("RLIMIT_NPROC", resource.RLIMIT_NPROC, 256))
    for name, which, value in plan:
        try:
            soft, hard = resource.getrlimit(which)
            target = value if hard in (resource.RLIM_INFINITY,) else min(value, hard)
            resource.setrlimit(which, (target, hard))
            applied[name] = target
        except (ValueError, OSError):
            applied[name] = "refused"
    return {"applied": True, "limits": applied}

_LIMITS = _apply_limits()

def _load(path):
    namespace = {"__name__": "solution"}
    with open(path, "r", encoding="utf-8") as handle:
        source = handle.read()
    code = compile(source, "solution.py", "exec")
    exec(code, namespace)
    return namespace

def _same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
        except (TypeError, ValueError):
            return a == b
    return a == b

def main():
    spec = json.loads(sys.argv[1])
    out = {"import_ok": False, "error": None, "results": [],
           "limits": _LIMITS}
    try:
        ns = _load("solution.py")
        out["import_ok"] = True
    except BaseException:
        out["error"] = traceback.format_exc(limit=6)
        print(json.dumps(out))
        return
    entry = spec.get("entry_point") or ""
    fn = ns.get(entry)
    if not callable(fn):
        out["error"] = "entry point %r is not defined" % entry
        print(json.dumps(out))
        return
    for case in spec.get("tests", []):
        row = {"id": case.get("id", ""), "passed": False, "detail": ""}
        args = case.get("args", []) or []
        kwargs = case.get("kwargs", {}) or {}
        try:
            snapshot = repr(args)
            result = fn(*args, **kwargs)
            if case.get("expect_raises"):
                row["detail"] = "expected %s, returned %r" % (case["expect_raises"], result)
            elif "expect_equals" in case:
                row["passed"] = _same(result, case["expect_equals"])
                if not row["passed"]:
                    row["detail"] = "got %r, expected %r" % (result, case["expect_equals"])
            elif "expect_approx" in case:
                target, tol = case["expect_approx"]
                try:
                    row["passed"] = abs(float(result) - float(target)) <= float(tol)
                except (TypeError, ValueError):
                    row["passed"] = False
                if not row["passed"]:
                    row["detail"] = "got %r, expected %r +-%r" % (result, target, tol)
            elif "expect_unordered" in case:
                try:
                    row["passed"] = sorted(result) == sorted(case["expect_unordered"])
                except TypeError:
                    row["passed"] = False
                if not row["passed"]:
                    row["detail"] = "got %r" % (result,)
            elif case.get("check"):
                env = {"result": result, "args": args, "kwargs": kwargs,
                       "math": math, "solution": ns}
                row["passed"] = bool(eval(case["check"], env))
                if not row["passed"]:
                    row["detail"] = "check failed for result %r" % (result,)
            else:
                row["passed"] = True
            if case.get("args_after") is not None and row["passed"]:
                row["passed"] = _same(args, case["args_after"])
                if not row["passed"]:
                    row["detail"] = "arguments after call %r, expected %r (was %s)" % (
                        args, case["args_after"], snapshot)
        except BaseException as exc:
            name = type(exc).__name__
            row["exception"] = name
            row["exception_message"] = str(exc)[:300]
            if case.get("expect_raises"):
                expected = case["expect_raises"]
                names = expected if isinstance(expected, list) else [expected]
                row["passed"] = name in names or any(
                    any(base.__name__ == n for base in type(exc).__mro__) for n in names)
                if not row["passed"]:
                    row["detail"] = "raised %s, expected %s" % (name, names)
            else:
                row["detail"] = "raised %s: %s" % (name, str(exc)[:200])
        out["results"].append(row)
    print(json.dumps(out))

main()
'''


@dataclass
class TestOutcome:
    test_id: str
    passed: bool
    detail: str = ""
    exception: str = ""
    exception_message: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {"test_id": self.test_id, "passed": self.passed,
                "detail": self.detail, "exception": self.exception,
                "exception_message": self.exception_message}


@dataclass
class ExecutionResult:
    status: str                      # passed | failed | error | timeout | no_code
    passed_tests: int
    total_tests: int
    outcomes: List[TestOutcome]
    stdout: str = ""
    stderr: str = ""
    error: str = ""
    elapsed_seconds: float = 0.0
    exception_types: List[str] = field(default_factory=list)
    returncode: Optional[int] = None
    #: which backend produced this result, and what that backend claims about
    #: isolation.  A report that says "isolated" must be able to point here.
    backend: str = ""
    security_level: str = ""

    @property
    def score(self) -> float:
        if self.total_tests == 0:
            return 0.0
        return self.passed_tests / float(self.total_tests)

    @property
    def all_passed(self) -> bool:
        return self.total_tests > 0 and self.passed_tests == self.total_tests

    def failed_test_ids(self) -> List[str]:
        return [o.test_id for o in self.outcomes if not o.passed]

    def as_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "passed_tests": self.passed_tests,
            "total_tests": self.total_tests,
            "score": round(self.score, 6),
            "all_passed": self.all_passed,
            "outcomes": [o.as_dict() for o in self.outcomes],
            "exception_types": self.exception_types,
            "error": self.error[:2000],
            "stdout": self.stdout[:2000],
            "stderr": self.stderr[:2000],
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "returncode": self.returncode,
            "backend": self.backend,
            "security_level": self.security_level,
        }


def _clean_env() -> Dict[str, str]:
    env: Dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_MARKERS):
            continue
        env[key] = value
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = "0"
    env.pop("PYTHONSTARTUP", None)
    return env


def _limit_env(memory_mb: int, cpu_seconds: int) -> Dict[str, str]:
    """How the child is told what to limit itself to.

    The limits travel as environment variables and the child imposes them on
    itself in ``_apply_limits`` -- see the harness.  No ``preexec_fn``: this
    module is called from a thread pool, and forking with a Python callback
    from a thread is the documented way to deadlock a process.
    """
    return {"CDIST_LIMIT_MEMORY_MB": str(int(memory_mb)),
            "CDIST_LIMIT_CPU_SECONDS": str(int(cpu_seconds))}


def _terminate_group(proc: "subprocess.Popen") -> None:
    """Kill the child *and* anything it spawned, then reap it.

    ``subprocess.run(timeout=...)`` kills only the direct child.  A solution
    that starts a grandchild and then blocks would leave that grandchild
    running, and a suite that does this a few hundred times accumulates orphans
    until the machine gives up.  The child gets its own session, so one
    ``killpg`` reaches the whole tree.
    """
    if proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            import signal
            group = os.getpgid(proc.pid)
            os.killpg(group, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:  # pragma: no cover - the kernel refused
        pass


class SandboxRunner:
    """Runs one candidate solution against one task's tests.

    The runner owns the *meaning* of an execution -- write the solution and the
    harness, hand over a command, read a JSON verdict back.  Where that command
    runs is the backend's business, and v0.1.2 makes that a real choice rather
    than a description: pass ``backend=DockerExecutionBackend(...)`` and the code
    runs in a container, with the same result type coming back.
    """

    def __init__(self, *, timeout_seconds: float = 10.0, memory_mb: int = 1024,
                 python: Optional[str] = None, keep_workspace: bool = False,
                 backend: Optional["ExecutionBackend"] = None,
                 cpus: float = 1.0):
        self.timeout_seconds = float(timeout_seconds)
        self.memory_mb = int(memory_mb)
        self.python = python or sys.executable
        self.keep_workspace = bool(keep_workspace)
        self.cpus = float(cpus)
        self.backend = backend or HostExecutionBackend(
            python=self.python, keep_workspace=self.keep_workspace)

    # ------------------------------------------------------------------ facts
    @property
    def backend_name(self) -> str:
        return getattr(self.backend, "name", "unknown")

    @property
    def security_level(self) -> str:
        return getattr(self.backend, "security_level", "none")

    def describe(self) -> Dict[str, Any]:
        described = self.backend.describe()
        return {**described, "limits": self._limits().as_dict()}

    def _limits(self) -> ExecutionLimits:
        return ExecutionLimits(timeout_seconds=self.timeout_seconds,
                               memory_mb=self.memory_mb, cpus=self.cpus)

    # -------------------------------------------------------------------- run
    def run(self, code: str, entry_point: str,
            tests: Sequence[Mapping[str, Any]]) -> ExecutionResult:
        if not (code or "").strip():
            return ExecutionResult("no_code", 0, len(tests), [],
                                   error="no code extracted from the answer")
        spec = json.dumps({"entry_point": entry_point, "tests": list(tests)})
        raw = self.backend.run_python(
            {"solution.py": code, "_harness.py": _HARNESS},
            ["python", "-I", "-S", "_harness.py", spec],
            self._limits())

        if raw.timed_out:
            return ExecutionResult(
                "timeout", 0, len(tests), [], stdout=raw.stdout, stderr=raw.stderr,
                error="execution exceeded %.1f s" % self.timeout_seconds,
                elapsed_seconds=raw.elapsed_seconds, backend=raw.backend,
                security_level=raw.security_level)

        payload = self._last_json(raw.stdout)
        if payload is None:
            return ExecutionResult("error", 0, len(tests), [], stdout=raw.stdout,
                                   stderr=raw.stderr,
                                   error="harness produced no parseable result",
                                   elapsed_seconds=raw.elapsed_seconds,
                                   returncode=raw.returncode,
                                   backend=raw.backend,
                                   security_level=raw.security_level)
        outcomes = [
            TestOutcome(
                test_id=str(row.get("id", "")),
                passed=bool(row.get("passed")),
                detail=str(row.get("detail", ""))[:400],
                exception=str(row.get("exception", "")),
                exception_message=str(row.get("exception_message", ""))[:300],
            )
            for row in payload.get("results", [])
        ]
        passed = sum(1 for o in outcomes if o.passed)
        if not payload.get("import_ok") or payload.get("error"):
            status = "error"
        elif outcomes and passed == len(outcomes):
            status = "passed"
        else:
            status = "failed"
        return ExecutionResult(
            status=status,
            passed_tests=passed,
            total_tests=len(outcomes) or len(tests),
            outcomes=outcomes,
            stdout=raw.stdout,
            stderr=raw.stderr,
            error=str(payload.get("error") or "")[:4000],
            elapsed_seconds=raw.elapsed_seconds,
            exception_types=sorted({o.exception for o in outcomes if o.exception}),
            returncode=raw.returncode,
            backend=raw.backend,
            security_level=raw.security_level,
        )

    @staticmethod
    def _last_json(text: str) -> Optional[Dict[str, Any]]:
        for line in reversed((text or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except ValueError:
                    continue
        return None

    def check_reference(self, task: Mapping[str, Any]) -> ExecutionResult:
        """Run a task's own reference solution.  Every task must pass its tests."""
        return self.run(str(task.get("reference_solution") or ""),
                        str(task.get("entry_point") or ""),
                        task.get("tests") or [])
