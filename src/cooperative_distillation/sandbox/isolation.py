"""Where model-generated code is allowed to run.

:mod:`..sandbox.runner` hardens a subprocess: no shell, closed stdin, scrubbed
environment, wall-clock timeout, POSIX resource limits.  That is not isolation.
The code being executed was written by a model that was asked to repair a
function, and a model can write ``shutil.rmtree``.  On Windows the POSIX limits
do not exist at all, so a runaway loop is bounded only by the timeout.

This module makes the choice explicit instead of leaving it in a docstring:

``host``    the current process's machine, no isolation.  Refused by default for
            a real run; ``--allow-unsafe-host-execution`` is required, and the
            decision is recorded in the run artifacts so a later reader knows
            under which policy the numbers were produced.
``wsl``     a WSL distribution, executed as an unprivileged user in a scratch
            directory, with no access to the Windows user profile.
``docker``  a container: no network, read-only root, tmpfs scratch, dropped
            capabilities, memory and process limits, non-root user.

The backends are *selected* here and executed by the runner.  What this module
guarantees is that a real run cannot quietly use the unsafe path.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["BACKENDS", "ExecutionPolicy", "resolve_execution", "docker_argv",
           "wsl_argv", "DEFAULT_IMAGE"]

#: ``windows_sandbox`` is the default for model-generated code on the target
#: machine.  ``restricted_host`` is the hardened local subprocess, permitted
#: only with an explicit acknowledgement.  ``docker`` stays supported for
#: whoever wants it, but nothing in this project requires it, and ``host`` is
#: kept as a spelling of ``restricted_host`` so older configurations still load.
BACKENDS = ("windows_sandbox", "restricted_host", "host", "docker", "wsl")
ISOLATED_BACKENDS = ("windows_sandbox", "docker")
DEFAULT_IMAGE = "python:3.11-slim"


def docker_argv(*, image: str = DEFAULT_IMAGE, workspace: str,
                memory_mb: int = 1024, cpus: float = 1.0,
                timeout_seconds: float = 10.0,
                command: Sequence[str] = ("python", "-I", "-S", "_harness.py")
                ) -> List[str]:
    """A container invocation with the isolation the requirements ask for."""
    return [
        "docker", "run", "--rm",
        "--network", "none",                       # no network
        "--read-only",                             # no writes to the image
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--user", "65534:65534",                   # nobody
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", "128",
        "--memory", "%dm" % int(memory_mb),
        "--memory-swap", "%dm" % int(memory_mb),
        "--cpus", "%.2f" % float(cpus),
        "--stop-timeout", "%d" % max(1, int(timeout_seconds)),
        "--workdir", "/work",
        "-v", "%s:/work:rw" % workspace,           # only the scratch directory
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "PYTHONHASHSEED=0",
        "-e", "CUDA_VISIBLE_DEVICES=-1",
        image, *command,
    ]


def wsl_argv(*, distribution: str = "", user: str = "nobody", workspace: str = "",
             command: Sequence[str] = ("python3", "-I", "-S", "_harness.py")
             ) -> List[str]:
    """A WSL invocation as an unprivileged user inside the scratch directory."""
    argv = ["wsl.exe"]
    if distribution:
        argv += ["-d", distribution]
    argv += ["-u", user, "--cd", workspace or "/tmp", "--"]
    return argv + list(command)


@dataclass
class ExecutionPolicy:
    backend: str
    permitted: bool
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    image: str = DEFAULT_IMAGE
    distribution: str = ""
    user: str = "nobody"
    memory_mb: int = 1024
    cpus: float = 1.0
    timeout_seconds: float = 10.0
    unsafe_acknowledged: bool = False
    runtime_dir: str = ""
    runtime_digest: str = ""
    interpreter: str = "python.exe"
    platform_name: str = field(default_factory=lambda: platform.system())
    posix_limits_available: bool = field(default_factory=lambda: os.name != "nt")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "permitted": self.permitted,
            "unsafe_acknowledged": self.unsafe_acknowledged,
            "platform": self.platform_name,
            "posix_resource_limits_available": self.posix_limits_available,
            "image": self.image if self.backend == "docker" else None,
            "distribution": self.distribution if self.backend == "wsl" else None,
            "user": self.user if self.backend in ("wsl", "docker") else None,
            "memory_mb": self.memory_mb,
            "cpus": self.cpus,
            "timeout_seconds": self.timeout_seconds,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "runtime_dir": self.runtime_dir or None,
            "runtime_digest": self.runtime_digest or None,
            "isolation_claimed": self.backend in ISOLATED_BACKENDS,
            "note": ("Only windows_sandbox and docker isolate. wsl separates but "
                     "shares the network and the Windows drives; restricted_host "
                     "does neither. The policy is recorded so the conditions "
                     "results were produced under are part of the artifacts."),
        }

    def refusal(self) -> str:
        return ("REFUSED: %s\n\nEither configure an isolated backend:\n"
                "    execution:\n      backend: windows_sandbox\n"
                "      runtime_dir: C:\\runtimes\\cpython-3.11\n\n"
                "or acknowledge the risk explicitly for this run:\n"
                "    python run.py run ... --allow-unsafe-host-execution\n"
                % "; ".join(self.reasons))


def resolve_execution(config: Any, *, allow_unsafe_host: bool = False,
                      require_isolation: bool = True) -> ExecutionPolicy:
    """Decide, and refuse rather than assume.

    ``require_isolation=False`` is used by the offline simulation and the test
    suite, where the executed code is this repository's own generated tasks and
    the point is to test the pipeline, not to run untrusted output.
    """
    section: Mapping[str, Any] = {}
    if hasattr(config, "execution") and isinstance(getattr(config, "execution"), Mapping):
        section = getattr(config, "execution")
    backend = str(section.get("backend") or "windows_sandbox").lower()
    if backend == "host":
        backend = "restricted_host"
    policy = ExecutionPolicy(
        backend=backend if backend in BACKENDS else "host",
        permitted=True,
        image=str(section.get("image") or DEFAULT_IMAGE),
        distribution=str(section.get("distribution") or ""),
        user=str(section.get("user") or "nobody"),
        memory_mb=int(section.get("memory_mb")
                      or getattr(config, "sandbox_memory_mb", 1024)),
        cpus=float(section.get("cpus") or 1.0),
        timeout_seconds=float(section.get("timeout_seconds")
                              or getattr(config, "sandbox_timeout", 10.0)),
        unsafe_acknowledged=bool(allow_unsafe_host),
    )
    if backend not in BACKENDS:
        policy.warnings.append("unknown execution backend %r; treating it as 'host'"
                               % backend)

    if policy.backend == "windows_sandbox":
        policy.runtime_dir = str(section.get("runtime_dir") or "")
        policy.runtime_digest = str(section.get("runtime_digest") or "")
        policy.interpreter = str(section.get("interpreter") or "python.exe")
        if os.name != "nt":
            policy.warnings.append(
                "execution.backend is 'windows_sandbox' but this is not Windows; "
                "bundles can be built and validated here, not launched")
        elif require_isolation:                 # pragma: no cover - Windows
            if not policy.runtime_dir:
                policy.permitted = False
                policy.reasons.append(
                    "execution.backend is 'windows_sandbox' but execution.runtime_dir "
                    "is not set: the sandbox needs a verified embedded CPython")
            elif not policy.runtime_digest:
                # An empty expected digest verifies nothing -- digest_matches is
                # then trivially true and any runtime would pass.  A real run
                # must name the digest it registered, or be refused here.
                policy.permitted = False
                policy.reasons.append(
                    "execution.backend is 'windows_sandbox' but execution.runtime_digest "
                    "is empty: a real run must pin the runtime it was registered "
                    "against (python run.py sandbox-runtime <pfad>)")
        return policy

    if policy.backend == "docker":
        if shutil.which("docker") is None:
            policy.permitted = False
            policy.reasons.append("execution.backend is 'docker' but the docker "
                                  "command was not found")
        return policy
    if policy.backend == "wsl":
        if os.name == "nt" and shutil.which("wsl.exe") is None:
            policy.permitted = False
            policy.reasons.append("execution.backend is 'wsl' but wsl.exe was not "
                                  "found")
        elif os.name != "nt":
            policy.warnings.append("execution.backend is 'wsl' but this is not "
                                   "Windows; the runner will use the host "
                                   "subprocess with POSIX limits")
        return policy

    # restricted_host
    if not policy.posix_limits_available:
        policy.warnings.append(
            "no POSIX resource limits on this platform: memory, CPU time and "
            "process count are unbounded, only the wall-clock timeout applies")
    if require_isolation and not allow_unsafe_host:
        policy.permitted = False
        policy.reasons.append(
            "restricted_host runs model-generated code directly under this user "
            "account, with no sandbox" + (", and without POSIX resource limits"
                                          if not policy.posix_limits_available
                                          else ""))
    elif allow_unsafe_host:
        policy.warnings.append(
            "unsafe host execution was explicitly acknowledged for this run")
    return policy
