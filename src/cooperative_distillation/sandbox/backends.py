"""Where a piece of model-generated code is actually executed.

v0.1.1 could *describe* an isolated execution -- it built the docker argv and
tested it -- but the evaluation path still ran a local subprocess.  Writing
``execution_policy.json`` while running the code on the host is worse than not
claiming isolation at all, because the artifact says the run was isolated.

This module is the seam.  One interface, three implementations, and the runner
holds a backend instead of calling ``subprocess`` itself:

``HostExecutionBackend``    a hardened subprocess on this machine.  Not a
                            security boundary, and it says so.
``DockerExecutionBackend``  a container with no network, a read-only root, one
                            writable mount, an unprivileged user, dropped
                            capabilities and process/memory/CPU/time limits.
``WslExecutionBackend``     a different user in a different distribution.  That
                            is separation, not isolation: the Windows drives are
                            mounted under ``/mnt`` and the network is shared.
                            ``security_level`` says ``separation_only`` and it is
                            gated exactly like the host backend.

The interface deliberately takes *files plus a command*, not a shell string:
nothing here interpolates model output into a command line.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["ExecutionLimits", "RawExecution", "ExecutionBackend",
           "HostExecutionBackend", "DockerExecutionBackend", "WslExecutionBackend",
           "backend_for", "DEFAULT_IMAGE"]

DEFAULT_IMAGE = "python:3.11-slim"
MAX_CAPTURE = 20000

#: environment variables the child is allowed to see, and nothing else
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH",
                   "COOKIE", "SESSION")


@dataclass
class ExecutionLimits:
    timeout_seconds: float = 10.0
    memory_mb: int = 1024
    cpus: float = 1.0
    pids: int = 128

    def as_dict(self) -> Dict[str, Any]:
        return {"timeout_seconds": self.timeout_seconds,
                "memory_mb": self.memory_mb, "cpus": self.cpus, "pids": self.pids}


@dataclass
class RawExecution:
    """What came back, before anyone interpreted it."""

    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool = False
    elapsed_seconds: float = 0.0
    backend: str = ""
    security_level: str = ""
    error: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {"backend": self.backend, "security_level": self.security_level,
                "returncode": self.returncode, "timed_out": self.timed_out,
                "elapsed_seconds": round(self.elapsed_seconds, 4),
                "error": self.error[:2000], "detail": self.detail}


def clean_env() -> Dict[str, str]:
    """The parent's environment with every credential-looking entry removed."""
    env: Dict[str, str] = {}
    for key, value in os.environ.items():
        if any(marker in key.upper() for marker in _SECRET_MARKERS):
            continue
        env[key] = value
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = "0"
    env.pop("PYTHONSTARTUP", None)
    return env


def terminate_group(proc: "subprocess.Popen") -> None:
    """Kill a child and everything it spawned, then reap it."""
    if proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:                                   # pragma: no cover - not Windows here
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:           # pragma: no cover
        pass


class ExecutionBackend:
    """Run a set of files with a command, under limits, and come back."""

    name = "abstract"
    #: ``isolated`` | ``separation_only`` | ``none``.  Only ``isolated`` may be
    #: described as isolation in a report.
    security_level = "none"
    #: may a real run use this without an explicit unsafe acknowledgement?
    safe_for_real_runs = False

    def available(self) -> Dict[str, Any]:
        return {"available": True, "reason": ""}

    def run_python(self, files: Mapping[str, str], command: Sequence[str],
                   limits: ExecutionLimits) -> RawExecution:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {"backend": self.name, "security_level": self.security_level,
                "safe_for_real_runs": self.safe_for_real_runs,
                **self.available()}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _materialise(files: Mapping[str, str]) -> Path:
        workspace = Path(tempfile.mkdtemp(prefix="cdist_exec_"))
        for name, content in files.items():
            target = workspace / name
            if not str(target.resolve()).startswith(str(workspace.resolve())):
                raise ValueError("file name escapes the workspace: %r" % name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        return workspace


class HostExecutionBackend(ExecutionBackend):
    """A subprocess on this machine.  Hardened, not isolated."""

    name = "host"
    security_level = "none"
    safe_for_real_runs = False

    def __init__(self, *, python: Optional[str] = None,
                 keep_workspace: bool = False) -> None:
        import sys
        self.python = python or sys.executable
        self.keep_workspace = bool(keep_workspace)

    def available(self) -> Dict[str, Any]:
        return {"available": True,
                "reason": "",
                "note": ("the host backend is not a security boundary: model code "
                         "runs under this user account")}

    def run_python(self, files: Mapping[str, str], command: Sequence[str],
                   limits: ExecutionLimits) -> RawExecution:
        workspace = self._materialise(files)
        argv = [self.python if part == "python" else part for part in command]
        env = clean_env()
        # the child imposes these on itself, after exec -- never via preexec_fn
        env["CDIST_LIMIT_MEMORY_MB"] = str(int(limits.memory_mb))
        env["CDIST_LIMIT_CPU_SECONDS"] = str(int(limits.timeout_seconds) + 2)
        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                argv, cwd=str(workspace), env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, shell=False,
                start_new_session=os.name != "nt")
            try:
                out, err = proc.communicate(timeout=limits.timeout_seconds)
                timed_out = False
            except subprocess.TimeoutExpired:
                terminate_group(proc)
                try:
                    out, err = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:   # pragma: no cover
                    out, err = "", ""
                timed_out = True
            finally:
                terminate_group(proc)
            return RawExecution(
                returncode=proc.returncode, stdout=(out or "")[:MAX_CAPTURE],
                stderr=(err or "")[:MAX_CAPTURE], timed_out=timed_out,
                elapsed_seconds=time.monotonic() - started, backend=self.name,
                security_level=self.security_level)
        finally:
            if not self.keep_workspace:
                shutil.rmtree(workspace, ignore_errors=True)


class DockerExecutionBackend(ExecutionBackend):
    """A container that can reach nothing but its own scratch directory."""

    name = "docker"
    security_level = "isolated"
    safe_for_real_runs = True

    def __init__(self, *, image: str = DEFAULT_IMAGE, user: str = "65534:65534",
                 docker: str = "docker", keep_workspace: bool = False) -> None:
        self.image = image
        self.user = user
        self.docker = docker
        self.keep_workspace = bool(keep_workspace)

    def available(self) -> Dict[str, Any]:
        binary = shutil.which(self.docker)
        if binary is None:
            return {"available": False,
                    "reason": "the %r command was not found" % self.docker}
        try:
            proc = subprocess.run([self.docker, "image", "inspect", self.image],
                                  capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"available": False, "reason": "cannot talk to docker: %s" % exc}
        if proc.returncode != 0:
            return {"available": False,
                    "reason": ("the image %r is not present locally. Pull it, or "
                               "build the offline image with "
                               "tools/build_sandbox_image.sh, or set "
                               "execution.image to an image you have."
                               % self.image)}
        return {"available": True, "reason": "", "image": self.image}

    def argv(self, workspace: str, command: Sequence[str],
             limits: ExecutionLimits, *, container_name: str = "") -> List[str]:
        argv = [self.docker, "run", "--rm"]
        if container_name:
            argv += ["--name", container_name]
        argv += [
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--user", self.user,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(int(limits.pids)),
            "--memory", "%dm" % int(limits.memory_mb),
            "--memory-swap", "%dm" % int(limits.memory_mb),
            "--cpus", "%.2f" % float(limits.cpus),
            "--workdir", "/work",
            # exactly one mount, and it holds nothing but this execution
            "-v", "%s:/work:rw" % workspace,
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "PYTHONHASHSEED=0",
            "-e", "CUDA_VISIBLE_DEVICES=-1",
            "-e", "CDIST_LIMIT_MEMORY_MB=%d" % int(limits.memory_mb),
            "-e", "CDIST_LIMIT_CPU_SECONDS=%d" % (int(limits.timeout_seconds) + 2),
            self.image,
        ]
        return argv + list(command)

    def run_python(self, files: Mapping[str, str], command: Sequence[str],
                   limits: ExecutionLimits) -> RawExecution:
        workspace = self._materialise(files)
        # the container writes as an unprivileged uid; the mount has to allow it
        try:
            os.chmod(workspace, 0o777)
            for path in workspace.rglob("*"):
                os.chmod(path, 0o666 if path.is_file() else 0o777)
        except OSError:                          # pragma: no cover
            pass
        name = "cdist-%s-%d" % (workspace.name.replace("cdist_exec_", ""), os.getpid())
        argv = self.argv(str(workspace), command, limits, container_name=name)
        started = time.monotonic()
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, shell=False,
                                    start_new_session=os.name != "nt")
            try:
                # a little slack over the container's own limit, so a clean
                # in-container timeout is preferred over killing docker itself
                out, err = proc.communicate(timeout=limits.timeout_seconds + 5)
                timed_out = False
            except subprocess.TimeoutExpired:
                self._force_remove(name)
                terminate_group(proc)
                try:
                    out, err = proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:   # pragma: no cover
                    out, err = "", ""
                timed_out = True
            finally:
                terminate_group(proc)
            return RawExecution(
                returncode=proc.returncode, stdout=(out or "")[:MAX_CAPTURE],
                stderr=(err or "")[:MAX_CAPTURE], timed_out=timed_out,
                elapsed_seconds=time.monotonic() - started, backend=self.name,
                security_level=self.security_level,
                detail={"image": self.image, "container_name": name,
                        "mounts": ["%s:/work:rw" % workspace]})
        finally:
            if not self.keep_workspace:
                shutil.rmtree(workspace, ignore_errors=True)

    def _force_remove(self, container_name: str) -> None:
        """``--rm`` only fires on a clean exit; a killed container needs help."""
        try:
            subprocess.run([self.docker, "rm", "-f", container_name],
                           capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):   # pragma: no cover
            pass

    def running_containers(self) -> List[str]:
        try:
            proc = subprocess.run(
                [self.docker, "ps", "-a", "--filter", "name=cdist-",
                 "--format", "{{.Names}}"],
                capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):   # pragma: no cover
            return []
        return [line for line in proc.stdout.splitlines() if line.strip()]


class WslExecutionBackend(ExecutionBackend):
    """A different user in a different distribution.  Separation, not isolation.

    The Windows drives are mounted under ``/mnt/c`` and the network is shared
    with the host, so this constrains an accident and not an attacker.  v0.1.2
    therefore treats it exactly like the host backend: usable, but only with the
    same explicit acknowledgement, and never described as isolation.
    """

    name = "wsl"
    security_level = "separation_only"
    safe_for_real_runs = False

    def __init__(self, *, distribution: str = "", user: str = "nobody") -> None:
        self.distribution = distribution
        self.user = user

    def available(self) -> Dict[str, Any]:
        if os.name != "nt":
            return {"available": False,
                    "reason": "wsl.exe exists only on Windows"}
        if shutil.which("wsl.exe") is None:      # pragma: no cover - not Windows
            return {"available": False, "reason": "wsl.exe was not found"}
        return {"available": True, "reason": "",
                "note": ("separation only: the Windows drives are visible under "
                         "/mnt and the network is shared")}

    def argv(self, workspace: str, command: Sequence[str]) -> List[str]:
        argv = ["wsl.exe"]
        if self.distribution:
            argv += ["-d", self.distribution]
        argv += ["-u", self.user, "--cd", workspace or "/tmp", "--"]
        return argv + list(command)

    def run_python(self, files: Mapping[str, str], command: Sequence[str],
                   limits: ExecutionLimits) -> RawExecution:   # pragma: no cover
        workspace = self._materialise(files)
        argv = self.argv(str(workspace),
                         ["python3" if p == "python" else p for p in command])
        started = time.monotonic()
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, shell=False)
            try:
                out, err = proc.communicate(timeout=limits.timeout_seconds)
                timed_out = False
            except subprocess.TimeoutExpired:
                terminate_group(proc)
                out, err, timed_out = "", "", True
            return RawExecution(returncode=proc.returncode,
                                stdout=(out or "")[:MAX_CAPTURE],
                                stderr=(err or "")[:MAX_CAPTURE],
                                timed_out=timed_out,
                                elapsed_seconds=time.monotonic() - started,
                                backend=self.name,
                                security_level=self.security_level)
        finally:
            shutil.rmtree(workspace, ignore_errors=True)


def backend_for(policy: Any) -> ExecutionBackend:
    """Build the backend the resolved :class:`ExecutionPolicy` names."""
    name = getattr(policy, "backend", "windows_sandbox")
    if name == "windows_sandbox":
        from .windows_sandbox import WindowsSandboxBackend
        return WindowsSandboxBackend(
            runtime_dir=getattr(policy, "runtime_dir", ""),
            runtime_digest=getattr(policy, "runtime_digest", ""),
            interpreter=getattr(policy, "interpreter", "python.exe"),
            memory_mb=int(getattr(policy, "memory_mb", 2048)))
    if name == "restricted_host":
        from .windows_sandbox import RestrictedHostBackend
        return RestrictedHostBackend(
            acknowledged=bool(getattr(policy, "unsafe_acknowledged", False)))
    if name == "docker":
        return DockerExecutionBackend(image=getattr(policy, "image", DEFAULT_IMAGE),
                                      user=_docker_user(getattr(policy, "user",
                                                                "nobody")))
    if name == "wsl":
        return WslExecutionBackend(
            distribution=getattr(policy, "distribution", ""),
            user=getattr(policy, "user", "nobody"))
    return HostExecutionBackend()


def _docker_user(user: str) -> str:
    """``nobody`` means uid 65534; anything numeric is passed through."""
    text = str(user or "").strip()
    if not text or text == "nobody":
        return "65534:65534"
    return text
