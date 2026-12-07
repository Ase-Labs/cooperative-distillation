"""Where model-generated code runs, and what has to be true before it does.

The project's own documentation says ``SandboxRunner`` is not a security
boundary: it hardens a subprocess, and on Windows the POSIX resource limits it
relies on do not exist at all.  Model-generated code executed that way reaches
the user's files, processes and network under the user's own account.

v0.1.1 therefore makes the execution mode an explicit, recorded decision.  A
real run on an unisolated host is refused unless the operator acknowledges it
with ``--allow-unsafe-host-execution``, and the policy under which results were
produced becomes part of the artifacts.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict

import pytest

from cooperative_distillation.sandbox.isolation import (BACKENDS, DEFAULT_IMAGE,
                                                        ExecutionPolicy, docker_argv,
                                                        resolve_execution, wsl_argv)


@dataclass
class FakeConfig:
    execution: Dict[str, Any] = field(
        default_factory=lambda: {"backend": "restricted_host"})
    sandbox_timeout: float = 10.0
    sandbox_memory_mb: int = 1024


# --------------------------------------------------------------------------
# the refusal
# --------------------------------------------------------------------------

def test_a_real_run_on_the_bare_host_is_refused():
    policy = resolve_execution(FakeConfig(), require_isolation=True)
    assert policy.backend == "restricted_host"
    assert policy.permitted is False
    assert any("no sandbox" in reason for reason in policy.reasons)
    # the old spelling still loads, and means the same thing
    assert resolve_execution(FakeConfig(execution={"backend": "host"}),
                             require_isolation=True).backend == "restricted_host"


def test_the_refusal_names_both_ways_out():
    policy = resolve_execution(FakeConfig(), require_isolation=True)
    text = policy.refusal()
    assert "backend: windows_sandbox" in text
    assert "runtime_dir" in text
    assert "--allow-unsafe-host-execution" in text


def test_the_unsafe_opt_in_permits_it_and_says_so_in_the_record():
    policy = resolve_execution(FakeConfig(), allow_unsafe_host=True,
                               require_isolation=True)
    assert policy.permitted is True
    assert policy.unsafe_acknowledged is True
    assert any("explicitly acknowledged" in w for w in policy.warnings)
    payload = policy.as_dict()
    assert payload["isolation_claimed"] is False
    assert payload["unsafe_acknowledged"] is True


def test_the_simulation_does_not_need_the_opt_in():
    """The offline suite executes this repository's own generated tasks."""
    policy = resolve_execution(FakeConfig(), require_isolation=False)
    assert policy.permitted is True
    assert policy.unsafe_acknowledged is False


def test_an_unknown_backend_falls_back_to_host_and_warns():
    policy = resolve_execution(FakeConfig(execution={"backend": "kubernetes"}),
                               require_isolation=True)
    assert policy.backend == "host"
    assert policy.permitted is False
    assert any("unknown execution backend" in w for w in policy.warnings)


# --------------------------------------------------------------------------
# the isolated backends
# --------------------------------------------------------------------------

def test_docker_is_permitted_when_docker_is_installed():
    policy = resolve_execution(FakeConfig(execution={"backend": "docker"}),
                               require_isolation=True)
    if shutil.which("docker") is None:
        assert policy.permitted is False
        assert any("docker command was not found" in r for r in policy.reasons)
    else:
        assert policy.permitted is True
    assert policy.as_dict()["isolation_claimed"] is True


def test_the_container_invocation_satisfies_every_stated_requirement():
    argv = docker_argv(workspace="/scratch/run-001", memory_mb=512, cpus=0.5,
                       timeout_seconds=10.0)
    joined = " ".join(argv)
    # no network
    assert "--network none" in joined
    # unprivileged user, no capabilities, no privilege escalation
    assert "--user 65534:65534" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    # process, memory and cpu limits
    assert "--pids-limit 128" in joined
    assert "--memory 512m" in joined and "--memory-swap 512m" in joined
    assert "--cpus 0.50" in joined
    # its own temporary directory, nothing executable in it
    assert "--tmpfs /tmp:rw,noexec,nosuid,size=64m" in joined
    assert "--read-only" in joined
    # exactly one mount, and it is the scratch directory
    mounts = [argv[i + 1] for i, part in enumerate(argv) if part == "-v"]
    assert mounts == ["/scratch/run-001:/work:rw"]


def test_the_container_sees_no_model_or_run_directories():
    argv = docker_argv(workspace="/scratch/run-001")
    mounts = [argv[i + 1] for i, part in enumerate(argv) if part == "-v"]
    assert len(mounts) == 1
    for forbidden in ("models", "runs", "datasets", "/home", "C:\\Users"):
        assert forbidden not in mounts[0]


def test_the_container_carries_no_api_keys():
    argv = docker_argv(workspace="/scratch/run-001")
    passed = [argv[i + 1] for i, part in enumerate(argv) if part == "-e"]
    assert passed == ["PYTHONDONTWRITEBYTECODE=1", "PYTHONHASHSEED=0",
                      "CUDA_VISIBLE_DEVICES=-1"]
    for entry in passed:
        assert "KEY" not in entry.upper() and "TOKEN" not in entry.upper()
    # nothing is inherited either: no --env-file, no bare -e passthrough
    assert "--env-file" not in argv


def test_the_wsl_invocation_runs_unprivileged_in_the_scratch_directory():
    argv = wsl_argv(distribution="Ubuntu", user="nobody",
                    workspace="/mnt/scratch/run-001")
    assert argv[0] == "wsl.exe"
    assert "-u" in argv and argv[argv.index("-u") + 1] == "nobody"
    assert "--cd" in argv and argv[argv.index("--cd") + 1] == "/mnt/scratch/run-001"
    assert "-d" in argv and argv[argv.index("-d") + 1] == "Ubuntu"
    # -I -S: no user site packages, no site config, no inherited PYTHONPATH
    assert "-I" in argv and "-S" in argv


def test_wsl_on_a_non_windows_host_warns_rather_than_pretending():
    policy = resolve_execution(FakeConfig(execution={"backend": "wsl"}),
                               require_isolation=True)
    if os.name != "nt":
        assert any("not Windows" in w for w in policy.warnings)
    assert policy.backend == "wsl"


# --------------------------------------------------------------------------
# what the record says
# --------------------------------------------------------------------------

def test_the_policy_record_states_the_platform_and_its_limits():
    policy = resolve_execution(FakeConfig(), allow_unsafe_host=True)
    payload = policy.as_dict()
    assert payload["platform"]
    assert isinstance(payload["posix_resource_limits_available"], bool)
    assert "Only windows_sandbox and docker isolate" in payload["note"]


def test_a_windows_host_run_reports_that_it_has_no_resource_limits():
    policy = ExecutionPolicy(backend="host", permitted=True,
                             platform_name="Windows",
                             posix_limits_available=False)
    assert policy.as_dict()["posix_resource_limits_available"] is False


def test_the_backend_list_is_the_documented_one():
    assert BACKENDS[:2] == ("windows_sandbox", "restricted_host")
    assert "docker" in BACKENDS and "wsl" in BACKENDS
    assert DEFAULT_IMAGE.startswith("python:")


def test_docker_is_optional_and_never_required():
    """Nothing in the project may depend on a container runtime being present."""
    from pathlib import Path as _Path
    root = _Path(__file__).resolve().parents[1]
    # Pure-Python scan: a shell grep parses differently on Windows (drive-letter
    # colons, "Binary file ... matches" lines) and proves nothing extra.
    files = set()
    for path in (root / "src").rglob("*.py"):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "docker" in text:
            files.add(path.name)
    allowed = {"backends.py", "isolation.py", "windows_sandbox.py",
               "cli.py", "config.py"}
    assert files <= allowed, sorted(files)


def test_the_shipped_configuration_defaults_to_the_sandbox():
    """The default must be the sandbox, never a silent unisolated run."""
    from pathlib import Path

    from cooperative_distillation.config import load_config
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "config" / "experiment.yaml")
    policy = resolve_execution(config, require_isolation=True)
    assert config.execution.get("backend") == "windows_sandbox"
    assert policy.backend == "windows_sandbox"
    # and a configuration that asks for the bare host is still refused
    config.execution = {"backend": "restricted_host"}
    assert resolve_execution(config, require_isolation=True).permitted is False


@pytest.mark.skipif(os.name != "nt",
                    reason="the digest requirement binds real runs on Windows")
def test_a_real_sandbox_run_requires_a_registered_runtime_digest():
    """An empty expected digest verifies nothing; a real run must be refused."""
    with_dir = FakeConfig(execution={"backend": "windows_sandbox",
                                     "runtime_dir": "C:\\runtimes\\py311",
                                     "runtime_digest": ""})
    policy = resolve_execution(with_dir, require_isolation=True)
    assert policy.permitted is False
    assert any("runtime_digest" in reason for reason in policy.reasons)
    # with the digest registered the same policy is permitted
    pinned = FakeConfig(execution={"backend": "windows_sandbox",
                                   "runtime_dir": "C:\\runtimes\\py311",
                                   "runtime_digest": "a" * 64})
    assert resolve_execution(pinned, require_isolation=True).permitted is True
    # and the simulation path stays usable without one
    assert resolve_execution(with_dir, require_isolation=False).permitted is True
