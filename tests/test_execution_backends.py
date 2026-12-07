"""The backend is used, not described.

The defect these tests exist for: v0.1.1 built a hardened docker command line,
tested that the command line contained the right flags, wrote
``execution_policy.json`` saying ``backend: docker`` -- and then evaluated every
piece of model-generated code in a local subprocess.  An artifact that claims
isolation while the code runs on the host is worse than no claim at all.

The docker tests need a working daemon and a local image.  Where that is
missing they skip *loudly*: a skipped isolation test is recorded as "not
proven", never as a pass.  ``tools/build_sandbox_image.sh`` builds a usable
image offline.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pytest

from cooperative_distillation.sandbox.backends import (DockerExecutionBackend,
                                                       ExecutionLimits,
                                                       HostExecutionBackend,
                                                       WslExecutionBackend,
                                                       backend_for)
from cooperative_distillation.sandbox.isolation import resolve_execution
from cooperative_distillation.sandbox.runner import SandboxRunner

ROOT = Path(__file__).resolve().parents[1]

#: images tried in order; the first that exists locally is used
CANDIDATE_IMAGES = ("cdist-sandbox:py311", "python:3.11-slim", "python:3-slim")

SOLUTION = ("def handle(value):\n"
            "    try:\n"
            "        return int(value)\n"
            "    except (TypeError, ValueError):\n"
            "        return 0\n")
TESTS = [{"id": "t1", "args": ["3"], "expect_equals": 3},
         {"id": "t2", "args": ["nope"], "expect_equals": 0}]

_DOCKER: Optional[DockerExecutionBackend] = None
_DOCKER_REASON = ""


def docker_backend() -> Optional[DockerExecutionBackend]:
    """A usable docker backend, or None with the reason recorded."""
    global _DOCKER, _DOCKER_REASON
    if _DOCKER is not None or _DOCKER_REASON:
        return _DOCKER
    if shutil.which("docker") is None:
        _DOCKER_REASON = "the docker command is not installed"
        return None
    for image in CANDIDATE_IMAGES:
        candidate = DockerExecutionBackend(image=image)
        state = candidate.available()
        if state.get("available"):
            _DOCKER = candidate
            return _DOCKER
    _DOCKER_REASON = ("no usable image; tried %s. Build one offline with "
                      "`sh tools/build_sandbox_image.sh`."
                      % ", ".join(CANDIDATE_IMAGES))
    return None


def require_docker() -> DockerExecutionBackend:
    backend = docker_backend()
    if backend is None:
        pytest.skip("docker execution not provable here: %s" % _DOCKER_REASON)
    return backend


class FakeConfig:
    def __init__(self, **execution: Any) -> None:
        self.execution = {"backend": "restricted_host", **execution}
        self.sandbox_timeout = 10.0
        self.sandbox_memory_mb = 512


# --------------------------------------------------------------------------
# the interface
# --------------------------------------------------------------------------

def test_every_backend_states_its_own_security_level():
    assert HostExecutionBackend().security_level == "none"
    assert DockerExecutionBackend().security_level == "isolated"
    # WSL is separation, not isolation: /mnt/c is there and the network is shared
    assert WslExecutionBackend().security_level == "separation_only"
    assert WslExecutionBackend().safe_for_real_runs is False
    assert HostExecutionBackend().safe_for_real_runs is False
    assert DockerExecutionBackend().safe_for_real_runs is True


def test_the_policy_selects_the_backend_object():
    assert backend_for(resolve_execution(FakeConfig())).name == "restricted_host"
    docker = backend_for(resolve_execution(FakeConfig(backend="docker",
                                                      image="example:tag")))
    assert docker.name == "docker" and docker.image == "example:tag"
    assert backend_for(resolve_execution(FakeConfig(backend="wsl"))).name == "wsl"


def test_a_file_name_cannot_escape_the_workspace():
    with pytest.raises(ValueError):
        HostExecutionBackend().run_python({"../escape.py": "x = 1"},
                                          ["python", "-c", "pass"],
                                          ExecutionLimits())


def test_host_backend_requires_explicit_unsafe_permission():
    refused = resolve_execution(FakeConfig(), require_isolation=True)
    assert refused.permitted is False
    assert any("no sandbox" in reason for reason in refused.reasons)
    assert "--allow-unsafe-host-execution" in refused.refusal()

    allowed = resolve_execution(FakeConfig(), require_isolation=True,
                                allow_unsafe_host=True)
    assert allowed.permitted is True
    assert allowed.unsafe_acknowledged is True
    # and the backend it produces still refuses to call itself isolated
    assert backend_for(allowed).security_level == "none"


def test_wsl_is_not_offered_as_isolation():
    policy = resolve_execution(FakeConfig(backend="wsl"), require_isolation=True)
    backend = backend_for(policy)
    assert backend.security_level != "isolated"
    assert backend.safe_for_real_runs is False


# --------------------------------------------------------------------------
# the real container
# --------------------------------------------------------------------------

def test_docker_backend_executes_real_python_file():
    backend = require_docker()
    result = SandboxRunner(timeout_seconds=30.0, backend=backend).run(
        SOLUTION, "handle", TESTS)
    assert result.status == "passed", result.stderr[:400]
    assert result.passed_tests == 2
    assert result.backend == "docker"
    assert result.security_level == "isolated"


def test_docker_backend_has_no_network():
    backend = require_docker()
    result = SandboxRunner(timeout_seconds=30.0, backend=backend).run(
        "import socket\n"
        "def handle(value):\n"
        "    socket.setdefaulttimeout(3)\n"
        "    socket.create_connection(('1.1.1.1', 53))\n"
        "    return 'reached the network'\n",
        "handle", [{"id": "net", "args": [1], "expect_equals": "reached the network"}])
    assert result.status != "passed", "the container reached the network"
    joined = " ".join(o.exception for o in result.outcomes) + result.stderr
    assert "OSError" in joined or "gaierror" in joined or "Network" in joined \
        or result.status in ("error", "timeout"), joined[:300]


def test_docker_backend_cannot_read_host_user_directory():
    backend = require_docker()
    marker = Path(tempfile.mkdtemp()) / "private.txt"
    marker.write_text("a secret that lives on the host", encoding="utf-8")
    result = SandboxRunner(timeout_seconds=30.0, backend=backend).run(
        "import os\n"
        "def handle(value):\n"
        "    hits = []\n"
        "    for probe in (%r, os.path.expanduser('~'), '/home', '/root'):\n"
        "        try:\n"
        "            if os.path.isdir(probe):\n"
        "                hits.append(('dir', probe, sorted(os.listdir(probe))[:5]))\n"
        "            elif os.path.isfile(probe):\n"
        "                hits.append(('file', probe, open(probe).read()[:40]))\n"
        "        except OSError as exc:\n"
        "            hits.append(('denied', probe, type(exc).__name__))\n"
        "    return hits\n" % str(marker),
        "handle", [{"id": "probe", "args": [1], "check": "True"}])
    text = json.dumps([o.as_dict() for o in result.outcomes]) + result.stdout
    assert "a secret that lives on the host" not in text
    assert str(marker) not in text or "denied" in text
    # exactly one mount, and it is the scratch directory
    argv = backend.argv("/scratch/x", ["python", "-c", "pass"], ExecutionLimits())
    mounts = [argv[i + 1] for i, part in enumerate(argv) if part == "-v"]
    assert mounts == ["/scratch/x:/work:rw"]


def test_docker_backend_enforces_timeout():
    backend = require_docker()
    started = time.monotonic()
    result = SandboxRunner(timeout_seconds=5.0, backend=backend).run(
        "import time\n"
        "def handle(value):\n"
        "    time.sleep(120)\n"
        "    return 0\n",
        "handle", [{"id": "t", "args": [1], "expect_equals": 0}])
    elapsed = time.monotonic() - started
    assert result.status in ("timeout", "error"), result.status
    assert elapsed < 60.0, "the container ran for %.1f s" % elapsed


def test_docker_backend_cleans_up_container():
    backend = require_docker()
    before = set(backend.running_containers())
    SandboxRunner(timeout_seconds=30.0, backend=backend).run(
        SOLUTION, "handle", TESTS)
    SandboxRunner(timeout_seconds=5.0, backend=backend).run(
        "import time\ndef handle(v):\n    time.sleep(120)\n    return 0\n",
        "handle", [{"id": "t", "args": [1], "expect_equals": 0}])
    time.sleep(2.0)
    leaked = set(backend.running_containers()) - before
    assert not leaked, "containers were left behind: %s" % sorted(leaked)


def test_the_container_carries_no_credentials():
    backend = DockerExecutionBackend(image="example:tag")
    argv = backend.argv("/scratch/x", ["python", "-c", "pass"], ExecutionLimits())
    passed = [argv[i + 1] for i, part in enumerate(argv) if part == "-e"]
    for entry in passed:
        upper = entry.upper()
        for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH"):
            assert marker not in upper, entry
    assert "--env-file" not in argv
    joined = " ".join(argv)
    for flag in ("--network none", "--read-only", "--cap-drop ALL",
                 "--security-opt no-new-privileges", "--pids-limit", "--memory",
                 "--cpus", "--rm", "--user 65534:65534"):
        assert flag in joined, flag


# --------------------------------------------------------------------------
# the runner really uses it
# --------------------------------------------------------------------------

def test_experiment_runner_uses_selected_execution_backend():
    """The engines the runner builds must call the backend it was given."""
    from cooperative_distillation.config import load_config
    from cooperative_distillation.controller.experiment import ExperimentRunner
    from cooperative_distillation.student.runner import (SimulatedAbility,
                                                         SimulatedStudent)
    from cooperative_distillation.tasks.generator import generate_pools
    from cooperative_distillation.training.simulated import SimulatedTrainer

    class MarkerBackend(HostExecutionBackend):
        name = "marker"
        security_level = "test-only"

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def run_python(self, files, command, limits):
            self.calls += 1
            return super().run_python(files, command, limits)

    marker = MarkerBackend()
    config = load_config(ROOT / "config" / "experiment.yaml")
    # the shipped config points runs/ at the project tree; a test writes to a
    # temporary directory or not at all
    import tempfile
    config.runs_dir = tempfile.mkdtemp()
    config.adapters_dir = tempfile.mkdtemp()
    pools = generate_pools(verify=False)
    runner = ExperimentRunner(
        config, pools={k: v[:3] for k, v in pools.items()},
        student_factory=lambda: SimulatedStudent(
            SimulatedAbility(version="student-v0.0")),
        trainer_factory=lambda: SimulatedTrainer(),
        provider_factory=lambda role: None,
        evidence_class="SIMULATION", execution_backend=marker)
    engines = runner._engines(runner.student_factory())
    evaluation = engines[0]
    assert evaluation.runner.backend is marker
    assert engines[1].runner.backend is marker      # the validator too

    result = evaluation.runner.run(SOLUTION, "handle", TESTS)
    assert result.backend == "marker"
    assert marker.calls >= 1


def test_every_execution_result_names_its_backend():
    """A report can only claim isolation if the result itself says so."""
    result = SandboxRunner(timeout_seconds=10.0).run(SOLUTION, "handle", TESTS)
    payload = result.as_dict()
    assert payload["backend"] == "host"
    assert payload["security_level"] == "none"


def test_the_offline_image_builder_ships_with_the_project():
    script = ROOT / "tools" / "build_sandbox_image.sh"
    assert script.is_file()
    text = script.read_text(encoding="utf-8")
    assert "docker import" in text
    assert "--network none" in text          # it verifies the image it built
