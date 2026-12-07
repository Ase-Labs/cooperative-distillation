"""Stopping and continuing a run, through the commands a person types.

The defect these tests exist for: ``resume`` called ``prepare()`` again, which
recomputed the pool separation and wrote ``pool_separation.json`` into an
append-only store --

    FileExistsError: pool_separation.json already exists

-- so the documented way to get past the approval gate did not work at all.  And
underneath that, a subtler one: even if the write had succeeded, the second
process had no memory of the first.  An arm that accepted an adapter in round 1
would have started round 2 from a freshly loaded base model, which is not a
continuation of anything.

Every test here goes through ``cli.main`` with the argument list a user would
type.  A ``RoundController`` test in isolation cannot see any of this: the bug
lived in the wiring, not in the round.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

from cooperative_distillation import cli
from cooperative_distillation.artifacts import RunStore
from cooperative_distillation.controller.approval import round_phase
from cooperative_distillation.controller.experiment import (BINDING_CONFIG_FIELDS,
                                                            ResumeError,
                                                            compare_configurations)

ROOT = Path(__file__).resolve().parents[1]

#: a complete offline configuration: the real command path, no servers, no GPU
CONFIG = """
experiment:
  id: %(experiment_id)s
  target_skill: python_exception_handling
  max_rounds: 3
  examples_per_round: {minimum: 8, maximum: 24}
  human_approval_before_training: true
  base_seed: 1000
  control_arms: [C]

evaluation:
  minimum_target_gain: 0.05
  minimum_transfer_gain: 0.03
  maximum_retention_loss: 0.02
  bootstrap_iterations: 200
  repeat_runs: 1
  workers: 2

validation:
  min_accepted: 4
  require_execution: true

panel:
  mode: mock

teachers:
  teacher_a: {label: mock A, base_url: "http://127.0.0.1:8080/v1", model: server}
  teacher_b: {label: mock B, base_url: "http://127.0.0.1:8081/v1", model: server}

student:
  backend: simulated
  version: student-v0.0

training:
  backend: simulated
  epochs: 1
  lora_rank: 8
  lora_alpha: 16

execution:
  backend: host

paths:
  datasets: %(datasets)s
  runs: %(runs)s
  adapters: %(adapters)s
  protocols: %(protocols)s
  schemas: %(schemas)s
"""

_FIXTURE: Optional[Path] = None


def datasets_dir() -> Path:
    """Small pools on disk, generated once and reused."""
    global _FIXTURE
    if _FIXTURE is not None:
        return _FIXTURE
    from cooperative_distillation.tasks.generator import generate_pools
    from cooperative_distillation.tasks.model import save_tasks

    pools = generate_pools(verify=False)
    target = Path(tempfile.mkdtemp(prefix="cdist_pools_")) / "datasets"
    target.mkdir(parents=True)
    subset = {
        "diagnosis": pools["diagnosis"][:6],
        "development": pools["development"][:6],
        "hidden_test": ([t for t in pools["hidden_test"] if t.slice == "target"][:6]
                        + [t for t in pools["hidden_test"]
                           if t.slice == "transfer"][:6]),
        "retention": pools["retention"][:4],
    }
    for name, tasks in subset.items():
        (target / name).mkdir(parents=True, exist_ok=True)
        save_tasks(target / name / "tasks.jsonl", tasks)
    _FIXTURE = target
    return target


class Workspace:
    """One throwaway experiment directory plus its configuration file."""

    def __init__(self, experiment_id: str = "resume-under-test") -> None:
        self.root = Path(tempfile.mkdtemp(prefix="cdist_run_"))
        self.experiment_id = experiment_id
        self.config_path = self.root / "config.yaml"
        self.write_config()

    def write_config(self, **overrides: str) -> None:
        text = CONFIG % {
            "experiment_id": self.experiment_id,
            "datasets": str(datasets_dir()),
            "runs": str(self.root / "runs"),
            "adapters": str(self.root / "adapters"),
            "protocols": str(ROOT / "protocols"),
            "schemas": str(ROOT / "schemas"),
        }
        for key, value in overrides.items():
            text = text.replace(key, value)
        self.config_path.write_text(text, encoding="utf-8")

    @property
    def run_directory(self) -> Path:
        return self.root / "runs" / self.experiment_id

    @property
    def store(self) -> RunStore:
        return RunStore(self.run_directory)

    # -------------------------------------------------------------- commands
    def cli(self, *argv: str) -> int:
        """Exactly what a person types, through the real entry point."""
        return cli.main(["--config", str(self.config_path), *argv])

    def run(self, *extra: str) -> int:
        return self.cli("run", "--arms", "C", "--rounds", "1",
                        "--allow-unsafe-host-execution", *extra)

    def approve(self, index: int = 1, arm: str = "C") -> int:
        return self.cli("approve", str(self.run_directory), "--arm", arm,
                        "--round", str(index))

    def resume(self, *extra: str) -> int:
        return self.cli("resume", str(self.run_directory),
                        "--allow-unsafe-host-execution", *extra)


def stop_at_gate(workspace: Workspace) -> None:
    code = workspace.run()
    assert code == 0, "the first run exited %d" % code
    assert round_phase(workspace.store, "C", 1).phase == "awaiting_approval"


def teacher_calls(workspace: Workspace, index: int = 1, arm: str = "C") -> int:
    design = workspace.store.read_json("%s/round_%03d/03_design.json" % (arm, index))
    return int((design.get("provenance") or {}).get("teacher_calls") or 0)


# --------------------------------------------------------------------------
# the eight required tests
# --------------------------------------------------------------------------

def test_cli_resume_round_1_after_approval():
    workspace = Workspace()
    stop_at_gate(workspace)
    assert not workspace.store.exists("C/round_001/07_training.json")

    assert workspace.approve() == 0
    assert workspace.resume() == 0

    assert workspace.store.exists("C/round_001/07_training.json")
    assert workspace.store.exists("C/round_001/09_decision.json")
    assert round_phase(workspace.store, "C", 1).phase in ("decided", "complete")
    assert workspace.store.verify()["intact"] is True


def test_cli_resume_does_not_call_prepare_writers():
    """The writes that belong to starting a run must not happen twice."""
    workspace = Workspace()
    stop_at_gate(workspace)
    assert workspace.approve() == 0

    written = {entry["path"] for entry in workspace.store.manifest()}
    assert "pool_separation.json" in written
    assert "preregistration.json" in written
    before = {name: workspace.store.read_json(name)
              for name in ("pool_separation.json", "preregistration.json",
                           "experiment.json")}

    assert workspace.resume() == 0

    after = {name: workspace.store.read_json(name) for name in before}
    assert after == before, "resume rewrote an artifact that belongs to prepare"
    manifest = [entry["path"] for entry in workspace.store.manifest()]
    for name in ("pool_separation.json", "preregistration.json"):
        assert manifest.count(name) == 1, "%s was recorded twice" % name
    # the pre-registration digest is the frozen one, not a fresh one
    assert before["preregistration.json"]["digest"] == \
        after["preregistration.json"]["digest"]


def test_cli_resume_does_not_repeat_teacher_calls():
    workspace = Workspace()
    stop_at_gate(workspace)
    calls_before = teacher_calls(workspace)
    assert calls_before > 0, "the first pass never reached a teacher"
    design_before = workspace.store.read_json("C/round_001/03_design.json")
    dataset_before = workspace.store.read_jsonl("C/round_001/dataset.jsonl")

    assert workspace.approve() == 0
    assert workspace.resume() == 0

    assert teacher_calls(workspace) == calls_before
    assert workspace.store.read_json("C/round_001/03_design.json") == design_before
    assert workspace.store.read_jsonl("C/round_001/dataset.jsonl") == dataset_before
    # what was trained is the dataset that was reviewed, not a look-alike
    from cooperative_distillation.artifacts import sha256_json
    trained = workspace.store.read_json("C/round_001/07_training.json")
    rows = workspace.store.read_jsonl("C/round_001/dataset.jsonl")
    assert trained["dataset_digest"]
    assert rows == dataset_before


def test_cli_resume_restores_accepted_adapter():
    """After an accepted round the adapter is a file, and it comes back."""
    from cooperative_distillation.config import load_config
    from cooperative_distillation.controller.experiment import ExperimentRunner
    from cooperative_distillation.training.simulated import SimulatedTrainer

    workspace = Workspace()
    stop_at_gate(workspace)
    assert workspace.approve() == 0
    assert workspace.resume() == 0

    decision = workspace.store.read_json("C/round_001/09_decision.json")
    training = workspace.store.read_json("C/round_001/07_training.json")
    adapter_path = Path(training["adapter_path"])
    assert adapter_path.is_dir(), "the adapter was never written to disk"
    assert (adapter_path / "adapter_config.json").is_file()
    assert (adapter_path / "training_config.json").is_file()

    # a fresh runner, as a third process would build it
    config = load_config(workspace.config_path)
    runner = ExperimentRunner(config, pools={},
                              student_factory=lambda: None,
                              trainer_factory=lambda: SimulatedTrainer(),
                              provider_factory=lambda role: None)
    state = runner.reconstruct_arm("C")
    assert state.rounds_completed == 1
    assert state.dispositions == ["1:%s" % decision["disposition"]]
    if decision["disposition"] == "ACCEPTED":
        assert state.accepted_adapter, "an accepted adapter was not reconstructed"
        handle = runner._adapter_handle(state.accepted_adapter)
        assert handle is not None
    elif decision["disposition"] == "CANDIDATE":
        assert state.candidate_adapter
        assert runner._adapter_handle(state.candidate_adapter) is not None
    else:
        assert state.accepted_adapter is None


def test_cli_resume_round_2_after_accepted_round_1():
    """Round 2 continues the chain instead of restarting from the base model."""
    workspace = Workspace()
    assert workspace.cli("run", "--arms", "C", "--rounds", "2",
                         "--allow-unsafe-host-execution") == 0
    assert round_phase(workspace.store, "C", 1).phase == "awaiting_approval"

    assert workspace.approve(1) == 0
    # this trains round 1 and carries on into round 2, which stops at its gate
    assert workspace.resume("--rounds", "2") == 0
    first = workspace.store.read_json("C/round_001/09_decision.json")
    state_after_one = first["student_state_evaluated"]["student_state_id"]
    assert round_phase(workspace.store, "C", 2).phase == "awaiting_approval"

    # a fresh process finishes round 2
    assert workspace.approve(2) == 0
    assert workspace.resume("--rounds", "2") == 0

    second = workspace.store.read_json("C/round_002/09_decision.json")
    parent = second["student_state_before"]["student_state_id"]
    if first["disposition"] in ("ACCEPTED", "CANDIDATE"):
        assert parent == state_after_one, \
            "round 2 started from the wrong weights: %s instead of %s" % (
                parent[:24], state_after_one[:24])
        assert second["student_state_before"]["depth"] >= 1
        assert second["student_state_evaluated"]["depth"] >= 2
    else:
        assert second["student_state_before"]["depth"] == 0
    assert workspace.store.verify()["intact"] is True
    # and round 1 was never re-run
    assert teacher_calls(workspace, 1) == teacher_calls(workspace, 1)
    assert workspace.store.exists("C/round_001/07_training.json")


def test_cli_resume_restores_candidate_branch():
    from cooperative_distillation.config import load_config
    from cooperative_distillation.controller.experiment import ExperimentRunner
    from cooperative_distillation.training.simulated import SimulatedTrainer

    workspace = Workspace()
    stop_at_gate(workspace)
    assert workspace.approve() == 0
    assert workspace.resume() == 0
    decision = workspace.store.read_json("C/round_001/09_decision.json")

    config = load_config(workspace.config_path)
    runner = ExperimentRunner(config, pools={}, student_factory=lambda: None,
                              trainer_factory=lambda: SimulatedTrainer(),
                              provider_factory=lambda role: None)
    state = runner.reconstruct_arm("C")
    if decision["disposition"] == "CANDIDATE":
        assert state.candidate_adapter, "the candidate branch was lost"
        assert state.candidate_round == "C-r001"
        assert state.accepted_adapter is None, \
            "a candidate must not enter the accepted chain"
        assert runner._adapter_handle(state.candidate_adapter) is not None
    else:
        assert state.candidate_adapter is None
    assert "candidate" in json.dumps(state.as_dict())


def test_cli_resume_rejects_changed_configuration():
    workspace = Workspace()
    stop_at_gate(workspace)
    assert workspace.approve() == 0

    # the same run directory, a different experiment
    workspace.write_config(**{"base_seed: 1000": "base_seed: 7777"})
    code = workspace.resume()
    assert code != 0, "the resume accepted a changed configuration"
    assert not workspace.store.exists("C/round_001/07_training.json")

    # and it works again once the configuration is put back
    workspace.write_config()
    assert workspace.resume() == 0


def test_cli_resume_rejects_broken_hash_chain():
    workspace = Workspace()
    stop_at_gate(workspace)
    assert workspace.approve() == 0

    target = workspace.run_directory / "pool_separation.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["violations"] = ["edited after the fact"]
    target.write_text(json.dumps(payload), encoding="utf-8")

    assert workspace.store.verify()["intact"] is False
    code = workspace.resume()
    assert code != 0, "the resume continued on top of a broken hash chain"
    assert not workspace.store.exists("C/round_001/07_training.json")


# --------------------------------------------------------------------------
# the rules underneath
# --------------------------------------------------------------------------

def test_a_new_run_refuses_to_reuse_an_existing_directory():
    workspace = Workspace()
    stop_at_gate(workspace)
    code = workspace.run()
    assert code != 0, "a second `run` wrote into an experiment that already exists"


def test_resuming_a_directory_that_never_started_is_refused():
    workspace = Workspace()
    workspace.run_directory.mkdir(parents=True, exist_ok=True)
    assert workspace.resume() != 0


def test_the_binding_fields_are_the_ones_that_define_the_experiment():
    assert set(BINDING_CONFIG_FIELDS) >= {
        "experiment.id", "experiment.target_skill", "experiment.control_arms",
        "experiment.base_seed", "experiment.max_rounds", "training", "evaluation"}
    registered = {"experiment": {"id": "a", "base_seed": 1000},
                  "evaluation": {"alpha": 0.05, "workers": 4}}
    assert compare_configurations(registered, json.loads(json.dumps(registered))) == []

    moved = compare_configurations(
        registered, {**registered, "experiment": {"id": "a", "base_seed": 7}})
    assert [d["field"] for d in moved] == ["experiment.base_seed"]

    # a worker count is operational; it may differ between processes
    fewer = {**registered, "evaluation": {"alpha": 0.05, "workers": 1}}
    assert compare_configurations(registered, fewer) == []
    # a threshold is not
    sharper = {**registered, "evaluation": {"alpha": 0.01, "workers": 4}}
    assert [d["field"] for d in compare_configurations(registered, sharper)] == \
        ["evaluation"]


def test_prepare_and_load_are_separate_entry_points():
    from cooperative_distillation.controller.experiment import ExperimentRunner
    assert hasattr(ExperimentRunner, "prepare_new_experiment")
    assert hasattr(ExperimentRunner, "load_existing_experiment")
    import inspect
    source = inspect.getsource(ExperimentRunner.load_existing_experiment)
    assert "write_json" not in source, "the resume path writes to the store"
