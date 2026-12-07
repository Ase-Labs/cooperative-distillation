"""Command line entry point.

    python run.py doctor                  what is reachable, what is missing
    python run.py discover-models DIR     find trainable students and GGUF teachers
    python run.py init-datasets           build and verify the four pools
    python run.py check-pools             prove the pools do not overlap
    python run.py simulate                full offline run: arms A, B, C, D
    python run.py run --arms A,B,C        the real experiment
    python run.py report RUNDIR           rebuild the reports from artifacts
    python run.py verify RUNDIR           recompute the artifact hash chain
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .algorithms.contamination import ContaminationChecker, HiddenPoolLeak
from . import __version__
from .artifacts import RunStore
from .config import ExperimentConfig, load_config
from .report.generator import (claim_matrix, experiment_dashboard_html,
                               round_report_markdown)
from .controller import approval as approval_mod
from .tasks.generator import generate_pools
from .tasks.generic_control import (GenericControlMissing, build_generic_bank,
                                    load_generic_bank, write_generic_bank)
from .tasks.model import Task, load_tasks, save_tasks, to_zfabric_solve_task
from .tasks.pools import check_separation, pool_summary

POOL_FILES = {
    "diagnosis": "diagnosis/tasks.jsonl",
    "development": "development/tasks.jsonl",
    "hidden_test": "hidden_test/tasks.jsonl",
    "retention": "retention/tasks.jsonl",
}


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_pools(dataset_dir: str | Path) -> Dict[str, List[Task]]:
    base = Path(dataset_dir)
    pools: Dict[str, List[Task]] = {}
    for name, relative in POOL_FILES.items():
        path = base / relative
        if path.exists():
            pools[name] = load_tasks(path)
    return pools


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _run_stamp() -> str:
    """A per-invocation identifier, so no two runs share an output directory."""
    import os
    import time
    return "%s-%d" % (time.strftime("%Y%m%d-%H%M%S", time.gmtime()), os.getpid())


#: dtypes that are float16 under some spelling
_HALF = ("float16", "fp16", "half", "torch.float16")


def smoke_precision(*, cpu: bool, load_in_4bit: bool, dtype: str = "",
                    configured_dtype: str = "float32") -> tuple:
    """Resolve the smoke run's precision, or refuse the combination.

    Returns ``(dtype, refusal)``; ``refusal`` is an empty string when the
    combination is usable.  Kept separate from the command so the rule can be
    tested without a checkpoint, a GPU or transformers installed.
    """
    if cpu and load_in_4bit:
        return "", ("--cpu together with --load-in-4bit is refused: 4-bit "
                    "quantisation goes through bitsandbytes and needs CUDA. On CPU "
                    "it either fails at import or silently falls back, and a smoke "
                    "run that quietly changed its own configuration proves nothing "
                    "about the configuration it reported. Drop one of the two.")
    resolved = str(dtype or ("float32" if cpu else configured_dtype) or "float32")
    if cpu and resolved.lower() in _HALF:
        return "", ("float16 on CPU produces non-finite losses on most builds. "
                    "Under --cpu the default is float32; pass --dtype float32 or "
                    "drop --cpu.")
    return resolved, ""


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_init_datasets(args: argparse.Namespace) -> int:
    started = time.monotonic()
    pools = generate_pools(verify=not args.no_verify)
    base = Path(args.dataset_dir)
    summary: Dict[str, Any] = {}
    for name, tasks in pools.items():
        save_tasks(base / POOL_FILES[name], tasks)
        summary[name] = pool_summary(tasks)
    separation = check_separation(pools).as_dict()
    (base / "pool_summary.json").write_text(
        json.dumps({"pools": summary, "separation": separation}, indent=2,
                   ensure_ascii=False), encoding="utf-8")
    if args.export_zfabric:
        out = Path(args.export_zfabric)
        out.mkdir(parents=True, exist_ok=True)
        for name, tasks in pools.items():
            for task in tasks:
                (out / ("%s.task.json" % task.task_id.lower())).write_text(
                    json.dumps(to_zfabric_solve_task(task), indent=2,
                               ensure_ascii=False), encoding="utf-8")
    _print({"generated": {k: len(v) for k, v in pools.items()},
            "separation_clean": separation["clean"],
            "violations": separation["violation_count"],
            "seconds": round(time.monotonic() - started, 1),
            "written_to": str(base)})
    return 0 if separation["clean"] else 2


def cmd_check_pools(args: argparse.Namespace) -> int:
    pools = _load_pools(args.dataset_dir)
    if not pools:
        print("no pools found in %s; run init-datasets first" % args.dataset_dir)
        return 2
    report = check_separation(pools).as_dict()
    _print({"pools": {k: pool_summary(v) for k, v in pools.items()},
            "separation": report})
    return 0 if report["clean"] else 2


def cmd_discover_models(args: argparse.Namespace) -> int:
    """Scan a directory for trainable students and GGUF teachers."""
    base = Path(args.directory)
    if not base.exists():
        print("%s does not exist" % base)
        return 2
    students: List[Dict[str, Any]] = []
    teachers: List[Dict[str, Any]] = []
    for path in sorted(base.rglob("*.gguf")):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size < 50 * 1024 * 1024:
            continue
        teachers.append({"path": str(path), "gigabytes": round(size / 1e9, 2)})
    for child in sorted(p for p in base.iterdir() if p.is_dir()):
        config = child / "config.json"
        if not config.exists():
            continue
        try:
            meta = json.loads(config.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        weights = [p.name for p in child.iterdir()
                   if p.suffix == ".safetensors" or p.name.startswith("pytorch_model")]
        tokenizer = [p.name for p in child.iterdir()
                     if p.name in ("tokenizer.json", "tokenizer_config.json",
                                   "vocab.json")]
        if not weights or not tokenizer:
            continue
        try:
            total = sum(p.stat().st_size for p in child.rglob("*") if p.is_file())
        except OSError:
            total = 0
        hidden = int(meta.get("hidden_size") or 0)
        layers = int(meta.get("num_hidden_layers") or 0)
        arch = (meta.get("architectures") or ["?"])[0]
        approx_b = round((12 * layers * hidden * hidden) / 1e9, 2) if hidden and layers else None
        students.append({
            "name": child.name, "path": str(child), "architecture": arch,
            "hidden_size": hidden, "layers": layers,
            "approx_parameters_billions": approx_b,
            "gigabytes": round(total / 1e9, 2),
            "instruction_tuned": any(tag in child.name.lower()
                                     for tag in ("instruct", "chat", "it")),
            "suitable": bool(approx_b is not None and 0.2 <= approx_b <= 3.5),
        })
    students.sort(key=lambda s: (not s["suitable"], not s["instruction_tuned"],
                                 s["gigabytes"]))
    teachers.sort(key=lambda t: -t["gigabytes"])
    recommendation: Dict[str, Any] = {
        "student": next((s for s in students if s["suitable"] and s["instruction_tuned"]),
                        next((s for s in students if s["suitable"]), None)),
        "teacher_a": teachers[0] if teachers else None,
        "teacher_b": teachers[1] if len(teachers) > 1 else None,
        "note": ("A GGUF is an inference format. The student must be a trainable "
                 "checkpoint (config.json + safetensors + tokenizer); a GGUF student "
                 "can only be measured, not trained."),
    }
    if len(teachers) < 2:
        recommendation["teacher_b_hint"] = (
            "only one GGUF found here. A second teacher can be any other GGUF on the "
            "machine, or an external model configured with base_url and api_key_env.")
    _print({"scanned": str(base), "trainable_students": students,
            "gguf_candidates": teachers, "recommendation": recommendation})
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from .panel.autopilot import Autopilot
    from .panel.panel import TeacherPanel, TeacherSpec

    config = load_config(*args.config)
    report: Dict[str, Any] = {"config_files": config.source_files,
                              "unknown_sections": config.unknown_sections}
    autopilot = Autopilot(config.autopilot_path or None)
    report["autopilot"] = autopilot.status()
    try:
        report["hardware"] = autopilot.hardware()
    except Exception as exc:  # noqa: BLE001
        report["hardware"] = {"error": str(exc)}

    specs = [TeacherSpec(role=t.role, label=t.label, model_path=t.model_path,
                         base_url=t.base_url, port=t.port, device=t.device,
                         context=t.context, timeout_seconds=t.timeout_seconds,
                         extra_args=t.extra_args, api_key_env=t.api_key_env,
                         model_name=t.model, start_command=t.start_command,
                         stop_command=t.stop_command, health_url=t.health_url)
             for t in config.teachers]
    if specs:
        panel = TeacherPanel(specs, mode=config.panel_mode, autopilot=autopilot,
                             shared_port=config.panel_shared_port)
        try:
            report["panel"] = panel.preflight()
        except Exception as exc:  # noqa: BLE001
            report["panel"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        report["swap_plan"] = TeacherPanel.swap_plan(
            ["teacher_a", "teacher_b", "teacher_a"])
    pools = _load_pools(config.dataset_dir)
    report["pools"] = {k: len(v) for k, v in pools.items()}
    if pools:
        report["separation_clean"] = check_separation(pools).clean

    student_path = Path(config.student.model_path)
    report["student"] = {
        "backend": config.student.backend,
        "model_path": str(student_path),
        "exists": student_path.exists(),
        "trainable": (student_path / "config.json").exists(),
    }
    try:
        import torch  # noqa: F401
        report["torch"] = "available"
    except ImportError:
        report["torch"] = ("missing: real LoRA training needs torch, transformers, "
                           "peft, accelerate")
    report["next_steps"] = [
        "python run.py train-smoke --cpu   (prove the training path in minutes)",
        "python run.py run --arms A        (measure the noise floor, no training)",
        "python run.py power runs/<id>     (what effect can these pools detect?)",
        "see docs/ECHTES_TRAINING.md for the full order of operations",
    ]
    _print(report)
    problems = []
    if config.unknown_sections:
        problems.append("unknown configuration sections: %s" % config.unknown_sections)
    if not pools:
        problems.append("no evaluation pools: run init-datasets")
    if config.student.backend == "transformers" and not report["student"]["trainable"]:
        problems.append("student.model_path is not a trainable checkpoint")
    return 0 if not problems else 2


def _simulated_stack(config: ExperimentConfig, pools: Mapping[str, List[Task]]):
    from .providers.mock import MockTeacherProvider
    from .student.runner import SimulatedAbility, SimulatedStudent
    from .training.simulated import SimulatedTrainer

    category_of: Dict[str, str] = {}

    def student_factory():
        return SimulatedStudent(SimulatedAbility(version="student-v0.0"))

    def trainer_factory():
        return SimulatedTrainer(category_of=category_of,
                                adapters_dir=config.adapters_dir)

    providers: Dict[str, MockTeacherProvider] = {}

    def provider_factory(role: str):
        if role not in providers:
            providers[role] = MockTeacherProvider(name=role,
                                                  model="mock-%s" % role,
                                                  plant_defects=True)
        return providers[role]

    return student_factory, trainer_factory, provider_factory


def cmd_simulate(args: argparse.Namespace) -> int:
    from .controller.experiment import ExperimentRunner

    config = load_config(*args.config)
    config.experiment_id = args.experiment_id or (config.experiment_id + "-sim")
    config.human_approval_before_training = False
    config.max_rounds = args.rounds or config.max_rounds
    config.repeat_runs = args.repeats or 3
    pools = _load_pools(config.dataset_dir)
    if not pools:
        print("no pools found; run init-datasets first")
        return 2
    if args.limit:
        # keep every (pool, slice) group represented, otherwise a truncated run
        # silently loses the transfer slice and reports "no transfer measured"
        trimmed: Dict[str, List[Task]] = {}
        for name, tasks in pools.items():
            counts: Dict[str, int] = {}
            kept: List[Task] = []
            for task in tasks:
                counts[task.slice] = counts.get(task.slice, 0) + 1
                if counts[task.slice] <= args.limit:
                    kept.append(task)
            trimmed[name] = kept
        pools = trimmed

    arms = [a.strip().upper() for a in (args.arms or "A,B,C").split(",") if a.strip()]
    if "D" in arms:
        try:
            load_generic_bank(Path(config.dataset_dir) / "generic_control")
        except GenericControlMissing as exc:
            print("REFUSED: %s" % exc)
            return 5

    student_factory, trainer_factory, provider_factory = _simulated_stack(config, pools)
    events: List[Dict[str, Any]] = []

    def on_event(payload: Mapping[str, Any]) -> None:
        events.append(dict(payload))
        if args.verbose:
            print("  ·", json.dumps(payload, default=str)[:160])

    from .panel.panel import ResourceArbiter
    arbiter = ResourceArbiter(None, on_event=on_event)
    from .sandbox.backends import backend_for
    from .sandbox.isolation import resolve_execution
    sim_policy = resolve_execution(config, require_isolation=False,
                                   allow_unsafe_host=True)
    sim_backend = backend_for(sim_policy)
    if not sim_backend.available().get("available"):
        from .sandbox.backends import HostExecutionBackend
        print("execution backend %s is not usable here (%s); the simulation falls "
              "back to the host backend and records that it did"
              % (sim_backend.name, sim_backend.available().get("reason")))
        sim_backend = HostExecutionBackend()
    runner = ExperimentRunner(
        config, pools=pools, student_factory=student_factory,
        trainer_factory=trainer_factory, provider_factory=provider_factory,
        on_event=on_event, evidence_class="SIMULATION", arbiter=arbiter,
        execution_backend=sim_backend)
    try:
        runner.prepare()
    except GenericControlMissing as exc:
        print("REFUSED: %s" % exc)
        return 5
    for arm in arms:
        print("arm %s ..." % arm)
        result = runner.run_arm(arm, approve=True)
        print("   %s | dispositions %s"
              % (json.dumps(result.summary()["final"]),
                 json.dumps(result.summary()["dispositions"])))
    comparison = runner.compare_arms()
    budgets = runner.compare_budgets()
    _write_reports(runner, comparison, evidence_class="SIMULATION", budgets=budgets)
    runner.store.write_jsonl("events.jsonl", events, note="event stream",
                             overwrite=True)
    runner.close()
    _print({"run_directory": str(runner.root), "verdict": comparison["verdict"],
            "budget_comparable": budgets.get("comparable"),
            "resource_phases": arbiter.summary()["totals"]})
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    return _execute_run(args, arms=None, resume=False)


def _execute_run(args: argparse.Namespace, *, arms: Optional[Sequence[str]] = None,
                 resume: bool = False) -> int:
    from .controller.experiment import ExperimentRunner
    from .panel.autopilot import Autopilot
    from .panel.panel import ResourceArbiter, TeacherPanel, TeacherSpec
    from .providers.openai_compatible import OpenAICompatibleProvider
    from .sandbox.isolation import ExecutionPolicy, resolve_execution
    from .student.runner import ServerStudent, TransformersStudent
    from .training.lora_peft import LoraTrainer
    from .training.simulated import SimulatedTrainer

    config = load_config(*args.config)
    if getattr(args, "experiment_id", ""):
        config.experiment_id = args.experiment_id
    if resume:
        # a resume must not silently regenerate the round; the artifacts decide
        config.human_approval_before_training = True

    policy = resolve_execution(
        config, allow_unsafe_host=bool(getattr(args, "allow_unsafe_host_execution",
                                               False)))
    if not policy.permitted:
        print(policy.refusal())
        return 4

    from .sandbox.backends import backend_for
    execution_backend = backend_for(policy)
    availability = execution_backend.available()
    if not availability.get("available"):
        print("REFUSED: execution.backend is %r but it is not usable here: %s"
              % (policy.backend, availability.get("reason")))
        return 4
    print("executing model code with the %s backend (%s)"
          % (execution_backend.name, execution_backend.security_level))

    pools = _load_pools(config.dataset_dir)
    if not pools:
        print("no pools found; run init-datasets first")
        return 2

    from .controller.experiment import canonical_arm_order
    typed = [a.strip().upper() for a in
             (list(arms) if arms is not None
              else (getattr(args, "arms", "") or ",".join(config.control_arms)
                    ).split(","))
             if str(a).strip()]
    try:
        requested = canonical_arm_order(typed)
    except ValueError as exc:
        print("REFUSED: %s" % exc)
        return 3
    if requested != typed:
        print("arm order adjusted to %s (from %s): A first for the noise floor, "
              "D last because its budget is matched to what B/C actually realise"
              % (",".join(requested), ",".join(typed)))

    autopilot = Autopilot(config.autopilot_path or None)
    specs = [TeacherSpec(role=t.role, label=t.label, model_path=t.model_path,
                         base_url=t.base_url, port=t.port, device=t.device,
                         context=t.context, timeout_seconds=t.timeout_seconds,
                         extra_args=t.extra_args, api_key_env=t.api_key_env,
                         model_name=t.model, start_command=t.start_command,
                         stop_command=t.stop_command, health_url=t.health_url)
             for t in config.teachers]
    panel = TeacherPanel(specs, mode=config.panel_mode, autopilot=autopilot,
                         shared_port=config.panel_shared_port)
    needs_teachers = any(a in ("B", "C") for a in requested)
    preflight = panel.preflight() if needs_teachers else {
        "ready": True, "mode": panel.requested_mode,
        "note": "no arm in this run needs a teacher"}
    if not preflight.get("ready") and not getattr(args, "ignore_preflight", False):
        _print(preflight)
        print("preflight failed; fix the problems above or pass --ignore-preflight")
        return 2

    def student_factory():
        if config.student.backend == "transformers":
            return TransformersStudent(
                config.student.model_path, version=config.student.version,
                device=config.student.device, dtype=config.student.dtype,
                max_new_tokens=config.student.max_new_tokens,
                temperature=config.student.temperature, top_p=config.student.top_p,
                load_in_4bit=config.student.load_in_4bit,
                trust_remote_code=config.student.trust_remote_code)
        if config.student.backend == "simulated":
            from .student.runner import SimulatedAbility, SimulatedStudent
            return SimulatedStudent(SimulatedAbility(version=config.student.version))
        provider = OpenAICompatibleProvider(
            base_url=config.student.base_url or "http://127.0.0.1:8090/v1",
            model="server", name="student")
        return ServerStudent(provider, version=config.student.version,
                             temperature=config.student.temperature,
                             max_tokens=config.student.max_new_tokens)

    def trainer_factory():
        if config.training_backend == "simulated":
            return SimulatedTrainer(adapters_dir=config.adapters_dir)
        return LoraTrainer(config.student.model_path, config.adapters_dir,
                           device=config.student.device, dtype=config.student.dtype,
                           trust_remote_code=config.student.trust_remote_code)

    def provider_factory(role: str):
        return panel.ensure_loaded(role)

    evidence = "SIMULATION" if config.training_backend == "simulated" else "REAL"
    verbose = bool(getattr(args, "verbose", False))
    events: List[Dict[str, Any]] = []

    def on_event(payload: Mapping[str, Any]) -> None:
        events.append(dict(payload))
        if verbose:
            print("  ·", json.dumps(payload, default=str)[:160])

    arbiter = ResourceArbiter(panel, on_event=on_event)
    runner = ExperimentRunner(config, pools=pools, student_factory=student_factory,
                              trainer_factory=trainer_factory,
                              provider_factory=provider_factory,
                              evidence_class=evidence, on_event=on_event,
                              arbiter=arbiter, panel=panel,
                              execution_backend=execution_backend)
    from .controller.experiment import ResumeError
    try:
        runner.prepare(resume=resume)
    except GenericControlMissing as exc:
        print("REFUSED: %s" % exc)
        return 5
    except ResumeError as exc:
        print("REFUSED: %s" % exc)
        return 6
    runner.store.write_json("panel.json", panel.summary(),
                            note="teacher panel state", overwrite=True)
    runner.store.write_json(
        "execution_policy.json",
        {**policy.as_dict(),
         "backend_in_use": execution_backend.describe(),
         "note": ("backend_in_use is the object the evaluation actually calls, "
                  "not a description of one. Compare it with the per-result "
                  "'backend' field in 08_evaluation.json.")},
        note="how model-generated code is executed", overwrite=True)
    try:
        for arm in requested:
            print("arm %s ..." % arm)
            runner.run_arm(arm, rounds=getattr(args, "rounds", None),
                           approve=bool(getattr(args, "approve", False)),
                           resume=resume)
        comparison = runner.compare_arms()
        budgets = runner.compare_budgets()
        _write_reports(runner, comparison, evidence_class=evidence,
                       panel=panel.summary(), budgets=budgets)
    except HiddenPoolLeak as exc:
        print("REFUSED: %s" % exc)
        return 3
    except GenericControlMissing as exc:
        print("REFUSED: %s" % exc)
        return 5
    finally:
        panel.stop_all()
        runner.store.write_jsonl("events.%d.jsonl" % len(
            [p for p in runner.store.root.glob("events.*.jsonl")]), events,
            note="event stream", overwrite=True)
        runner.close()
    _print({"run_directory": str(runner.root),
            "resource_phases": arbiter.summary()["totals"]})
    return 0


def _write_reports(runner: Any, comparison: Mapping[str, Any], *,
                   evidence_class: str, panel: Optional[Mapping[str, Any]] = None,
                   budgets: Optional[Mapping[str, Any]] = None) -> None:
    store: RunStore = runner.store
    rounds: List[Dict[str, Any]] = []
    for arm, result in runner.results.items():
        for outcome in result.rounds:
            record = {
                "arm": arm, "round_index": outcome.index,
                "status": outcome.status,
                "decision": outcome.decision.as_dict() if outcome.decision else {},
                "attribution": (outcome.attribution.as_dict()
                                if outcome.attribution else {}),
                "dataset": outcome.dataset.as_dict() if outcome.dataset else {},
                "validation": outcome.validation.as_dict() if outcome.validation else {},
                "training": outcome.training.as_dict() if outcome.training else {},
                "proposal": outcome.proposal.as_dict() if outcome.proposal else {},
                "cooperation": (outcome.cooperation.as_dict(include_prompts=False)
                                if outcome.cooperation else {}),
                "dataset_source": outcome.dataset_source,
                "provenance": outcome.provenance,
                "disposition": outcome.disposition,
                "student_state_before": outcome.student_state_before,
                "student_state_after": outcome.student_state_after,
                "budget": outcome.budget,
                "resources": outcome.resource_report,
            }
            rounds.append(record)
            store.write_text("report/%s_round_%03d.md" % (arm, outcome.index),
                             round_report_markdown(record),
                             note="round report", overwrite=True)
    profile = runner.history.profile(runner.config.experiment_id)
    claims = claim_matrix(comparison, thresholds=runner.config.thresholds.as_dict(),
                          repetitions=1, evidence_class=evidence_class)
    store.write_json("report/claim_matrix.json", [c.as_dict() for c in claims],
                     note="generated claim matrix", overwrite=True)
    store.write_json("report/learning_profile.json", profile,
                     note="empirical learning profile", overwrite=True)
    if budgets is not None:
        store.write_json("report/budget_comparison.json", dict(budgets),
                         note="control arm budget comparability", overwrite=True)
    html_text = experiment_dashboard_html(
        title="Adaptive kooperative Mikro-Destillation — %s"
              % runner.config.experiment_id,
        comparison=comparison, claims=claims, rounds=rounds, profile=profile,
        separation=runner.separation, panel=panel, evidence_class=evidence_class,
        budgets=budgets,
        generated_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    store.write_text("report/dashboard.html", html_text, note="dashboard",
                     overwrite=True)



def cmd_init_generic_control(args: argparse.Namespace) -> int:
    """Freeze the generic candidate bank that arm D draws from.

    Run once, before the experiment.  The bank must not see the student, so this
    is a separate command rather than a step inside a run: a bank built during a
    run could not honestly claim ``generated_before_experiment``.
    """
    config = load_config(*args.config)
    pools = _load_pools(config.dataset_dir)
    checker = None
    if pools.get("hidden_test"):
        checker = ContaminationChecker().add_pool(
            "hidden_test", [(t.task_id, t.instruction, t.reference_solution)
                            for t in pools["hidden_test"]])
        if pools.get("development"):
            checker.add_pool(
                "development", [(t.task_id, t.instruction, t.reference_solution)
                                for t in pools["development"]], blocking=False)
    else:
        print("warning: no hidden pool found, so the bank cannot be checked for "
              "contamination. Run init-datasets first.")
    examples, manifest = build_generic_bank(
        size=args.size, target_skill=config.target_skill, contamination=checker)
    target = Path(args.dataset_dir or config.dataset_dir) / "generic_control"
    write_generic_bank(target, examples, manifest)
    bank = load_generic_bank(target)
    _print({"written_to": str(target), "manifest": manifest,
            "verification": bank.verify(),
            "note": ("arm D draws from this bank. It never sees the student, and a "
                     "run that requests arm D without it stops instead of falling "
                     "back to the single-teacher path.")})
    return 0 if bank.verify()["intact"] else 2


def cmd_approve(args: argparse.Namespace) -> int:
    """Grant the human approval for one pending round."""
    store = RunStore(args.run_directory)
    pending = approval_mod.pending_rounds(store)
    if args.arm and args.round:
        targets = [(args.arm, int(args.round))]
    elif args.all:
        targets = [(p.arm, p.index) for p in pending if not p.approval]
    else:
        waiting = [p for p in pending if not p.approval]
        if len(waiting) != 1:
            _print({"pending": [p.as_dict() for p in pending],
                    "hint": ("name the round with --arm and --round, or use --all"
                             if waiting else "nothing is waiting for approval")})
            return 2
        targets = [(waiting[0].arm, waiting[0].index)]

    granted: List[Dict[str, Any]] = []
    for arm, index in targets:
        try:
            granted.append(approval_mod.grant_approval(
                store, arm, index, approved_by=args.by, note=args.note))
        except approval_mod.ApprovalError as exc:
            _print({"error": str(exc), "arm": arm, "round": index})
            return 2
    _print({"approved": granted,
            "next": "python run.py resume %s" % args.run_directory})
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    """Continue a run at whatever step is open.

    Two different situations both mean "continue":

    * a round is sitting at the approval gate and has been approved -- it is
      resumed from its own artifacts, without calling a teacher again;
    * every started round is finished and the next one has not begun -- with
      ``--rounds`` the run simply carries on, on top of whatever adapter the
      earlier rounds accepted.

    v0.1.1 only understood the first and printed a hint for the second, so there
    was no way to reach round 2 of an existing run at all.
    """
    store = RunStore(args.run_directory)
    if not store.exists("experiment.json"):
        _print({"error": "no experiment.json in %s; there is nothing to resume"
                         % args.run_directory})
        return 2
    pending = approval_mod.pending_rounds(store)
    plans = [approval_mod.resume_plan(store, p.arm, p.index) for p in pending]
    ready = [p for p in pending if p.approval]
    blocked = [p for p in pending if not p.approval]

    recorded = store.read_json("experiment.json")
    known_arms = [str(a).upper() for a in
                  ((recorded.get("experiment") or {}).get("control_arms") or [])]
    if ready:
        arms = sorted({p.arm for p in ready})
    elif blocked:
        _print({"pending": [p.as_dict() for p in pending], "plans": plans,
                "hint": "approve a round first: python run.py approve %s"
                        % args.run_directory})
        return 2
    elif getattr(args, "rounds", None):
        # nothing is waiting: continue the arms this experiment declared
        arms = known_arms or ["C"]
    else:
        _print({"pending": [], "plans": [],
                "hint": ("nothing is waiting for approval and every started round "
                         "is finished. Pass --rounds N to continue this run with "
                         "further rounds.")})
        return 2

    if args.dry_run:
        _print({"would_resume": [p.as_dict() for p in ready] or arms,
                "plans": plans})
        return 0
    return _execute_run(args, arms=arms, resume=True)


def cmd_sandbox_runtime(args: argparse.Namespace) -> int:
    """Register the embedded CPython the Windows Sandbox will be allowed to run."""
    from .sandbox.windows_sandbox import verify_runtime

    report = verify_runtime(args.runtime_dir, interpreter=args.interpreter)
    if not report.get("present"):
        print("REFUSED: %s" % "; ".join(report.get("problems") or
                                        ["runtime directory not found"]))
        return 2
    _print(report)
    print("\nTrage in config/experiment.yaml ein:\n"
          "execution:\n  backend: windows_sandbox\n"
          "  runtime_dir: %s\n  runtime_digest: %s"
          % (args.runtime_dir, report["runtime_digest"]))
    return 0


def cmd_wsb_smoke(args: argparse.Namespace) -> int:
    """The Windows-Sandbox smoke run: one valid, one wrong, one hanging example.

    On Windows with the Sandbox feature enabled this launches the sandbox and
    takes the results back; anywhere else it builds and audits the bundle, then
    says exactly what remains to be run and where.  A bundle that was only
    built is reported as built, never as executed.
    """
    from .sandbox.backends import ExecutionLimits
    from .sandbox.runner import _HARNESS
    from .sandbox.windows_sandbox import (WindowsSandboxBackend, audit_bundle,
                                          build_bundle, intake_results, write_wsb)

    config = load_config(*args.config)
    section = config.execution or {}
    runtime_dir = args.runtime_dir or str(section.get("runtime_dir") or "")
    runtime_digest = args.runtime_digest or str(section.get("runtime_digest") or "")

    tests = [{"id": "normal", "args": ["3"], "expect_equals": 3},
             {"id": "edge", "args": [""], "expect_equals": 0},
             {"id": "error", "args": [None], "expect_equals": 0}]
    examples = [
        {"example_id": "SMOKE-VALID", "entry_point": "handle", "tests": tests,
         "code": "def handle(v):\n    try:\n        return int(v)\n"
                 "    except (TypeError, ValueError):\n        return 0\n"},
        {"example_id": "SMOKE-WRONG", "entry_point": "handle", "tests": tests,
         "code": "def handle(v):\n    try:\n        return int(v)\n"
                 "    except ValueError:\n        return 0\n"},
        {"example_id": "SMOKE-TIMEOUT", "entry_point": "handle", "tests": tests,
         "timeout_seconds": 3.0,
         "code": "import time\ndef handle(v):\n    time.sleep(120)\n"
                 "    return 0\n"},
    ]

    backend = WindowsSandboxBackend(runtime_dir=runtime_dir,
                                    runtime_digest=runtime_digest)
    state = backend.available()
    report: Dict[str, Any] = {"marker": "TECHNICAL_SMOKE",
                              "claim": ("technical execution only; no statement "
                                        "about model learning"),
                              "backend": backend.describe()}
    if state.get("available"):                    # pragma: no cover - Windows
        bundle, outcome = backend.run_batch(examples, harness=_HARNESS,
                                            limits=ExecutionLimits(
                                                timeout_seconds=10.0),
                                            bundle_id="wsb-smoke-%s" % _run_stamp())
        results = {r.example_id: r for r in outcome.results}
        report["bundle"] = bundle.as_dict()
        report["outcome"] = outcome.as_dict()
        if outcome.raw.get("preflight"):
            report["preflight"] = outcome.raw["preflight"]
        report["verdict"] = {
            "gültiges Beispiel": "akzeptiert"
            if results["SMOKE-VALID"].accepted else "FEHLER",
            "falsches Beispiel": "verworfen"
            if not results["SMOKE-WRONG"].accepted else "FEHLER",
            "Timeout-Beispiel": "verworfen"
            if not results["SMOKE-TIMEOUT"].accepted else "FEHLER",
            "Netzwerk": "deaktiviert (per .wsb-Konfiguration)",
            "Runtime-Integrität": "bestätigt"
            if outcome.runtime.get("digest_matches") else "NICHT BESTÄTIGT",
        }
        _print(report)
        good = (results["SMOKE-VALID"].accepted
                and not results["SMOKE-WRONG"].accepted
                and not results["SMOKE-TIMEOUT"].accepted
                and outcome.runtime.get("digest_matches"))
        return 0 if good else 2

    bundle = build_bundle(examples, harness=_HARNESS, runtime_dir=runtime_dir,
                          runtime_digest=runtime_digest,
                          bundle_id="wsb-smoke-%s" % _run_stamp())
    wsb = write_wsb(bundle, runtime_dir=runtime_dir)
    audit = audit_bundle(bundle)
    report.update({
        "executed": False,
        "reason_not_executed": state.get("reason"),
        "bundle": bundle.as_dict(),
        "bundle_audit": audit,
        "wsb": str(wsb),
        "next_step": ("auf dem Windows-Zielsystem ausführen: "
                      "python run.py wsb-smoke --runtime-dir <pfad> "
                      "--runtime-digest <digest>"),
    })
    _print(report)
    return 0 if audit.get("ok") else 2


def cmd_train_smoke(args: argparse.Namespace) -> int:
    """One tiny real LoRA run: proves the training path before it costs anything.

    This is the acceptance criterion of the plan's phase 4 in one command --
    "the whole sequence is technically reproducible once; the model does not have
    to get better yet".  It trains a handful of examples for one epoch, saves an
    adapter, attaches it to the student, generates one answer with it and detaches
    it again.  Minutes on a CPU with a 135M student, and it fails loudly on the
    three things that actually go wrong first: missing packages, LoRA target
    modules that do not exist in this architecture, and a loss that is not finite.
    """
    import math

    from .student.identity import adapter_reference, checkpoint_identity
    from .student.runner import TransformersStudent
    from .tasks.model import load_tasks
    from .training.base import TrainingConfig
    from .training.lora_peft import LoraTrainer

    config = load_config(*args.config)
    # argument contradictions first: they are wrong regardless of what is on disk
    dtype, refusal = smoke_precision(cpu=bool(args.cpu),
                                     load_in_4bit=bool(args.load_in_4bit),
                                     dtype=args.dtype,
                                     configured_dtype=config.student.dtype)
    if refusal:
        print(refusal)
        return 2

    model_path = args.model or config.student.model_path
    if not Path(model_path).exists():
        print("student checkpoint not found: %s\n"
              "Set student.model_path in config/student.yaml, or pass --model. "
              "It must be a trainable checkpoint (config.json + safetensors + "
              "tokenizer), not a .gguf file." % model_path)
        return 2

    pools = _load_pools(config.dataset_dir)
    source = pools.get("diagnosis") or []
    if not source:
        print("no tasks found; run init-datasets first")
        return 2
    rows = [{"example_id": task.task_id,
             "instruction": "Fix the exception handling in the function below.",
             "input": task.buggy_code,
             "output": task.reference_solution}
            for task in source[:args.examples]]

    training = TrainingConfig(
        learning_rate=float(args.learning_rate), epochs=1, lora_rank=4, lora_alpha=8,
        batch_size=1, gradient_accumulation=2, max_sequence_length=args.max_length,
        validation_split=0.25, seed=config.training.seed,
        gradient_checkpointing=False, load_in_4bit=args.load_in_4bit)

    # A fixed adapter name would let a previous run's directory stand in for
    # this one's output: `adapter.exists()` would be true before anything was
    # trained.  The id is unique per run and the target must be empty.
    adapter_id = args.adapter_id or ("smoke-%s" % _run_stamp())
    target = Path(config.adapters_dir) / adapter_id
    if target.exists() and any(target.iterdir()):
        print("refusing to write into a non-empty adapter directory: %s\n"
              "Pass --adapter-id with a fresh name." % target)
        return 2

    trainer = LoraTrainer(model_path, config.adapters_dir,
                          device="cpu" if args.cpu else config.student.device,
                          dtype=dtype,
                          trust_remote_code=config.student.trust_remote_code)
    print("training %d examples on %s (adapter %s) ..."
          % (len(rows), model_path, adapter_id))
    result = trainer.train(rows, training, adapter_id=adapter_id)
    report: Dict[str, Any] = {
        "marker": "TECHNICAL_SMOKE",
        "claim": "none: this run proves the training path executes, nothing about "
                 "learning. It must not appear in the claim matrix as evidence.",
        "device": "cpu" if args.cpu else config.student.device,
        "resolved_dtype": dtype,
        "resolved_dtype_used_by": ["LoraTrainer", "TransformersStudent",
                                   "adapter check", "test generation"],
        "configured_student_dtype": config.student.dtype,
        "load_in_4bit": bool(args.load_in_4bit),
        "adapter_id": adapter_id,
        "training": result.as_dict(),
        "training_config": training.as_dict(),
    }
    adapter = Path(str(result.adapter))

    # existence is not enough: name the files that have to be there
    required = ("adapter_model.safetensors", "adapter_config.json",
                "training_config.json")
    present = sorted(p.name for p in adapter.glob("*")) if adapter.is_dir() else []
    missing = [name for name in required if name not in present]
    report["adapter_files"] = present
    report["adapter_files_required"] = list(required)
    report["adapter_files_missing"] = missing
    report["adapter_written"] = bool(adapter.is_dir() and not missing)

    losses = {"first": result.train_loss_first, "final": result.train_loss_final}
    report["losses"] = losses
    report["loss_finite"] = all(
        value is not None and isinstance(value, (int, float))
        and math.isfinite(float(value)) for value in losses.values())

    from .student.identity import checkpoint_report
    report["identity"] = {
        **checkpoint_report(model_path, label=config.student.version),
        "base_checkpoint_id": checkpoint_identity(model_path,
                                                  label=config.student.version),
        "adapter": adapter_reference(adapter, adapter_id=adapter_id).as_dict()
        if adapter.is_dir() else {},
    }
    trainer.release()

    print("adapter saved, now attaching it to the student ...")
    # the SAME resolved dtype as the trainer -- the configured student.dtype is
    # not consulted again.  A float32 trainer next to a float16 student would
    # smoke-test two configurations and report one.
    student = TransformersStudent(model_path, device="cpu" if args.cpu
                                  else config.student.device,
                                  dtype=dtype,
                                  max_new_tokens=128,
                                  trust_remote_code=config.student.trust_remote_code)
    task = source[0]
    # three separate facts, three separate fields: an attach that worked but a
    # detach that did not is a different failure from a generation that hung
    lifecycle: Dict[str, Any] = {"adapter_attached": False,
                                 "generation_completed": False,
                                 "adapter_detached": False}
    try:
        state_before = student.state().as_dict()
        student.attach_adapter(str(adapter))
        lifecycle["adapter_attached"] = student.identity().get("adapter") is not None
        lifecycle["student_state_with_adapter"] = student.state().as_dict()

        with_adapter = student.answer(task, seed=1)
        lifecycle["generation_completed"] = True
        lifecycle["generated_characters"] = len(with_adapter.text)
        lifecycle["code_extracted"] = bool(with_adapter.extraction.code)
        lifecycle["defines_entry_point"] = with_adapter.extraction.has_entry_point
        lifecycle["extraction_strategy"] = with_adapter.extraction.strategy

        student.detach_adapter()
        # the check the order asks for by name
        lifecycle["adapter_detached"] = student.identity()["adapter"] is None
        lifecycle["student_state_restored"] = (
            student.state().student_state_id == state_before["student_state_id"])
    except Exception as exc:  # noqa: BLE001 - this is the thing under test
        lifecycle["error"] = "%s: %s" % (type(exc).__name__, exc)
    finally:
        student.release()
    report["adapter_lifecycle"] = lifecycle

    lifecycle_ok = bool(lifecycle["adapter_attached"]
                        and lifecycle["generation_completed"]
                        and lifecycle["adapter_detached"])
    passed = bool(report["adapter_written"] and report["loss_finite"] and lifecycle_ok)
    report["passed"] = passed
    report["verdict"] = (
        "TECHNICAL_SMOKE passed: the required adapter files exist, both losses are "
        "finite, and the adapter was attached, generated with and detached again. "
        "This says nothing about whether the model improved and must not be cited "
        "as if it did."
        if passed
        else "TECHNICAL_SMOKE failed; see adapter_files_missing, losses and "
             "adapter_lifecycle above")
    _print(report)
    return 0 if passed else 2


def cmd_power(args: argparse.Namespace) -> int:
    """What effect can these pools actually detect, and what would be needed?

    This is the question to answer *before* spending GPU hours, and it is
    answered from arm A: the same untrained student measured twice gives the
    standard deviation of the paired differences, which is the only input the
    power calculation needs that cannot be guessed.
    """
    from .algorithms import stats as st

    config = load_config(*args.config)
    store = RunStore(args.run_directory)
    if not store.exists("A/noise_floor.json"):
        print("no arm A measurement in %s. Run `simulate --arms A` or "
              "`run --arms A` first: without a noise floor a power statement "
              "would be a guess." % args.run_directory)
        return 2
    noise = store.read_json("A/noise_floor.json")
    th = config.thresholds
    rows: Dict[str, Any] = {}
    for pool, paired in (noise.get("paired") or {}).items():
        n = int(paired.get("n") or 0)
        sd = float(paired.get("sd_diff") or 0.0)
        observed = abs(float(paired.get("delta") or 0.0))
        target = (th.minimum_transfer_gain if "transfer" in pool
                  else th.maximum_retention_loss if pool == "retention"
                  else th.minimum_target_gain)
        mde = st.mde_paired(n, sd, alpha=th.alpha, power=th.power)
        need = st.required_n_paired(target, sd, alpha=th.alpha, power=th.power)
        rows[pool] = {
            "items": n,
            "repeat_runs": int(config.repeat_runs),
            "sd_of_paired_differences": round(sd, 4),
            "noise_floor_absolute_delta": round(observed, 4),
            "required_gain": target,
            "minimal_detectable_effect": round(mde, 4),
            "detectable_now": bool(mde <= target),
            "items_required_for_required_gain": need,
            "items_missing": max(0, need - n),
            # sd of a mean over k attempts falls with sqrt(k); this is the crude
            # but correct-in-direction estimate of how many repeats would help
            "repeats_required_estimate": (
                int(math.ceil(config.repeat_runs * (mde / target) ** 2))
                if target > 0 and mde > target else int(config.repeat_runs)),
        }
    verdict: List[str] = []
    blocked = [k for k, v in rows.items() if not v["detectable_now"]]
    if blocked:
        verdict.append(
            "These pools cannot detect the pre-registered thresholds: %s. "
            "Raising the thresholds instead of the sample size would be "
            "self-deception."
            % ", ".join("%s needs %d items (has %d) or about %d repeats"
                        % (k, rows[k]["items_required_for_required_gain"],
                           rows[k]["items"], rows[k]["repeats_required_estimate"])
                        for k in blocked))
    else:
        verdict.append("every pool can detect its pre-registered threshold at "
                       "alpha=%.2f and power=%.2f" % (th.alpha, th.power))
    payload = {"run_directory": str(args.run_directory), "pools": rows,
               "thresholds": th.as_dict(), "verdict": verdict}
    store.write_json("power_analysis.json", payload, note="power analysis",
                     overwrite=True)
    _print(payload)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    store = RunStore(args.run_directory)
    comparison = store.read_json("comparison.json") if store.exists("comparison.json") \
        else {"arms": {}, "verdict": []}
    claims = store.read_json("report/claim_matrix.json") \
        if store.exists("report/claim_matrix.json") else []
    _print({"comparison": comparison.get("verdict"), "claims": claims,
            "chain": store.verify()})
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    store = RunStore(args.run_directory)
    report = store.verify()
    _print(report)
    return 0 if report["intact"] else 2


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    root = _root()
    default_configs = [str(root / "config" / name) for name in
                       ("experiment.yaml", "teachers.yaml", "student.yaml",
                        "training.yaml")]
    parser = argparse.ArgumentParser(
        prog="cooperative-distillation",
        description="Adaptive cooperative micro-distillation, v%s" % __version__)
    parser.add_argument("--version", action="version",
                        version="%(prog)s " + __version__)
    parser.add_argument("--config", action="append", default=None,
                        help="configuration file (repeatable; later files win)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init-datasets", help="generate and verify the four pools")
    p.add_argument("--dataset-dir", default=str(root / "datasets"))
    p.add_argument("--no-verify", action="store_true",
                   help="skip executing every task (not recommended)")
    p.add_argument("--export-zfabric", default="",
                   help="also export zfabric-solve-task-v1 files to this directory")
    p.set_defaults(func=cmd_init_datasets)

    p = sub.add_parser("init-generic-control",
                       help="freeze the generic bank arm D draws from")
    p.add_argument("--size", type=int, default=500)
    p.add_argument("--dataset-dir", default="")
    p.set_defaults(func=cmd_init_generic_control)

    p = sub.add_parser("approve", help="grant human approval for a pending round")
    p.add_argument("run_directory")
    p.add_argument("--arm", default="")
    p.add_argument("--round", default="")
    p.add_argument("--all", action="store_true")
    p.add_argument("--by", default="human")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_approve)

    p = sub.add_parser("resume", help="continue a run after approval")
    p.add_argument("run_directory")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--experiment-id", default="")
    p.add_argument("--approve", action="store_true")
    p.add_argument("--ignore-preflight", action="store_true")
    p.add_argument("--allow-unsafe-host-execution", action="store_true")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("check-pools", help="prove the pools do not overlap")
    p.add_argument("--dataset-dir", default=str(root / "datasets"))
    p.set_defaults(func=cmd_check_pools)

    p = sub.add_parser("discover-models", help="find students and GGUF teachers")
    p.add_argument("directory")
    p.set_defaults(func=cmd_discover_models)

    p = sub.add_parser("doctor", help="check the whole setup")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("simulate", help="full offline run with mock teachers")
    p.add_argument("--arms", default="A,B,C")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="use only the first N tasks of each pool (fast smoke run)")
    p.add_argument("--experiment-id", default="")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("run", help="the real experiment")
    p.add_argument("--arms", default="")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--experiment-id", default="")
    p.add_argument("--approve", action="store_true",
                   help="grant the human approval gate for every round in advance")
    p.add_argument("--ignore-preflight", action="store_true")
    p.add_argument("--allow-unsafe-host-execution", action="store_true",
                   help="run model-generated code directly on this host without "
                        "container isolation (required on Windows until an isolated "
                        "execution backend is configured)")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sandbox-runtime",
                       help="register the embedded CPython for windows_sandbox")
    p.add_argument("runtime_dir")
    p.add_argument("--interpreter", default="python.exe")
    p.set_defaults(func=cmd_sandbox_runtime)

    p = sub.add_parser("wsb-smoke",
                       help="Windows-Sandbox smoke run: valid / wrong / timeout")
    p.add_argument("--runtime-dir", default="")
    p.add_argument("--runtime-digest", default="")
    p.set_defaults(func=cmd_wsb_smoke)

    p = sub.add_parser("train-smoke",
                       help="one tiny real LoRA run: is the training path sound?")
    p.add_argument("--model", default="", help="override student.model_path")
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--learning-rate", default="0.0002")
    p.add_argument("--cpu", action="store_true", help="force CPU (slow but safe)")
    p.add_argument("--dtype", default="",
                   help="override the dtype; defaults to float32 under --cpu")
    p.add_argument("--adapter-id", default="",
                   help="name of the adapter directory; defaults to a unique "
                        "smoke-<timestamp> so a previous run cannot be mistaken "
                        "for this one's output")
    p.add_argument("--load-in-4bit", action="store_true")
    p.set_defaults(func=cmd_train_smoke)

    p = sub.add_parser("power", help="what effect can these pools detect?")
    p.add_argument("run_directory")
    p.set_defaults(func=cmd_power)

    p = sub.add_parser("report", help="show a run's reports")
    p.add_argument("run_directory")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("verify", help="recompute the artifact hash chain")
    p.add_argument("run_directory")
    p.set_defaults(func=cmd_verify)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config is None:
        root = _root()
        args.config = [str(root / "config" / name) for name in
                       ("experiment.yaml", "teachers.yaml", "student.yaml",
                        "training.yaml")]
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
