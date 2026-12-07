"""Produce the v0.1.1 acceptance evidence by executing it, not by asserting it.

Every section of ``NACHWEISE_v0.1.1.md`` is written from a command that ran
while this script ran.  Nothing is copied in from an earlier session, and a
section that fails says so instead of being omitted -- an evidence document that
silently drops what did not work is worse than none.

    python tools/evidence.py [--run-directory runs/v011-arm-test]

The A/B/C/D simulation is expected to exist already (it takes minutes); pass
``--simulate`` to produce it here.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import minipytest  # noqa: E402

minipytest.install()


def fence(text: str, language: str = "text") -> str:
    return "```%s\n%s\n```" % (language, text.rstrip())


def run_command(argv: List[str], *, timeout: int = 3600) -> Dict[str, Any]:
    started = time.monotonic()
    try:
        completed = subprocess.run(argv, cwd=str(ROOT), capture_output=True,
                                   text=True, timeout=timeout)
        return {"argv": argv, "returncode": completed.returncode,
                "stdout": completed.stdout, "stderr": completed.stderr,
                "seconds": round(time.monotonic() - started, 1)}
    except subprocess.TimeoutExpired:
        return {"argv": argv, "returncode": -1, "stdout": "",
                "stderr": "timed out after %ds" % timeout,
                "seconds": round(time.monotonic() - started, 1)}


class Section:
    def __init__(self, title: str, question: str) -> None:
        self.title = title
        self.question = question
        self.body: List[str] = []
        self.ok = False

    def add(self, text: str) -> None:
        self.body.append(text)

    def render(self) -> str:
        mark = "erbracht" if self.ok else "NICHT ERBRACHT"
        return "\n".join(["## %s" % self.title, "", "**Frage:** %s" % self.question,
                          "", "**Ergebnis:** %s" % mark, ""] + self.body)


def guarded(section: Section, work) -> Section:
    try:
        work(section)
    except Exception:  # noqa: BLE001 - a failed proof is part of the evidence
        section.ok = False
        section.add("Der Nachweis ist beim Ausführen fehlgeschlagen:")
        section.add(fence(traceback.format_exc()))
    return section


# --------------------------------------------------------------------------
# 1 test suite
# --------------------------------------------------------------------------

def evidence_tests(section: Section) -> None:
    result = run_command([sys.executable, "run_tests.py"])
    tail = [line for line in result["stdout"].splitlines() if line.strip()][-3:]
    section.add(fence("$ python run_tests.py\n" + "\n".join(tail)))
    section.ok = result["returncode"] == 0
    if not section.ok:
        section.add(fence(result["stdout"][-4000:] + result["stderr"][-2000:]))
    section.add("Die Zahl der Tests steht bewusst nur hier und nicht im Fließtext "
                "der Dokumentation: sie ändert sich mit jedem Zusatz.")


# --------------------------------------------------------------------------
# 2 arm D
# --------------------------------------------------------------------------

def evidence_arm_d(section: Section, run_directory: Path) -> None:
    from cooperative_distillation.artifacts import RunStore

    store = RunStore(run_directory)
    budgets = json.loads((run_directory / "budget_comparison.json")
                         .read_text(encoding="utf-8"))
    decision = store.read_json("D/round_001/09_decision.json")
    diagnosis = store.read_json("D/round_001/01_diagnosis.json")
    design = store.read_json("D/round_001/03_design.json")

    rows_of = {arm: [json.dumps({k: r.get(k) for k in ("instruction", "output")},
                                sort_keys=True)
                     for r in store.read_jsonl("%s/round_001/dataset.jsonl" % arm)]
               for arm in ("B", "C", "D")}
    overlap_b = len(set(rows_of["D"]) & set(rows_of["B"]))
    overlap_c = len(set(rows_of["D"]) & set(rows_of["C"]))

    section.add("**Provenienz von Arm D**")
    section.add(fence(json.dumps({
        "dataset_source": decision.get("dataset_source"),
        "provenance": decision.get("provenance"),
    }, indent=2, ensure_ascii=False), "json"))

    section.add("**Keine studentenspezifische Diagnose**")
    section.add(fence(json.dumps({
        "01_diagnosis.json.skipped": diagnosis.get("skipped"),
        "03_design.json.skipped": design.get("skipped"),
        "teacher_calls": decision.get("provenance", {}).get("teacher_calls"),
        "diagnosis_inputs_used": decision.get("provenance", {})
        .get("diagnosis_inputs_used"),
    }, indent=2, ensure_ascii=False), "json"))

    section.add("**D ist nicht B und nicht C** (gemeinsame Trainingsbeispiele)")
    section.add(fence(json.dumps({"D∩B": overlap_b, "D∩C": overlap_c,
                                  "|D|": len(rows_of["D"])}, indent=2), "json"))

    section.add("**Tatsächliche Trainingsbudgets**")
    section.add(fence(json.dumps(budgets, indent=2, sort_keys=True), "json"))

    section.ok = (decision.get("dataset_source") == "generic_control"
                  and decision.get("provenance", {}).get("teacher_calls") == 0
                  and decision.get("provenance", {}).get("student_diagnosis_used")
                  is False
                  and overlap_b == 0 and overlap_c == 0
                  and bool(budgets.get("comparable")))


# --------------------------------------------------------------------------
# 3 training configuration
# --------------------------------------------------------------------------

def evidence_config(section: Section) -> None:
    import test_training_config_passthrough as passthrough
    from cooperative_distillation.algorithms.proposal import RoundConfig
    from cooperative_distillation.artifacts import RunStore
    from cooperative_distillation.training.base import TrainingConfig

    root = Path(tempfile.mkdtemp())
    base = replace(TrainingConfig(), **passthrough.ODD)
    outcome, trainer, _ = passthrough.one_round(
        root, base, RoundConfig(dataset_size=16, epochs=5, lora_rank=8,
                                lora_alpha=64, learning_rate=3.7e-5))
    arrived = trainer.seen[0]
    stored = RunStore(root).read_json("B/round_001/07_training.json")

    section.add("Gesetzt wurden ungewöhnliche Werte, die nirgends Standard sind:")
    section.add(fence(json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                                  for k, v in passthrough.ODD.items()},
                                 indent=2), "json"))
    section.add("Beim Trainingsbackend angekommen:")
    section.add(fence(json.dumps(arrived.as_dict(), indent=2, sort_keys=True),
                      "json"))
    section.add("In `07_training.json` gespeichert, mit den fünf adaptiven "
                "Überschreibungen ausgewiesen:")
    section.add(fence(json.dumps({"config": stored["config"],
                                  "adaptive_overrides": stored["adaptive_overrides"]},
                                 indent=2, sort_keys=True), "json"))

    section.ok = (arrived.batch_size == 7 and arrived.gradient_accumulation == 3
                  and arrived.max_sequence_length == 333
                  and abs(arrived.lora_dropout - 0.17) < 1e-9
                  and abs(arrived.validation_split - 0.21) < 1e-9
                  and abs(arrived.max_grad_norm - 0.73) < 1e-9
                  and stored["config"] == arrived.as_dict()
                  and set(stored["adaptive_overrides"]) ==
                  {"learning_rate", "epochs", "lora_rank", "lora_alpha", "seed"})


# --------------------------------------------------------------------------
# 4 approval and resume
# --------------------------------------------------------------------------

def evidence_approval(section: Section) -> None:
    import test_approval_resume as approval_tests
    from cooperative_distillation.artifacts import RunStore
    from cooperative_distillation.controller.approval import (grant_approval,
                                                              resume_plan, round_phase)

    root = Path(tempfile.mkdtemp())
    gate = approval_tests.stop_at_the_gate(root)
    store = RunStore(root)
    steps: List[Dict[str, Any]] = [
        {"schritt": "Runde starten", "status": gate["outcome"].status,
         "phase": round_phase(store, "C", 1).phase,
         "lehreraufrufe": gate["calls"]},
    ]
    approval = grant_approval(store, "C", 1, approved_by="evidence-script",
                              note="Datensatz gesichtet")
    steps.append({"schritt": "Datensatz freigeben", "status": approval["status"],
                  "phase": round_phase(store, "C", 1).phase,
                  "dataset_digest": approval["dataset_digest"][:16] + "…",
                  "parent_state_id": approval["parent_state_id"][:24] + "…"})
    plan = resume_plan(store, "C", 1)
    resumed = approval_tests.resume_after_approval(root, gate)
    steps.append({"schritt": "Lauf fortsetzen", "status": resumed["outcome"].status,
                  "phase": round_phase(store, "C", 1).phase,
                  "lehreraufrufe": resumed["calls"],
                  "training_gestartet": resumed["outcome"].training is not None})

    section.add(fence(json.dumps(steps, indent=2, ensure_ascii=False), "json"))
    section.add("Was beim Fortsetzen von der Platte gelesen und was ausgeführt "
                "wird:")
    section.add(fence(json.dumps({"replay_from_disk": plan["replay_from_disk"],
                                  "execute": plan["execute"]}, indent=2), "json"))
    section.add("Die Freigabe ist an vier Größen gebunden. Bewegt sich eine, wird "
                "sie verweigert:")
    from cooperative_distillation.controller.approval import verify_approval
    checks = {
        "unverändert": verify_approval(store, "C", 1)["ok"],
        "anderer Elternzustand": verify_approval(
            store, "C", 1, parent_state_id="sha256:etwas-anderes")["ok"],
        "andere Vorregistrierung": verify_approval(
            store, "C", 1, preregistration_digest="anderer-plan")["ok"],
    }
    section.add(fence(json.dumps(checks, indent=2, ensure_ascii=False), "json"))

    section.ok = (gate["calls"] > 0 and resumed["calls"] == 0
                  and resumed["outcome"].training is not None
                  and checks["unverändert"] is True
                  and checks["anderer Elternzustand"] is False
                  and checks["andere Vorregistrierung"] is False)


# --------------------------------------------------------------------------
# 5 resource phases
# --------------------------------------------------------------------------

def evidence_resources(section: Section, run_directory: Path) -> None:
    import test_resource_arbiter_order as arbiter_tests
    from cooperative_distillation.artifacts import RunStore

    wired = arbiter_tests.wired_round()
    calls = wired["log"].calls
    window = arbiter_tests.handover_window(calls)
    required = list(arbiter_tests.REQUIRED)

    section.add("Beobachtete Aufrufreihenfolge um die Trainingsphase, mit "
                "Spy-Objekten aufgezeichnet:")
    section.add(fence("\n".join("%2d  %s" % (i, c) for i, c in enumerate(window))))
    section.add("Geforderte Reihenfolge: `%s`" % " → ".join(required))

    events = ["%s:%s" % (e.get("event"), e.get("resource") or e.get("phase") or "")
              for e in wired["events"]]
    section.add("Ereignisstrom des Arbiters:")
    section.add(fence("\n".join(events)))

    report = RunStore(wired["root"]).read_json("C/round_001/11_resources.json")
    section.add("Ressourcenbericht der Runde:")
    section.add(fence(json.dumps({"totals": report["totals"],
                                  "releases": report["releases"]},
                                 indent=2, sort_keys=True), "json"))

    if (run_directory / "C" / "round_001" / "11_resources.json").is_file():
        simulated = RunStore(run_directory).read_json("C/round_001/11_resources.json")
        section.add("Dasselbe im A/B/C/D-Simulationslauf:")
        section.add(fence(json.dumps(simulated.get("totals", {}), indent=2,
                                     sort_keys=True), "json"))

    position, ordered = 0, True
    for name in required:
        if name not in window[position:]:
            ordered = False
            break
        position = window.index(name, position) + 1
    section.ok = ordered


# --------------------------------------------------------------------------
# 6 adapter chain
# --------------------------------------------------------------------------

def evidence_adapter_chain(section: Section) -> None:
    import test_adapter_chain as chain_tests
    from cooperative_distillation.training.base import TrainingConfig
    from cooperative_distillation.training.lora_peft import (StructuralAdapterMismatch,
                                                             check_parent_structure)

    parent = chain_tests.parent_adapter()
    section.add("Elternadapter auf der Platte:")
    section.add(fence((parent / "adapter_config.json").read_text(encoding="utf-8"),
                      "json"))

    refusals: Dict[str, str] = {}
    for label, config in (
            ("Rang 16 → 32", TrainingConfig(lora_rank=32)),
            ("Alpha 32 → 64", TrainingConfig(lora_alpha=64)),
            ("Dropout 0.05 → 0.17", TrainingConfig(lora_dropout=0.17)),
            ("Zielmodule verkleinert",
             TrainingConfig(target_modules=("q_proj", "v_proj")))):
        try:
            check_parent_structure(parent, config)
            refusals[label] = "NICHT VERWEIGERT"
        except StructuralAdapterMismatch as exc:
            refusals[label] = str(exc)
    section.add("Versuchte strukturelle Änderungen innerhalb der Kette:")
    for label, message in refusals.items():
        section.add("**%s**" % label)
        section.add(fence(message))

    unchanged = check_parent_structure(
        parent, TrainingConfig(learning_rate=5e-5, epochs=4))
    section.add("Nicht-strukturelle Änderungen bleiben erlaubt "
                "(Lernrate, Epochen, Datensatz):")
    section.add(fence(json.dumps(unchanged["differences"], indent=2), "json"))

    section.ok = (all("STRUCTURAL_ADAPTER_CONFIG_MISMATCH" in m
                      for m in refusals.values())
                  and unchanged["differences"] == [])


# --------------------------------------------------------------------------
# 7 student states
# --------------------------------------------------------------------------

def evidence_states(section: Section, run_directory: Path) -> None:
    from cooperative_distillation.artifacts import RunStore
    from cooperative_distillation.student.runner import (SimulatedAbility,
                                                         SimulatedStudent)
    from cooperative_distillation.training.base import TrainingConfig
    from cooperative_distillation.training.simulated import SimulatedTrainer

    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    trainer = SimulatedTrainer()
    rows = [{"instruction": "i", "input": "", "output": "o",
             "bucket": "direct_solution", "difficulty": 2}]
    trace = [{"zustand": "Basismodell",
              "student_state_id": student.state().student_state_id,
              "tiefe": len(student.state().adapter_chain)}]
    parent = None
    for index in (1, 2):
        result = trainer.train(rows, TrainingConfig(seed=index),
                               adapter_id="r%03d" % index, base_adapter=parent)
        student.attach_adapter(result.adapter)
        trace.append({"zustand": "Basis + Adapter Runde %d" % index,
                      "student_state_id": student.state().student_state_id,
                      "tiefe": len(student.state().adapter_chain)})
        parent = result.adapter
    student.detach_adapter()
    trace.append({"zustand": "nach detach_adapter()",
                  "student_state_id": student.state().student_state_id,
                  "tiefe": len(student.state().adapter_chain)})

    section.add(fence(json.dumps(trace, indent=2, ensure_ascii=False), "json"))
    distinct = len({row["student_state_id"] for row in trace})
    section.add("Verschiedene Identitäten: %d von %d Zuständen; der letzte ist "
                "wieder der erste." % (distinct, len(trace)))

    store = RunStore(run_directory)
    if store.exists("B/round_001/08_evaluation.json"):
        evaluation = store.read_json("B/round_001/08_evaluation.json")
        decision = store.read_json("B/round_001/09_decision.json")
        pools = {name: pool.get("student_state_id")
                 for name, pool in (evaluation.get("after") or {}).items()}
        section.add("Im Simulationslauf: jede Messung nennt den Zustand, auf dem "
                    "sie entstanden ist.")
        section.add(fence(json.dumps({
            "student_state_before":
                decision["student_state_before"]["student_state_id"],
            "student_state_evaluated":
                decision["student_state_evaluated"]["student_state_id"],
            "after-Messungen": pools}, indent=2, ensure_ascii=False), "json"))

    section.ok = (distinct == len(trace) - 1
                  and trace[0]["student_state_id"] == trace[-1]["student_state_id"])


# --------------------------------------------------------------------------
# 8 what is not proven
# --------------------------------------------------------------------------

NOT_PROVEN = """\
Diese Punkte sind **nicht** nachgewiesen. Sie stehen hier, damit die Liste
vollständig ist, und nicht, weil sie später verschwinden sollen.

| Punkt | Zustand | Was fehlt |
|---|---|---|
| echtes LoRA-Training | `OFFEN` | `train-smoke` ist gehärtet und seine Regeln sind getestet, aber nie gegen echte Gewichte gelaufen — in dieser Umgebung liegt kein Checkpoint und kein torch/peft. |
| echter Rundenlauf mit echtem Modell | `OFFEN` | Muss als `TECHNICAL_SMOKE` markiert werden und darf nicht in die Behauptungsmatrix. |
| zwei echte Lehrermodelle | `OFFEN` | Alle Lehrerantworten stammen bisher von `MockTeacherProvider`. `config/teachers.local-ahmet.yaml` ist vorbereitet, aber ungetestet gegen laufende Server. |
| Live-Preflight (zwei verschiedene Modellidentitäten) | `OFFEN` | Braucht zwei laufende Server auf 8080 und 8081. |
| Ausführung in Container oder WSL | `OFFEN` | Die Richtlinie ist getestet, der Lauf nicht. |
| A/B/C/D mit echten Modellen | `OFFEN` | Ausdrücklich untersagt, solange die Kernpfade nicht nachgewiesen sind. |
| Aussage „zwei Lehrer verbessern ein Modell" | `OFFEN` | Kein kontrollierter Vergleich mit echten Modellen durchgeführt. Der Simulationslauf kann diese Frage grundsätzlich nicht beantworten: der simulierte Schüler reagiert nicht auf die Herkunft der Daten. |
| statistische Auflösung der Bestandsgrößen | `OFFEN` | `power` zeigt, dass die Plangrößen den 5-Punkte-Zieleffekt nicht auflösen können. |
"""


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", default="runs/v011-arm-test")
    parser.add_argument("--output", default="NACHWEISE_v0.1.1.md")
    parser.add_argument("--simulate", action="store_true",
                        help="run the A/B/C/D simulation first")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    run_directory = (ROOT / args.run_directory).resolve()
    if args.simulate:
        print("running the A/B/C/D simulation ...")
        result = run_command([sys.executable, "run.py", "simulate",
                              "--arms", "A,B,C,D", "--rounds", "1",
                              "--experiment-id", run_directory.name])
        print(result["stdout"][-2000:])

    sections: List[Section] = []
    if not args.skip_tests:
        sections.append(guarded(
            Section("1 Testsuite", "Bestehen alle anwendbaren Tests?"),
            evidence_tests))
    sections.append(guarded(
        Section("2 Arm D", "Ist Arm D ein echter allgemeiner Kontrollarm?"),
        lambda s: evidence_arm_d(s, run_directory)))
    sections.append(guarded(
        Section("3 Trainingskonfiguration",
                "Erreichen ungewöhnliche Konfigurationswerte das Backend?"),
        evidence_config))
    sections.append(guarded(
        Section("4 Freigabe und Fortsetzung",
                "Hält die Runde an, kann ein Mensch freigeben, und setzt der Lauf "
                "ohne erneute Lehreraufrufe fort?"),
        evidence_approval))
    sections.append(guarded(
        Section("5 Ressourcenphasen",
                "Werden Schüler, Lehrer und Trainer in der geforderten Reihenfolge "
                "freigegeben?"),
        lambda s: evidence_resources(s, run_directory)))
    sections.append(guarded(
        Section("6 Adapterkette",
                "Wird eine strukturelle Änderung innerhalb einer Kette verweigert?"),
        evidence_adapter_chain))
    sections.append(guarded(
        Section("7 Zustandsidentität",
                "Besitzt jeder Modellzustand eine eigene `student_state_id`?"),
        lambda s: evidence_states(s, run_directory)))

    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    header = [
        "# Nachweise für v0.1.1",
        "",
        "Erzeugt von `python tools/evidence.py` am %s." % stamp,
        "Jeder Abschnitt stammt aus einem Befehl, der bei der Erzeugung dieses",
        "Dokuments ausgeführt wurde. Ein Nachweis, der scheitert, steht als",
        "gescheitert darin.",
        "",
        "| Nachweis | Ergebnis |",
        "|---|---|",
    ]
    header += ["| %s | %s |" % (s.title, "erbracht" if s.ok else "**NICHT ERBRACHT**")
               for s in sections]
    header += ["", "Alle Läufe in diesem Dokument sind Simulationen oder "
               "Unit-Tests. Es gibt keinen Nachweis mit echten Modellgewichten.",
               ""]

    body = "\n\n".join([s.render() for s in sections])
    tail = "\n\n## 8 Was noch nicht real ausgeführt wurde\n\n" + NOT_PROVEN
    (ROOT / args.output).write_text("\n".join(header) + "\n" + body + tail,
                                    encoding="utf-8")
    print("wrote %s" % (ROOT / args.output))
    for section in sections:
        print("  %-28s %s" % (section.title, "ok" if section.ok else "FAILED"))
    return 0 if all(s.ok for s in sections) else 1


if __name__ == "__main__":
    raise SystemExit(main())
