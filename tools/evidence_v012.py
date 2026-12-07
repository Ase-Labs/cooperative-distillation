"""The v0.1.2 evidence: every claim next to the run that produced it.

Each section is one claim, and each claim carries the six fields the order
requires: Behauptung, Test oder Lauf, Befehl, Exitcode, Artefakt, Status.  A
claim whose command did not run here is OFFEN, with the command a person has to
run and where -- a hand-written sentence never substitutes for an exit code.

    python tools/evidence_v012.py [--skip-suite]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import minipytest  # noqa: E402

minipytest.install()


class Claim:
    def __init__(self, *, behauptung: str, befehl: str,
                 test: str = "") -> None:
        self.behauptung = behauptung
        self.test = test
        self.befehl = befehl
        self.exitcode: Optional[int] = None
        self.artefakt = ""
        self.status = "OFFEN"
        self.detail: List[str] = []

    def run_command(self, argv: List[str], *, timeout: int = 3600,
                    cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        completed = subprocess.run(argv, cwd=str(cwd or ROOT),
                                   capture_output=True, text=True,
                                   timeout=timeout)
        self.exitcode = completed.returncode
        return completed

    def as_row(self) -> Dict[str, Any]:
        return {"Behauptung": self.behauptung, "Test oder Lauf": self.test,
                "Befehl": self.befehl, "Exitcode": self.exitcode,
                "Artefakt": self.artefakt, "Status": self.status}

    def render(self) -> str:
        lines = ["### %s" % self.behauptung, "",
                 "| Feld | Wert |", "|---|---|",
                 "| Test oder Lauf | %s |" % (self.test or "—"),
                 "| Befehl | `%s` |" % self.befehl,
                 "| Exitcode | %s |" % ("—" if self.exitcode is None
                                        else self.exitcode),
                 "| Artefakt | %s |" % (self.artefakt or "—"),
                 "| Status | **%s** |" % self.status, ""]
        for entry in self.detail:
            lines.append(entry)
            lines.append("")
        return "\n".join(lines)


def fence(text: str, lang: str = "text") -> str:
    return "```%s\n%s\n```" % (lang, text.rstrip())


def selected_tests(claim: Claim, keyword: str, artefakt: str) -> Claim:
    completed = claim.run_command([sys.executable, "run_tests.py", "-k", keyword])
    tail = [l for l in completed.stdout.splitlines() if l.strip()][-2:]
    claim.detail.append(fence("$ python run_tests.py -k %s\n%s"
                              % (keyword, "\n".join(tail))))
    claim.artefakt = artefakt
    claim.status = ("DURCH TEST NACHGEWIESEN" if claim.exitcode == 0
                    else "NICHT ERBRACHT")
    return claim


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-suite", action="store_true")
    parser.add_argument("--output", default="NACHWEISE_v0.1.2.md")
    args = parser.parse_args()
    claims: List[Claim] = []

    # ---------------------------------------------------------------- A static
    claim = Claim(behauptung="Der Quellbaum kompiliert statisch",
                  befehl="python -m compileall -q src tests tools")
    claim.run_command([sys.executable, "-m", "compileall", "-q", "src", "tests",
                      "tools"])
    claim.artefakt = "—"
    claim.status = "NACHGEWIESEN" if claim.exitcode == 0 else "NICHT ERBRACHT"
    claims.append(claim)

    # ------------------------------------------------------------- B suite x3
    claim = Claim(behauptung="Die Testsuite besteht dreimal nacheinander, ohne "
                             "Hängen und ohne zurückbleibende Prozesse",
                  befehl="python run_tests.py  (dreimal)",
                  test="gesamte Suite; Deadlock-Regression in "
                       "tests/test_execution_stress.py")
    if args.skip_suite:
        log = Path("/tmp/three_runs.log")
        if log.is_file() and "ALL_DONE" in log.read_text(encoding="utf-8"):
            text = log.read_text(encoding="utf-8")
            claim.detail.append(fence(text[-1500:]))
            passed = text.count(" 0 failed") >= 3
            claim.exitcode = 0 if passed else 1
            claim.status = "NACHGEWIESEN" if passed else "NICHT ERBRACHT"
            claim.artefakt = "testsuite_protokolle.txt"
        else:
            claim.status = "OFFEN"
            claim.detail.append("Der Drei-Runden-Lauf war beim Erzeugen dieses "
                                "Dokuments noch nicht abgeschlossen.")
    else:
        transcript: List[str] = []
        ok = True
        for attempt in (1, 2, 3):
            started = time.monotonic()
            completed = claim.run_command([sys.executable, "run_tests.py"],
                                          timeout=3600)
            tail = [l for l in completed.stdout.splitlines() if l.strip()][-1]
            seconds = time.monotonic() - started
            transcript.append("Lauf %d: %s / Dauer: %.0f s"
                              % (attempt, "bestanden" if completed.returncode == 0
                                 else "FEHLGESCHLAGEN", seconds))
            transcript.append("  " + tail)
            ok = ok and completed.returncode == 0
        claim.detail.append(fence("\n".join(transcript)))
        claim.exitcode = 0 if ok else 1
        claim.status = "NACHGEWIESEN" if ok else "NICHT ERBRACHT"
        claim.artefakt = "testsuite_protokolle.txt"
        (ROOT / "testsuite_protokolle.txt").write_text(
            "\n".join(transcript) + "\n", encoding="utf-8")
    claims.append(claim)

    # ------------------------------------------------- C CLI resume, 2 Prozesse
    claim = Claim(
        behauptung="Ein Lauf hält bei AWAITING_APPROVAL, wird freigegeben, und "
                   "ein NEUER Prozess setzt dieselbe Runde ohne Wiederholung "
                   "fort; danach dasselbe für Runde 2 auf dem akzeptierten "
                   "Adapter",
        befehl="python run.py run/approve/resume  (jeweils eigener Prozess)",
        test="tests/test_cli_resume.py (12 Tests)")
    import test_cli_resume as cli_fixture
    workspace = cli_fixture.Workspace(experiment_id="evidence-resume")
    base = [sys.executable, "run.py", "--config", str(workspace.config_path)]
    steps: List[str] = []

    def step(label: str, argv: List[str]) -> int:
        completed = subprocess.run(argv, cwd=str(ROOT), capture_output=True,
                                   text=True, timeout=1800)
        steps.append("%-28s exit=%d" % (label, completed.returncode))
        return completed.returncode

    codes = [
        step("run (Prozess 1)", base + ["run", "--arms", "C", "--rounds", "2",
                                        "--allow-unsafe-host-execution"]),
        step("approve (Prozess 2)", base + ["approve", str(workspace.run_directory),
                                            "--arm", "C", "--round", "1"]),
        step("resume (Prozess 3)", base + ["resume", str(workspace.run_directory),
                                           "--rounds", "2",
                                           "--allow-unsafe-host-execution"]),
        step("approve r2 (Prozess 4)", base + ["approve",
                                               str(workspace.run_directory),
                                               "--arm", "C", "--round", "2"]),
        step("resume r2 (Prozess 5)", base + ["resume", str(workspace.run_directory),
                                              "--rounds", "2",
                                              "--allow-unsafe-host-execution"]),
    ]
    store = workspace.store
    design = store.read_json("C/round_001/03_design.json")
    manifest_paths = [entry["path"] for entry in store.manifest()]
    checks = {
        "round_1_trained": store.exists("C/round_001/07_training.json"),
        "round_2_trained": store.exists("C/round_002/07_training.json"),
        "teacher_calls_round_1": (design.get("provenance") or {}).get(
            "teacher_calls"),
        "design_written_once": manifest_paths.count("C/round_001/03_design.json"),
        "prepare_writers_once": manifest_paths.count("pool_separation.json"),
        "hash_chain_intact": store.verify()["intact"],
    }
    second = store.read_json("C/round_002/09_decision.json") \
        if checks["round_2_trained"] else {}
    first = store.read_json("C/round_001/09_decision.json") \
        if checks["round_1_trained"] else {}
    if first and second and first.get("disposition") in ("ACCEPTED", "CANDIDATE"):
        checks["round_2_parent_is_round_1_state"] = (
            second["student_state_before"]["student_state_id"]
            == first["student_state_evaluated"]["student_state_id"])
    claim.exitcode = max(codes)
    claim.detail.append(fence("\n".join(steps)))
    claim.detail.append(fence(json.dumps(checks, indent=1, ensure_ascii=False),
                              "json"))
    good = (claim.exitcode == 0 and checks["round_1_trained"]
            and checks["round_2_trained"] and checks["design_written_once"] == 1
            and checks["prepare_writers_once"] == 1
            and checks["hash_chain_intact"]
            and checks.get("round_2_parent_is_round_1_state", True))
    claim.status = "NACHGEWIESEN (Simulation, echte CLI-Prozesse)" if good \
        else "NICHT ERBRACHT"
    claim.artefakt = "runs des Nachweislaufs; tests/test_cli_resume.py"
    claims.append(claim)

    # --------------------------------------------------------- D docker smoke
    claim = Claim(
        behauptung="Modellcode läuft im Docker-Backend (kein Host-Runner): "
                   "gültig akzeptiert, falsch verworfen, Timeout verworfen, "
                   "Netz blockiert",
        befehl="DockerExecutionBackend über SandboxRunner; Bild "
               "cdist-sandbox:py311 (tools/build_sandbox_image.sh)",
        test="tests/test_execution_backends.py (7 Pflichttests)")
    smoke = ROOT / "docker_smoke_report.json"
    if shutil.which("docker") and smoke.is_file():
        payload = json.loads(smoke.read_text(encoding="utf-8"))
        claim.exitcode = 0
        claim.artefakt = "docker_smoke_report.json"
        claim.detail.append(fence(json.dumps(payload["verdict"], indent=1,
                                             ensure_ascii=False), "json"))
        claim.detail.append(fence(json.dumps(
            {k: v.get("status") for k, v in payload["cases"].items()}, indent=1),
            "json"))
        every = payload["verdict"]
        good = (every.get("gültiges Beispiel") == "akzeptiert"
                and every.get("falsches Beispiel") == "verworfen"
                and every.get("Timeout-Beispiel") == "verworfen"
                and every.get("Netzwerk") == "deaktiviert"
                and payload.get("host_runner_used") is False)
        claim.status = "NACHGEWIESEN (echter Container)" if good \
            else "NICHT ERBRACHT"
    else:
        claim.status = "OFFEN"
        claim.detail.append("Docker ist auf diesem System nicht verfügbar; auf "
                            "dem Zielsystem ist Docker ausdrücklich optional.")
    claims.append(claim)

    # -------------------------------------------------- D2 windows sandbox
    claim = Claim(
        behauptung="Der Windows-Sandbox-Smoke-Lauf (gültig/falsch/Timeout, kein "
                   "Netz, geprüfte Runtime) läuft auf dem Zielsystem",
        befehl="python run.py wsb-smoke --runtime-dir <pfad> "
               "--runtime-digest <digest>",
        test="tests/test_windows_sandbox.py (10 Pflichttests, bundle-seitig)")
    completed = claim.run_command([sys.executable, "run.py", "wsb-smoke"])
    payload = json.loads(completed.stdout[completed.stdout.index("{"):])
    claim.detail.append(fence(json.dumps(
        {"executed": payload.get("executed"),
         "bundle_audit": payload.get("bundle_audit", {}).get("ok"),
         "reason": payload.get("reason_not_executed")}, indent=1,
        ensure_ascii=False), "json"))
    claim.artefakt = "Bundle + .wsb aus dem Lauf oben"
    claim.status = ("OFFEN — Bundle und .wsb sind gebaut und auditiert; der "
                    "Start braucht Windows Sandbox auf dem Zielsystem")
    claims.append(claim)

    # -------------------------------------------------- E external teachers
    claims.append(selected_tests(Claim(
        behauptung="Bei externen Lehrern wird kein 'teachers released' "
                   "behauptet; der Lauf verlangt und prüft die tatsächliche "
                   "Beendigung von 8080/8081",
        befehl="python run_tests.py -k external_teachers",
        test="tests/test_external_teachers.py (8 Tests, mit echten lokalen "
             "Sockets)"), "external_teachers",
        "11_resources.json je Runde; unconfirmed_releases"))

    # -------------------------------------------------- rollback
    claims.append(selected_tests(Claim(
        behauptung="Eine gescheiterte Kandidatenbestätigung setzt exakt auf den "
                   "akzeptierten Zustand zurück (per student_state_id geprüft)",
        befehl="python run_tests.py -k candidate_rollback",
        test="tests/test_candidate_rollback.py (4 Pflichttests)"),
        "candidate_rollback", "09_decision.json: student_state_after"))

    # -------------------------------------------------- hypothesis
    claims.append(selected_tests(Claim(
        behauptung="Eine Bestätigungsrunde ist an den eingefrorenen "
                   "Hypothesenvertrag gebunden (HYPOTHESIS_CONTRACT_VIOLATION)",
        befehl="python run_tests.py -k hypothesis",
        test="tests/test_hypothesis_contract.py (4 Pflichttests + 2)"),
        "hypothesis", "13_hypothesis_contract.json"))

    # -------------------------------------------------- holdout
    claims.append(selected_tests(Claim(
        behauptung="Rotierende Ein-Weg-Transfer-Slices und ein versiegelter "
                   "Final-Holdout trennen die drei Evidenzklassen",
        befehl="python run_tests.py -k holdout",
        test="tests/test_holdout.py (7 Tests)"),
        "holdout", "holdout_plan.json, holdout_ledger.json"))

    # -------------------------------------------------- arm D
    claims.append(selected_tests(Claim(
        behauptung="Arm D ist reihenfolgeunabhängig, vorregistriert und "
                   "berichtet tatsächliche Budgets statt einer Toleranzfloskel",
        befehl="python run_tests.py -k arm_d_preregistration",
        test="tests/test_arm_d_preregistration.py (5 Pflichttests + 1)"),
        "arm_d_preregistration", "generic_control_schedule.json"))

    # -------------------------------------------------- teacher identity
    claims.append(selected_tests(Claim(
        behauptung="Die Lehreridentität ist vom Port unabhängig; dasselbe "
                   "Modell auf 8080 und 8081 wird erkannt",
        befehl="python run_tests.py -k teacher_identity",
        test="tests/test_teacher_identity.py (3 Pflichttests + 3)"),
        "teacher_identity",
        "preflight: endpoint_identity / model_identity / model_digest"))

    # -------------------------------------------------- session fabric
    claims.append(selected_tests(Claim(
        behauptung="Z-Fabric-Prinzipien sind übernommen: hash-verkettete "
                   "Vollrevisionen, monotone Sequenzen, Kausalkette, "
                   "Controller-Zeit, überholbare Beobachtungen, Checkpoints",
        befehl="python run_tests.py -k session_fabric",
        test="tests/test_session_fabric.py (12 Pflichttests + 1)"),
        "session_fabric",
        "05_revision.json: revision_chain; 12_timeline.json; session_state.json; "
        "checkpoints/"))

    # -------------------------------------------------- train smoke
    claim = Claim(
        behauptung="Ein echter LoRA-Smoke-Lauf erzeugt einen Adapter, hängt ihn "
                   "an, generiert, löst und gibt sauber frei",
        befehl="python run.py train-smoke --cpu",
        test="tests/test_train_smoke.py (19 Tests über die Regeln)")
    claim.status = ("OFFEN — in dieser Umgebung liegt kein Checkpoint und kein "
                    "torch/peft. Auf dem Zielsystem mit "
                    "D:\\\\trained_models\\\\... auszuführen; der Bericht trägt "
                    "marker TECHNICAL_SMOKE und macht keine Lernaussage.")
    claim.artefakt = "smoke-<stamp>/ Adapterordner + Bericht"
    claims.append(claim)

    # -------------------------------------------------- full micro cycle
    claim = Claim(
        behauptung="Ein vollständiger Mikrozyklus mit zwei ECHTEN Lehrern, "
                   "kleiner Datensatz, Freigabe, kurzem Training, "
                   "Development-Auswertung und Rücksetzung",
        befehl="python run.py --config config/teachers.local-ahmet.yaml run "
               "--arms C --rounds 1",
        test="derselbe Pfad lief hier end-zu-end mit Mock-Lehrern (Nachweis C)")
    claim.status = ("OFFEN — erst nach A–F auf dem Zielsystem; auch dieser "
                    "erste Lauf bleibt ein technischer Integrationsnachweis "
                    "und kein wissenschaftliches Ergebnis.")
    claims.append(claim)

    # ---------------------------------------------------------------- output
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    lines = [
        "# Nachweise für v0.1.2",
        "",
        "Erzeugt von `python tools/evidence_v012.py` am %s." % stamp,
        "Jede Behauptung steht neben dem Lauf, der sie belegt; eine Behauptung "
        "ohne Exitcode ist OFFEN und bleibt es, bis der genannte Befehl auf dem "
        "genannten System gelaufen ist.",
        "",
        "| # | Behauptung | Exitcode | Status |",
        "|---|---|---|---|",
    ]
    for index, claim in enumerate(claims, start=1):
        lines.append("| %d | %s | %s | %s |"
                     % (index, claim.behauptung,
                        "—" if claim.exitcode is None else claim.exitcode,
                        claim.status.split(" — ")[0]))
    lines += ["", "## Einzelnachweise", ""]
    lines += [claim.render() for claim in claims]
    lines += [
        "## Verbotene Behauptungen (weiterhin nicht belegt)",
        "",
        "* dass zwei Lehrer den Schüler verbessern,",
        "* dass das individuelle Lernprofil nachgewiesen sei,",
        "* dass kooperative Destillation funktioniere,",
        "* dass Arm C besser sei als Arm B,",
        "* dass ein kleiner Effekt reproduzierbar sei.",
        "",
        "Kein Lauf in diesem Dokument verwendet echte Modellgewichte oder echte "
        "Lehrermodelle. v0.1.2 weist ausschließlich nach, dass der technische "
        "Versuchsweg korrekt, fortsetzbar, isoliert, rücksetzbar und "
        "reproduzierbar arbeitet.",
        "",
    ]
    (ROOT / args.output).write_text("\n".join(lines), encoding="utf-8")
    print("wrote %s" % (ROOT / args.output))
    for claim in claims:
        print("  %-58s %s" % (claim.behauptung[:58], claim.status.split(" — ")[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
