# Nachweise für v0.1.2

Erzeugt von `python tools/evidence_v012.py` am 2026-08-03 21:43:18 UTC.
Jede Behauptung steht neben dem Lauf, der sie belegt; eine Behauptung ohne Exitcode ist OFFEN und bleibt es, bis der genannte Befehl auf dem genannten System gelaufen ist.

| # | Behauptung | Exitcode | Status |
|---|---|---|---|
| 1 | Der Quellbaum kompiliert statisch | 0 | NACHGEWIESEN |
| 2 | Die Testsuite besteht dreimal nacheinander, ohne Hängen und ohne zurückbleibende Prozesse | 0 | NACHGEWIESEN |
| 3 | Ein Lauf hält bei AWAITING_APPROVAL, wird freigegeben, und ein NEUER Prozess setzt dieselbe Runde ohne Wiederholung fort; danach dasselbe für Runde 2 auf dem akzeptierten Adapter | 0 | NACHGEWIESEN (Simulation, echte CLI-Prozesse) |
| 4 | Modellcode läuft im Docker-Backend (kein Host-Runner): gültig akzeptiert, falsch verworfen, Timeout verworfen, Netz blockiert | 0 | NACHGEWIESEN (echter Container) |
| 5 | Der Windows-Sandbox-Smoke-Lauf (gültig/falsch/Timeout, kein Netz, geprüfte Runtime) läuft auf dem Zielsystem | 0 | OFFEN |
| 6 | Bei externen Lehrern wird kein 'teachers released' behauptet; der Lauf verlangt und prüft die tatsächliche Beendigung von 8080/8081 | 0 | DURCH TEST NACHGEWIESEN |
| 7 | Eine gescheiterte Kandidatenbestätigung setzt exakt auf den akzeptierten Zustand zurück (per student_state_id geprüft) | 0 | DURCH TEST NACHGEWIESEN |
| 8 | Eine Bestätigungsrunde ist an den eingefrorenen Hypothesenvertrag gebunden (HYPOTHESIS_CONTRACT_VIOLATION) | 0 | DURCH TEST NACHGEWIESEN |
| 9 | Rotierende Ein-Weg-Transfer-Slices und ein versiegelter Final-Holdout trennen die drei Evidenzklassen | 0 | DURCH TEST NACHGEWIESEN |
| 10 | Arm D ist reihenfolgeunabhängig, vorregistriert und berichtet tatsächliche Budgets statt einer Toleranzfloskel | 0 | DURCH TEST NACHGEWIESEN |
| 11 | Die Lehreridentität ist vom Port unabhängig; dasselbe Modell auf 8080 und 8081 wird erkannt | 0 | DURCH TEST NACHGEWIESEN |
| 12 | Z-Fabric-Prinzipien sind übernommen: hash-verkettete Vollrevisionen, monotone Sequenzen, Kausalkette, Controller-Zeit, überholbare Beobachtungen, Checkpoints | 0 | DURCH TEST NACHGEWIESEN |
| 13 | Ein echter LoRA-Smoke-Lauf erzeugt einen Adapter, hängt ihn an, generiert, löst und gibt sauber frei | — | OFFEN |
| 14 | Ein vollständiger Mikrozyklus mit zwei ECHTEN Lehrern, kleiner Datensatz, Freigabe, kurzem Training, Development-Auswertung und Rücksetzung | — | OFFEN |

## Einzelnachweise

### Der Quellbaum kompiliert statisch

| Feld | Wert |
|---|---|
| Test oder Lauf | — |
| Befehl | `python -m compileall -q src tests tools` |
| Exitcode | 0 |
| Artefakt | — |
| Status | **NACHGEWIESEN** |

### Die Testsuite besteht dreimal nacheinander, ohne Hängen und ohne zurückbleibende Prozesse

| Feld | Wert |
|---|---|
| Test oder Lauf | gesamte Suite; Deadlock-Regression in tests/test_execution_stress.py |
| Befehl | `python run_tests.py  (dreimal)` |
| Exitcode | 0 |
| Artefakt | testsuite_protokolle.txt |
| Status | **NACHGEWIESEN** |

```text
=== Lauf 1 ===
----------------------------------------------------------------------
364 passed, 0 failed, 0 skipped, 28 file(s)
Exitcode: 0 / Dauer: 187 s
=== Lauf 2 ===
----------------------------------------------------------------------
364 passed, 0 failed, 0 skipped, 28 file(s)
Exitcode: 0 / Dauer: 195 s
=== Lauf 3 ===
----------------------------------------------------------------------
364 passed, 0 failed, 0 skipped, 28 file(s)
Exitcode: 0 / Dauer: 187 s
ALL_DONE
```

### Ein Lauf hält bei AWAITING_APPROVAL, wird freigegeben, und ein NEUER Prozess setzt dieselbe Runde ohne Wiederholung fort; danach dasselbe für Runde 2 auf dem akzeptierten Adapter

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_cli_resume.py (12 Tests) |
| Befehl | `python run.py run/approve/resume  (jeweils eigener Prozess)` |
| Exitcode | 0 |
| Artefakt | runs des Nachweislaufs; tests/test_cli_resume.py |
| Status | **NACHGEWIESEN (Simulation, echte CLI-Prozesse)** |

```text
run (Prozess 1)              exit=0
approve (Prozess 2)          exit=0
resume (Prozess 3)           exit=0
approve r2 (Prozess 4)       exit=0
resume r2 (Prozess 5)        exit=0
```

```json
{
 "round_1_trained": true,
 "round_2_trained": true,
 "teacher_calls_round_1": 3,
 "design_written_once": 1,
 "prepare_writers_once": 1,
 "hash_chain_intact": true,
 "round_2_parent_is_round_1_state": true
}
```

### Modellcode läuft im Docker-Backend (kein Host-Runner): gültig akzeptiert, falsch verworfen, Timeout verworfen, Netz blockiert

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_execution_backends.py (7 Pflichttests) |
| Befehl | `DockerExecutionBackend über SandboxRunner; Bild cdist-sandbox:py311 (tools/build_sandbox_image.sh)` |
| Exitcode | 0 |
| Artefakt | docker_smoke_report.json |
| Status | **NACHGEWIESEN (echter Container)** |

```json
{
 "gültiges Beispiel": "akzeptiert",
 "falsches Beispiel": "verworfen",
 "Timeout-Beispiel": "verworfen",
 "Netzwerk": "deaktiviert"
}
```

```json
{
 "valid_example": "passed",
 "wrong_example": "failed",
 "timeout_example": "timeout",
 "network_probe": "failed"
}
```

### Der Windows-Sandbox-Smoke-Lauf (gültig/falsch/Timeout, kein Netz, geprüfte Runtime) läuft auf dem Zielsystem

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_windows_sandbox.py (10 Pflichttests, bundle-seitig) |
| Befehl | `python run.py wsb-smoke --runtime-dir <pfad> --runtime-digest <digest>` |
| Exitcode | 0 |
| Artefakt | Bundle + .wsb aus dem Lauf oben |
| Status | **OFFEN — Bundle und .wsb sind gebaut und auditiert; der Start braucht Windows Sandbox auf dem Zielsystem** |

```json
{
 "executed": false,
 "bundle_audit": true,
 "reason": "Windows Sandbox runs only on Windows; this is posix. Bundles can still be built and validated here, but not launched."
}
```

### Bei externen Lehrern wird kein 'teachers released' behauptet; der Lauf verlangt und prüft die tatsächliche Beendigung von 8080/8081

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_external_teachers.py (8 Tests, mit echten lokalen Sockets) |
| Befehl | `python run_tests.py -k external_teachers` |
| Exitcode | 0 |
| Artefakt | 11_resources.json je Runde; unconfirmed_releases |
| Status | **DURCH TEST NACHGEWIESEN** |

```text
$ python run_tests.py -k external_teachers
----------------------------------------------------------------------
8 passed, 0 failed, 0 skipped, 28 file(s)
```

### Eine gescheiterte Kandidatenbestätigung setzt exakt auf den akzeptierten Zustand zurück (per student_state_id geprüft)

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_candidate_rollback.py (4 Pflichttests) |
| Befehl | `python run_tests.py -k candidate_rollback` |
| Exitcode | 0 |
| Artefakt | 09_decision.json: student_state_after |
| Status | **DURCH TEST NACHGEWIESEN** |

```text
$ python run_tests.py -k candidate_rollback
----------------------------------------------------------------------
4 passed, 0 failed, 0 skipped, 28 file(s)
```

### Eine Bestätigungsrunde ist an den eingefrorenen Hypothesenvertrag gebunden (HYPOTHESIS_CONTRACT_VIOLATION)

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_hypothesis_contract.py (4 Pflichttests + 2) |
| Befehl | `python run_tests.py -k hypothesis` |
| Exitcode | 0 |
| Artefakt | 13_hypothesis_contract.json |
| Status | **DURCH TEST NACHGEWIESEN** |

```text
$ python run_tests.py -k hypothesis
----------------------------------------------------------------------
6 passed, 0 failed, 0 skipped, 28 file(s)
```

### Rotierende Ein-Weg-Transfer-Slices und ein versiegelter Final-Holdout trennen die drei Evidenzklassen

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_holdout.py (7 Tests) |
| Befehl | `python run_tests.py -k holdout` |
| Exitcode | 0 |
| Artefakt | holdout_plan.json, holdout_ledger.json |
| Status | **DURCH TEST NACHGEWIESEN** |

```text
$ python run_tests.py -k holdout
----------------------------------------------------------------------
7 passed, 0 failed, 0 skipped, 28 file(s)
```

### Arm D ist reihenfolgeunabhängig, vorregistriert und berichtet tatsächliche Budgets statt einer Toleranzfloskel

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_arm_d_preregistration.py (5 Pflichttests + 1) |
| Befehl | `python run_tests.py -k arm_d_preregistration` |
| Exitcode | 0 |
| Artefakt | generic_control_schedule.json |
| Status | **DURCH TEST NACHGEWIESEN** |

```text
$ python run_tests.py -k arm_d_preregistration
----------------------------------------------------------------------
6 passed, 0 failed, 0 skipped, 28 file(s)
```

### Die Lehreridentität ist vom Port unabhängig; dasselbe Modell auf 8080 und 8081 wird erkannt

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_teacher_identity.py (3 Pflichttests + 3) |
| Befehl | `python run_tests.py -k teacher_identity` |
| Exitcode | 0 |
| Artefakt | preflight: endpoint_identity / model_identity / model_digest |
| Status | **DURCH TEST NACHGEWIESEN** |

```text
$ python run_tests.py -k teacher_identity
----------------------------------------------------------------------
6 passed, 0 failed, 0 skipped, 28 file(s)
```

### Z-Fabric-Prinzipien sind übernommen: hash-verkettete Vollrevisionen, monotone Sequenzen, Kausalkette, Controller-Zeit, überholbare Beobachtungen, Checkpoints

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_session_fabric.py (12 Pflichttests + 1) |
| Befehl | `python run_tests.py -k session_fabric` |
| Exitcode | 0 |
| Artefakt | 05_revision.json: revision_chain; 12_timeline.json; session_state.json; checkpoints/ |
| Status | **DURCH TEST NACHGEWIESEN** |

```text
$ python run_tests.py -k session_fabric
----------------------------------------------------------------------
13 passed, 0 failed, 0 skipped, 28 file(s)
```

### Ein echter LoRA-Smoke-Lauf erzeugt einen Adapter, hängt ihn an, generiert, löst und gibt sauber frei

| Feld | Wert |
|---|---|
| Test oder Lauf | tests/test_train_smoke.py (19 Tests über die Regeln) |
| Befehl | `python run.py train-smoke --cpu` |
| Exitcode | — |
| Artefakt | smoke-<stamp>/ Adapterordner + Bericht |
| Status | **OFFEN — in dieser Umgebung liegt kein Checkpoint und kein torch/peft. Auf dem Zielsystem mit D:\\trained_models\\... auszuführen; der Bericht trägt marker TECHNICAL_SMOKE und macht keine Lernaussage.** |

### Ein vollständiger Mikrozyklus mit zwei ECHTEN Lehrern, kleiner Datensatz, Freigabe, kurzem Training, Development-Auswertung und Rücksetzung

| Feld | Wert |
|---|---|
| Test oder Lauf | derselbe Pfad lief hier end-zu-end mit Mock-Lehrern (Nachweis C) |
| Befehl | `python run.py --config config/teachers.local-ahmet.yaml run --arms C --rounds 1` |
| Exitcode | — |
| Artefakt | — |
| Status | **OFFEN — erst nach A–F auf dem Zielsystem; auch dieser erste Lauf bleibt ein technischer Integrationsnachweis und kein wissenschaftliches Ergebnis.** |

## Verbotene Behauptungen (weiterhin nicht belegt)

* dass zwei Lehrer den Schüler verbessern,
* dass das individuelle Lernprofil nachgewiesen sei,
* dass kooperative Destillation funktioniere,
* dass Arm C besser sei als Arm B,
* dass ein kleiner Effekt reproduzierbar sei.

Kein Lauf in diesem Dokument verwendet echte Modellgewichte oder echte Lehrermodelle. v0.1.2 weist ausschließlich nach, dass der technische Versuchsweg korrekt, fortsetzbar, isoliert, rücksetzbar und reproduzierbar arbeitet.
