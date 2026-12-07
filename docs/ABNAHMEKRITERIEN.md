# Abnahmekriterien nach Entwicklungsphasen (§18)

Stand v0.1.2.

## Ergänzungen v0.1.2 (Runtime Integrity)

| Kriterium | Status | Nachweis |
|---|---|---|
| CLI-Resume über getrennte Prozesse, ohne Wiederholung, ohne Neuschreiben der Vorbereitungsartefakte | `DURCH UNIT-TEST GEPRÜFT` + `IN SIMULATION GEPRÜFT` | `tests/test_cli_resume.py`; Nachweis C in `NACHWEISE_v0.1.2.md` (fünf echte Prozesse) |
| Zustandsrekonstruktion: akzeptierter Adapter, Kandidatenzweig, Beobachtungen | `DURCH UNIT-TEST GEPRÜFT` | `reconstruct_arm`; `test_cli_resume_restores_accepted_adapter` |
| Windows-Sandbox-Bundle: kein Netz, Eingabe read-only, geprüfte Runtime, Host-Intake mit Digestbindung | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_windows_sandbox.py` (10 Pflichttests) |
| Windows-Sandbox-Smoke auf dem Zielsystem | `OFFEN` | `python run.py wsb-smoke --runtime-dir … --runtime-digest …` — braucht Windows |
| Docker-Backend führt echten Code aus (kein Host-Runner) | `MIT ECHTEM CONTAINER GEPRÜFT` (kein Modell) | `docker_smoke_report.json`: gültig akzeptiert, falsch verworfen, Timeout verworfen, Netz blockiert |
| kein Deadlock: 400 Ausführungen aus Threads, keine Waisenprozesse, Suite dreimal | `DURCH UNIT-TEST GEPRÜFT` | `test_execution_stress_no_deadlock`; `testsuite_protokolle.txt` |
| externe Lehrer: kein unbestätigtes "released", Stoppzustände, Rundenbericht rundenscharf | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_external_teachers.py` (echte lokale Sockets) |
| Kandidaten-Rollback auf den akzeptierten Zustand (per `student_state_id`) | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_candidate_rollback.py` |
| Hypothesenvertrag friert Bestätigungsrunden ein | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_hypothesis_contract.py`; `13_hypothesis_contract.json` |
| Ein-Weg-Transfer-Slices + versiegelter Final-Holdout, drei Evidenzklassen | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_holdout.py`; `holdout_plan.json` |
| Arm D reihenfolgeunabhängig, vorregistriert, Budgets als Zahlen | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_arm_d_preregistration.py`; `generic_control_schedule.json` |
| ein aufgelöster dtype in `train-smoke` | `DURCH UNIT-TEST GEPRÜFT` | `test_train_smoke_cpu_uses_float32_for_trainer_and_student` |
| Lehreridentität portunabhängig | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_teacher_identity.py` |
| vollständiger Checkpoint-SHA-256 mit Cache, getrennt vom schwachen Fingerabdruck | `IMPLEMENTIERT` | `full_checkpoint_digest`; echter Checkpoint fehlt hier |
| mehrere unabhängige Prüfungen je Trainingsbeispiel (Realmodus verpflichtend) | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_example_quality.py` |
| Z-Fabric-Prinzipien: Revisionskette, Kausalität, Sitzung, Checkpoints, Controller-Zeit | `DURCH UNIT-TEST GEPRÜFT` + `IN SIMULATION GEPRÜFT` | `tests/test_session_fabric.py`; `05_revision.json`, `12_timeline.json`, `session_state.json`, `checkpoints/` |
| echter `train-smoke`, echter Mikrozyklus mit zwei echten Lehrern | `OFFEN` | Abnahmereihenfolge F und G; erst nach A–E auf dem Zielsystem |

Stand v0.1.1 (weiter gültig, soweit oben nicht ersetzt):

## Was die Statusangaben bedeuten

Diese Fassung unterscheidet fünf Zustände. „Schnittstelle vorhanden" ist
**kein** Abnahmezustand.

| Status | Bedeutung |
|---|---|
| `IMPLEMENTIERT` | Der Code existiert und läuft. Über sein Verhalten mit echten Modellen oder in Grenzfällen sagt das nichts. |
| `DURCH UNIT-TEST GEPRÜFT` | Es gibt einen Test, der genau diese Eigenschaft prüft und fehlschlägt, wenn sie verletzt wird. |
| `IN SIMULATION GEPRÜFT` | In einem vollständigen Simulationslauf beobachtet. Der Schüler ist ein Wahrscheinlichkeitsmodell, kein Sprachmodell — die Zahlen sind keine empirischen Befunde. |
| `MIT ECHTEM MODELL GEPRÜFT` | Mit echtem Checkpoint, echten Gewichten, echtem Training ausgeführt. |
| `OFFEN` | Noch nicht umgesetzt oder noch nicht nachgewiesen. |

Ein Kriterium trägt nur den höchsten Status, für den ein Nachweis existiert, der
beim Lesen dieses Dokuments überprüfbar ist. Testzahlen stehen nicht mehr im
Fließtext; maßgeblich ist die Ausgabe von

```bash
python run_tests.py
```

und die Datei `NACHWEISE_v0.1.1.md`, die aus dem tatsächlichen Lauf stammt.

**Kein Punkt in diesem Dokument trägt den Status `MIT ECHTEM MODELL GEPRÜFT`.**
Es hat bisher kein Training mit echten Gewichten stattgefunden. Alles, was über
Lernen, Verbesserung oder den Nutzen zweier Lehrer gesagt werden könnte, ist
damit offen — siehe „Was ausdrücklich nicht nachgewiesen ist".

## Phase 0 — Versuch festlegen

| Kriterium | Status | Nachweis |
|---|---|---|
| ein Schüler, zwei Lehrer, eine Fähigkeit, ein Trainingsbackend | `IMPLEMENTIERT` | `config/*.yaml` |
| feste Vergleichsgruppen A/B/C/D | `DURCH UNIT-TEST GEPRÜFT` | `experiment.control_arms`; `tests/test_arm_d.py` |
| noch kein echtes Training | `IMPLEMENTIERT` | `training.backend: simulated` als Standard |
| Erfolgskriterien vorregistriert und gehasht | `DURCH UNIT-TEST GEPRÜFT` | `runs/<id>/preregistration.json`; `test_the_preregistration_pins_the_base_configuration` |

## Phase 1 — Verbindungen herstellen

| Kriterium | Status | Nachweis |
|---|---|---|
| Verbindung zu den lokalen Servern | `IMPLEMENTIERT` | `python run.py doctor`; `config/teachers.local-ahmet.yaml` für 8080/8081, kein Port 8082 |
| strukturierte JSON-Ausgaben mit Reparaturpfad | `DURCH UNIT-TEST GEPRÜFT` | `providers/base.extract_json` |
| Protokollierung aller Antworten | `IN SIMULATION GEPRÜFT` | `runs/<id>/<arm>/round_*/03..05_*.json`, `teacher_calls` in SQLite |
| **Abnahme:** beide Lehrer liefern unabhängig valide strukturierte Antworten auf dieselbe Diagnoseaufgabe | `OFFEN` | Der Preflight prüft Erreichbarkeit **und Modellidentität** und verweigert zwei Gremiumsplätze auf demselben Server. Die Prüfung braucht zwei laufende Server und ist nicht gelaufen. |

## Phase 2 — Evaluationsbestand aufbauen

| Kriterium | Status | Nachweis |
|---|---|---|
| Diagnose-, Entwicklungs-, verdeckte und Erhaltungsaufgaben (50/40/100/40) | `DURCH UNIT-TEST GEPRÜFT` | `python run.py init-datasets`; jede Aufgabe wird bei der Erzeugung ausgeführt |
| Bestände überschneiden sich nicht | `DURCH UNIT-TEST GEPRÜFT` | `python run.py check-pools` → `clean: true` |
| Schülerscore reproduzierbar | `IN SIMULATION GEPRÜFT` | `simulate --arms A` liefert die Rauschgrenze |
| eingefrorener allgemeiner Bestand für Arm D | `DURCH UNIT-TEST GEPRÜFT` | `python run.py init-generic-control`; `datasets/generic_control/manifest.json`; `tests/test_arm_d.py` |

`python run.py power runs/<id>` sagt, welchen Effekt diese Bestände überhaupt
zeigen können. Für die Plangrößen liegt der kleinste nachweisbare Effekt
deutlich über der Planschwelle von 5 Prozentpunkten. Das ist vor jedem echten
Wirksamkeitsvergleich zu klären und nicht durch mehr Runden zu umgehen.

## Phase 3 — Kooperative Datenerzeugung

| Kriterium | Status | Nachweis |
|---|---|---|
| Entwurf → Kritik → Revision, Rollentausch | `IN SIMULATION GEPRÜFT` | `curriculum/cooperation.py` |
| technische Validierung (acht Prüfungen aus §7.5) | `DURCH UNIT-TEST GEPRÜFT` | `dataset/validator.py` |
| substanzlose Kritik wird zurückgewiesen statt weggemittelt | `DURCH UNIT-TEST GEPRÜFT` | `review_degenerate` |
| **Abnahme:** valider Datensatz entsteht vollautomatisch, wird aber vor dem Training menschlich freigegeben | `DURCH UNIT-TEST GEPRÜFT` | `07_pending_approval.json`; `tests/test_approval_resume.py` |

## Phase 4 — Ein einzelnes Mikrotraining

| Kriterium | Status | Nachweis |
|---|---|---|
| LoRA-Trainingspfad | `IMPLEMENTIERT` | `training/lora_peft.py`; braucht torch/peft/transformers |
| vollständige Trainingskonfiguration erreicht das Backend | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_training_config_passthrough.py` mit `batch_size 7`, `gradient_accumulation 3`, `max_sequence_length 333`, `lora_dropout 0.17`, `validation_split 0.21`, `max_grad_norm 0.73` |
| gespeicherter Adapter je Runde, nie gemergt | `IN SIMULATION GEPRÜFT` | `models/adapters/<adapter_id>/` |
| strukturelle LoRA-Parameter innerhalb einer Kette eingefroren | `DURCH UNIT-TEST GEPRÜFT` | `STRUCTURAL_ADAPTER_CONFIG_MISMATCH`; `tests/test_adapter_chain.py` |
| GPU-Lebenszyklus: Schüler und Lehrer werden vor dem Training freigegeben, der Trainer vor dem Nachladen | `DURCH UNIT-TEST GEPRÜFT` | Spy-Reihenfolge in `tests/test_resource_arbiter_order.py`; `11_resources.json` je Runde |
| eindeutige Identität jedes Schülerzustands | `DURCH UNIT-TEST GEPRÜFT` | `student_state_id`; `tests/test_student_identity.py` |
| Entwicklungs- und Retentionstest, Rundenbericht | `IN SIMULATION GEPRÜFT` | `08_evaluation.json`, `report/<arm>_round_NNN.md` |
| **Abnahme:** der ganze Ablauf ist einmal technisch reproduzierbar | `OFFEN` | `python run.py train-smoke --cpu` ist gehärtet und seine Regeln sind getestet (`tests/test_train_smoke.py`), aber der Befehl ist **nie gegen echte Gewichte gelaufen** — in dieser Umgebung liegt kein Checkpoint. |

## Phase 5 — Mehrere Runden, Kontrollgruppen

| Kriterium | Status | Nachweis |
|---|---|---|
| Arm A (kein Training) als Rauschgrenze | `IN SIMULATION GEPRÜFT` | `runs/v011-arm-test/A/noise_floor.json` |
| Arm B (ein Lehrer) | `IN SIMULATION GEPRÜFT` | `runs/v011-arm-test/B/` |
| Arm C (zwei Lehrer) | `IN SIMULATION GEPRÜFT` | `runs/v011-arm-test/C/` |
| Arm D (allgemeiner Datensatz, eigene Implementierung, Abbruch ohne Bestand) | `DURCH UNIT-TEST GEPRÜFT` + `IN SIMULATION GEPRÜFT` | `tests/test_arm_d.py`; `runs/v011-arm-test/budget_comparison.json` |
| gleiche Bedingungen je Arm (Checkpoint, Bestände, Seeds, frische Schülerkopie) | `IN SIMULATION GEPRÜFT` | `comparison.json` |
| Kandidatenzustand für kleine positive Effekte | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_candidate_state.py`; im Simulationslauf beobachtet |
| Freigabe und echte Fortsetzung ohne erneute Lehreraufrufe | `DURCH UNIT-TEST GEPRÜFT` | `test_resume_does_not_repeat_teacher_calls` |
| erfolgreiche Runden übernehmen, schlechte zurückrollen | `DURCH UNIT-TEST GEPRÜFT` | Dispositionen `ACCEPTED` / `CANDIDATE` / `REJECTED` / `ROLLED_BACK` |
| **Abnahme:** A/B/C/D mit echten Modellen, empirisches Lernprofil | `OFFEN` | Es wurde kein echter Mehr-Runden-Versuch gestartet — der Auftrag verbietet ihn, solange die Kernpfade nicht nachgewiesen sind. Das vorhandene Lernprofil ist simuliert und als solches gekennzeichnet. |

## Phase 6 — Sicherheit der Codeausführung

| Kriterium | Status | Nachweis |
|---|---|---|
| `SandboxRunner` härtet den Subprozess | `IMPLEMENTIERT` | `sandbox/runner.py` — ausdrücklich **keine** Sicherheitsgrenze |
| isolierte Ausführungsart (`wsl`, `docker`) | `DURCH UNIT-TEST GEPRÜFT` | `sandbox/isolation.py`; `tests/test_execution_isolation.py` prüft: kein Netzwerk, nicht privilegierter Benutzer, gedroppte Capabilities, eigener tmpfs, Prozess-, Speicher- und Zeitgrenzen, genau ein Mount, keine API-Schlüssel |
| Host-Ausführung wird ohne ausdrückliche Freigabe verweigert | `DURCH UNIT-TEST GEPRÜFT` | `--allow-unsafe-host-execution` |
| **Abnahme:** ein echter Lauf in einem Container | `OFFEN` | Nicht ausgeführt. |

## Schutz vor Selbsttäuschung (§17)

| Kriterium | Status | Nachweis |
|---|---|---|
| verdeckte Bestände bleiben verdeckt (Kontaminationsprüfung blockierend) | `DURCH UNIT-TEST GEPRÜFT` | `algorithms/contamination.py` |
| Leck-Stolperdraht über n-Gramme | `DURCH UNIT-TEST GEPRÜFT` | `LeakGuard` |
| Memorisierung wird gemessen und kann eine Runde ungültig machen | `DURCH UNIT-TEST GEPRÜFT` | `test_a_memorising_round_is_never_a_candidate` |
| Artefakte sind fortschreibend und gehasht | `DURCH UNIT-TEST GEPRÜFT` | `RunStore.verify()`; `test_resume_does_not_overwrite_existing_artifacts` |
| Vorregistrierung kann nicht nachträglich geändert werden | `DURCH UNIT-TEST GEPRÜFT` | `PREREGISTRATION_MISMATCH` |
| Freigabe ist an Datensatz-, Validierungs- und Vorregistrierungs-Digest sowie Elternzustand gebunden | `DURCH UNIT-TEST GEPRÜFT` | `tests/test_approval_resume.py` |
| simulierte Ergebnisse tragen `evidence_class: SIMULATION` | `IN SIMULATION GEPRÜFT` | jeder Datensatz, jeder Bericht |

## §19 — Wann die Hypothese als vorläufig bestätigt gilt

Die fünf Bedingungen werden nicht erzählt, sondern in `comparison.json` und der
Behauptungsmatrix geprüft. Keine davon ist erfüllt, weil keine mit echten
Modellen gemessen wurde:

1. Zwei-Lehrer-Variante besser als die Baseline — gegen die **Rauschgrenze**,
   nicht gegen null
2. Verbesserung auf unbekannten Aufgaben — eigener Transferschnitt mit
   zurückgehaltenen Familien und Codeformen
3. Effekt bleibt bei Wiederholung — ohne zweiten Lauf steht *Not claimed*
4. Erhaltungsbestand fällt nicht erheblich — einseitige Nicht-Unterlegenheit
5. Zwei Lehrer besser oder stabiler als ein Lehrer — Differenz gegen die
   Rauschgrenze

## §20 — Was ausdrücklich nicht gebaut ist

Kein Endlosbetrieb, keine autonome Zielerzeugung, keine automatische Modellwahl,
keine Änderung der Erfolgsmaßstäbe zur Laufzeit (mechanisch verhindert), keine
mehreren gleichzeitigen Fähigkeiten, kein vollständiges Fine-Tuning, kein
selbstständiges Herunterladen von Modellen, keine automatische Veröffentlichung,
kein Training ohne menschliche Freigabe (Standard `true`).

## Was ausdrücklich nicht nachgewiesen ist

Diese Liste gehört zur Abnahme. Sie zu kürzen, ohne einen Lauf durchgeführt zu
haben, wäre genau der Fehler, den v0.1.1 beheben soll.

1. **Kein echtes Training.** Kein einziger Gradientenschritt auf echten
   Gewichten.
2. **Keine echten Lehrermodelle.** Alle Lehrerantworten in allen bisherigen
   Läufen stammen von `MockTeacherProvider`.
3. **Keine Aussage über zwei Lehrer.** Ob zwei Lehrer ein Modell besser
   unterrichten als einer, ist unbeantwortet. Der Simulationslauf zeigt für
   B, C und D dieselben Zahlen, weil der simulierte Schüler auf die Herkunft
   der Daten nicht reagiert — das ist eine Eigenschaft des Simulators, kein
   Befund.
4. **Kein Container-Lauf.** Die Isolationsrichtlinie ist getestet, ein Lauf
   unter `docker` oder `wsl` hat nicht stattgefunden.
5. **Keine Live-Preflight-Prüfung** gegen zwei laufende Server.
6. **Statistische Aussagekraft ungeklärt.** Die Bestandsgrößen aus dem Plan
   können den Zieleffekt von 5 Prozentpunkten nicht auflösen. Der erste echte
   Lauf ist deshalb als `TECHNICAL_SMOKE` zu markieren und darf nicht als
   Lernbeleg in die Behauptungsmatrix eingehen.
