# Änderungen

## v0.1.2 — Runtime Integrity & First Real Smoke Readiness

Keine neuen Analyseverfahren, keine Optimierungsalgorithmen, keine
Agentenrollen, keine statistischen Modelle. Diese Fassung schließt die Lücke
zwischen Einzelkomponenten, Unit-Tests und dem tatsächlichen vollständigen
Laufpfad. Es wurde kein wissenschaftlicher Mehr-Runden-Versuch durchgeführt;
was real lief und was offen ist, steht in `NACHWEISE_v0.1.2.md`.

### 1 Der Resume-Pfad funktioniert durch die echte CLI

Vorher rief `resume` erneut `prepare()` auf und scheiterte an den eigenen
append-only Artefakten (`FileExistsError: pool_separation.json already exists`).

* `prepare_new_experiment()` und `load_existing_experiment()` sind getrennt;
  ein Resume schreibt keines der Vorbereitungsartefakte erneut
* vor jeder Fortsetzung: Hashkette geprüft, Konfiguration gegen die
  registrierte verglichen (`BINDING_CONFIG_FIELDS`), Preregistrierung geladen
  statt neu erzeugt — `created_at` erzeugt keinen neuen Digest mehr
* Zustandsrekonstruktion je Arm aus den Artefakten: akzeptierter Adapter,
  Kandidatenzweig, Beobachtungen, Vorschläge, Trainingskonfigurationen,
  offene Approval-Runde (`reconstruct_arm`)
* eine fortgesetzte Runde beginnt auf dem akzeptierten Adapter, nie auf einem
  frisch geladenen Basismodell; simulierte Adapter werden dafür wie echte auf
  die Platte geschrieben und zurückgelesen
* `resume --rounds N` setzt einen Lauf auch nach abgeschlossenen Runden fort
* acht End-to-End-Tests durch `cli.main` mit echten Argumentlisten
  (`tests/test_cli_resume.py`); der Nachweis in `NACHWEISE_v0.1.2.md` läuft
  zusätzlich über fünf getrennte Betriebssystem-Prozesse

### 2 Windows Sandbox ist der Standard-Ausführungsweg; Docker bleibt optional

Nach dem Referenzpfad des EvoGenesis App Creators, ohne zweites inkompatibles
Sandbox-System:

* neu `sandbox/windows_sandbox.py`: unveränderliches Bundle je Mikrodatensatz,
  `.wsb` mit deaktiviertem Netzwerk, Eingabe read-only, getrennter
  beschreibbarer Ausgabeordner, geprüfte eingebettete CPython-Runtime
  (SHA-256; Authenticode auf Windows), host-eigener Inner-Runner mit
  Timeout je Beispiel, strukturiertes `result.json`, Host-Intake mit Bindung
  an Manifest und Programmdigests
* ein Sandbox-Lauf pro Mikrodatensatz — nie eine Sandbox pro Beispiel
* `audit_bundle` verweigert Bundles mit Schlüsseln, Gewichten, Historien oder
  Lehrerkonfigurationen; ein fehlendes `result.json` verwirft den ganzen Stapel
* Betriebsarten `windows_sandbox` (Standard) und `restricted_host` (nur mit
  sichtbarer Warnung und `--allow-unsafe-host-execution`); WSL wird als
  `separation_only` geführt und nie als Isolation bezeichnet
* neu `python run.py sandbox-runtime <pfad>` (Runtime registrieren) und
  `python run.py wsb-smoke` (gültig/falsch/Timeout-Smoke; baut und auditiert
  überall, startet nur auf Windows)
* zehn Pflicht-Integrationstests (`tests/test_windows_sandbox.py`)
* Docker-Backend weiter vorhanden und hier real nachgewiesen
  (`docker_smoke_report.json`), aber nirgends vorausgesetzt

### 3 Der Thread-/Subprozess-Hänger ist strukturell beseitigt

`preexec_fn` lief zwischen fork und exec in einem Kind, das nur den forkenden
Thread erbt — jeder von einem anderen Thread gehaltene Lock (Allocator,
Import) blieb im Kind für immer gehalten. Die Evaluation forkt aus einem
ThreadPool: die Suite blieb deshalb gelegentlich stehen.

* kein `preexec_fn` mehr; das Kind setzt seine Grenzen selbst nach exec
  (`CDIST_LIMIT_*`-Umgebung, `_apply_limits` im Harness)
* eigene Session je Kind; ein Timeout killt die ganze Prozessgruppe, auch
  Enkel — keine verwaisten Prozesse
* `test_execution_stress_no_deadlock`: 400 Ausführungen aus vier Threads
  unter globalem Zeitbudget, Ergebniszählung, Waisen-Prüfung über /proc
* die volle Suite läuft dreimal nacheinander durch (Protokoll liegt bei)

### 4 Externe Lehrer werden ehrlich verwaltet

`panel.stop_all()` behauptete "teachers released" auch im external-Modus, in
dem die Suite die Prozesse auf 8080/8081 gar nicht besitzt.

* Stopp-Zustände `STOP_REQUESTED / STOP_CONFIRMED / STILL_RUNNING /
  MANUAL_ACTION_REQUIRED / NOTHING_TO_STOP`, je Mitglied
* nur ein bestätigter Stopp (Prozess beendet und Endpunkt dunkel) zählt als
  Freigabe; `require_stopped()` verlangt sonst manuelles Eingreifen
  ("Bitte Lehrerserver stoppen.")
* optionale Hooks `start_command` / `stop_command` / `health_url`; ein Hook,
  der läuft, aber nichts beendet, ist `STILL_RUNNING`
* der Arbiter meldet unbestätigte Freigaben als
  `resource_release_unconfirmed`; `11_resources.json` enthält nur noch die
  Ereignisse der aktuellen Runde (`summary(since=mark)`)
* neuer Modus `panel.mode: mock` für End-to-End-Läufe der echten CLI ohne
  Server

### 5 Kandidatenzweige setzen auf den richtigen Punkt zurück

`training_parent_adapter` ist nicht automatisch der Rücksetzpunkt: eine
gescheiterte Bestätigung trainierte auf Kandidat A, zurückzusetzen ist aber
auf den akzeptierten Zustand M.

* `run_round(rollback_adapter=...)`; der Runner übergibt immer den
  akzeptierten Adapter als Rücksetzpunkt
* vier Pflichttests prüfen die tatsächliche `student_state_id`
  (`tests/test_candidate_rollback.py`)

### 6 Die Bestätigungshypothese ist eingefroren

* neu `algorithms/hypothesis.py`: `HypothesisContract` mit
  `hypothesis_id`, Zielkompetenz, Fehlerkategorie, Lehrstrategie, erlaubten
  Beispieltypen, Schwierigkeits- und Größenband, struktureller
  Trainingskonfiguration, primärer Erfolgsdefinition
* beim Entstehen eines Kandidaten als `13_hypothesis_contract.json`
  festgeschrieben; die Bestätigungsrunde wird vorher dagegen geprüft und ihr
  Vorschlag auf den Vertrag gepinnt
* Änderungen an Seed, Formulierungen und Einzelbeispielen sind Replikation;
  alles andere ist `HYPOTHESIS_CONTRACT_VIOLATION`

### 7 Echte finale Holdout-Trennung

* neu `tasks/holdout.py`: deterministischer Split des verdeckten Bestands in
  rotierende Ein-Weg-Transfer-Slices und einen versiegelten Finalbestand;
  als `holdout_plan.json` eingefroren, beim Resume gegengeprüft
* jeder Slice speist höchstens eine adaptive Entscheidung je Arm
  (`holdout_ledger.json`); ein verbrauchter Slice wird verweigert
* der versiegelte Bestand ist w ä h r e n d der Entwicklung nicht lesbar
  (`SealedHoldoutError`), wird den Lehrern nie gezeigt und läuft genau einmal
  nach Abschluss (`evaluate_sealed_holdout`); er darf keine weitere Runde
  auslösen
* drei Evidenzklassen im Bericht: `adaptive_development_evidence`,
  `one_use_transfer_evidence`, `sealed_final_evidence`

### 8 Arm D vollständig vorregistriert

* feste Ausführungsreihenfolge `A, B, C, D`; "D,A,B,C" wird umgeordnet, ein
  D-Lauf ohne B oder C wird mit Begründung verweigert
  (`canonical_arm_order`)
* `generic_control_schedule.json` vor Rundenbeginn: Beispiele je Runde,
  Tokenbudgetbereich, Schwierigkeitsverteilung, Beispieltypen,
  Trainingskonfiguration — und wonach D sich nie richtet
* der Budgetvergleich berichtet tatsächliche Werte, Differenzen und die
  effektive Toleranz (inkl. Stichprobenrauschen der Histogramme); unter zwei
  Armen ist er `comparable: false` mit Begründung, nie stillschweigend wahr

### 9–12 Laufzeit-Ehrlichkeit im Kleinen

* `train-smoke`: ein aufgelöster Datentyp für Trainer, Student, Adapterprüfung
  und Testerzeugung; `--cpu` heißt float32; `resolved_dtype` und die
  ursprünglich konfigurierte Angabe stehen getrennt im Bericht
* Lehreridentität vom Port getrennt: `endpoint_identity` / `model_identity` /
  `model_digest` mit Quellenleiter (Dateihash → Servermetadaten → Name →
  Deklaration mit Warnung); dasselbe Modell auf 8080 und 8081 wird erkannt
  ("ein Modell im Selbstgespräch")
* Checkpoint-Fingerabdruck: einmaliger vollständiger SHA-256 über alle Shards
  und Konfigurationsdateien, gecacht gegen Dateiliste+Größe+ns-mtime+Stichprobe;
  Berichte unterscheiden `full_digest` und `weak_fingerprint`
* Mindestqualität der Trainingsbeispiele: aus der Referenzantwort abgeleitete
  Normal-, Grenz-, Fehler- und Variationsprüfungen
  (`dataset/quality.py`); eine "korrigierte" Ausnahmebehandlung, die auf der
  Fehlerprobe selbst wirft, ist ein falsches Label und wird im Realmodus
  verworfen (`require_check_suite`, automatisch bei `evidence_class: REAL`)

### Z-Fabric-Übernahme (Ergänzungsauftrag)

* neu `session/`: nach den erprobten Z-Fabric-Prinzipien, ohne die Z-Layer
  (keine Tokenizer-Brücken, keine Logit-Kopplung)
* `RevisionChain`: zwingend alternierende Vollrevisionen mit
  `parent_hash`/`output_hash`/`revision_hash`, versionierte JSON-Verträge
  (`DiagnosisDocument` … `NextInterventionProposal`), kein Best-of, keine
  Mehrheit; im Rundenartefakt `05_revision.json` als `revision_chain`
* `TraceLog`: monotone Sequenznummern, `correlation_id`/`causation_id`,
  Kausalkette Diagnose→…→Entscheidung, Geheimnis-Scrubbing
* `SessionState`: ACTIVE/PAUSED/CLOSED/FAILED plus AWAITING_APPROVAL,
  AWAITING_TEACHER_SHUTDOWN, TRAINING, EVALUATING,
  CANDIDATE_PENDING_CONFIRMATION; `next_required_action`, `state_version`;
  atomar als `session_state.json`
* Checkpoints nach jedem Hauptschritt mit allen Identitäten
  (`checkpoints/checkpoint_*.json`)
* `RoundTimeline`: alle Rundenzeiten vom Controller (`12_timeline.json`);
  Modellzeiten sind Payload, nie Chronologie
* `LearningContext`: deterministisch aus der Historie, read-only für die
  Lehrer; Beobachtungen sind zustandsgebunden
  (`observed_on_state_id`, `superseded_by_state_id`) und werden überholt,
  nie gelöscht
* zwölf Pflichttests (`tests/test_session_fabric.py`)

### Bekannte Lücken

Vollständig in `NACHWEISE_v0.1.2.md`; unverändert verboten sind die Aussagen,
dass zwei Lehrer den Schüler verbessern, dass das Lernprofil nachgewiesen sei,
dass kooperative Destillation funktioniere, dass Arm C besser sei als Arm B
oder dass ein kleiner Effekt reproduzierbar sei.

## v0.1.1 — Experimental Integrity & Real-Run Readiness

Diese Fassung fügt keine Statistik, keine Gaußprozesse, keine
Optimierungsverfahren und keine weitere Bewertungsschicht hinzu. Sie repariert
die Pfade, auf denen ein echter Versuch überhaupt erst laufen darf. Alle
dreizehn Punkte des Auftrags sind umgesetzt; was davon *nachgewiesen* ist und
was nicht, steht in `docs/ABNAHMEKRITERIEN.md` und `NACHWEISE_v0.1.1.md`.

### 1 Arm D ist ein echter Kontrollarm

Vorher nahm `ExperimentRunner` `generic_examples` entgegen, legte sie in
`self.generic_examples` und benutzte sie nie wieder; Arm D lief denselben
zielgerichteten Lehrerpfad wie Arm B.

* neu `tasks/generic_control.py`: ein vor dem Versuch eingefrorener Bestand aus
  20 Operationen × 4 Codeformen × 4 Beispieltypen, jedes Beispiel bei der
  Erzeugung ausgeführt und gegen die verdeckten Bestände geprüft
* `datasets/generic_control/` mit `examples.jsonl` und `manifest.json`
  (`purpose`, `generated_before_experiment`, `student_diagnosis_used`, `digest`)
* `python run.py init-generic-control`
* Arm D erhält weder Fehlercluster noch Diagnose noch Primärschwäche noch die
  Rundenhypothese: `GenericBank.draw()` besitzt keinen Parameter, durch den so
  etwas hineinkäme — ein Test prüft die Signatur
* fehlt der Bestand, bricht der Lauf mit `GenericControlMissing` ab und nennt
  den Befehl, statt still auf den Ein-Lehrer-Pfad zurückzufallen
* **Budgetangleichung:** Arm D übernimmt pro Runde die Anzahl Beispiele, die die
  kooperativen Arme *tatsächlich* erreicht haben, nicht die angeforderte. Ein
  vorgeprüfter Bestand verliert in der Validierung nichts, die Lehrerarme
  schon — ohne Angleichung bekäme die Kontrolle bis zu ein Viertel mehr Daten
  als die Arme, die sie kontrollieren soll
* `compare_training_budgets()` und `runs/<id>/budget_comparison.json`
* erst danach steht `control_arms: [A, B, C, D]` in der Standardkonfiguration

### 2 Die vollständige Trainingskonfiguration erreicht das Backend

Vorher wurden aus `training.yaml` nur fünf Werte übernommen; dass die Berichte
trotzdem stimmig aussahen, lag daran, dass die Python-Standardwerte zufällig den
YAML-Standardwerten entsprachen.

* `RoundController(base_training_config=...)` und `resolve_training_config()`
  über `dataclasses.replace`
* überschrieben werden ausschließlich `learning_rate`, `epochs`, `lora_rank`,
  `lora_alpha`, `seed`; alle übrigen zwölf Felder stammen aus der
  Benutzerkonfiguration
* die aufgelöste Konfiguration steht in `06_validation.json` (was freigegeben
  wird), `07_training.json` (was trainiert wurde) und der Vorregistrierung
* nachgewiesen mit `batch_size 7`, `gradient_accumulation 3`,
  `max_sequence_length 333`, `lora_dropout 0.17`, `validation_split 0.21`,
  `max_grad_norm 0.73`

### 3 Adapterketten lügen nicht mehr über ihre Struktur

* `StructuralAdapterMismatch` mit dem Code `STRUCTURAL_ADAPTER_CONFIG_MISMATCH`
* beim Laden eines Elternadapters wird dessen `adapter_config.json` gelesen und
  mit der angeforderten Konfiguration verglichen; bei Abweichung bricht der Lauf
  ab, statt weiterzutrainieren und im Bericht einen Rang zu nennen, der nie
  benutzt wurde
* fehlt die `adapter_config.json`, wird ebenfalls abgebrochen: eine Kette blind
  fortzusetzen ist kein besserer Zustand als eine falsche Angabe
* `lora_rank` und `lora_alpha` verlassen den adaptiven Suchraum, sobald eine
  Runde einen Elternadapter besitzt

### 4 Der Ressourcen-Arbiter ist angeschlossen

Vorher existierte die Klasse, wurde importiert und nie instanziiert.

* Diagnose, Lehren, Training und Evaluation laufen in echten Phasenbereichen
* Freigaberegel je Phase; beim Eintritt in `train` werden **Schüler und Lehrer**
  freigegeben, nicht nur die Lehrer
* `trainer.release()` unmittelbar nach dem Speichern des Adapters, bevor der
  Schüler neu geladen wird
* Phasenwechsel und Freigaben sind Ereignisse; `11_resources.json` je Runde
* die Reihenfolge `student.release → panel.stop_all → trainer.train →
  trainer.release → student.attach_adapter → student.answer` wird mit
  Spy-Objekten geprüft, nicht die Existenz der Klasse

### 5 Freigabe und echte Fortsetzung

Vorher hielt eine Runde bei `AWAITING_APPROVAL` an, und der erneute Aufruf
startete wieder bei der Diagnose — mit `FileExistsError` gegen die eigenen
append-only Artefakte. Die dokumentierte Fortsetzung „mit `--approve`"
funktionierte nicht.

* neu `controller/approval.py`: Phasenmaschine, Freigabeartefakt, Fortsetzungsplan
* `python run.py approve <run> --arm C --round 1` und `python run.py resume <run>`
* die Freigabe ist an vier Größen gebunden: Datensatz-Digest,
  Validierungs-Digest, Vorregistrierungs-Digest und Elternzustand. Bewegt sich
  eine davon, wird sie verweigert und benennt welche
* beim Fortsetzen werden Diagnose, Entwurf, Kritik, Revision, Datensatz und
  Validierung **von der Platte gelesen**; kein zweiter Lehreraufruf, und
  trainiert wird genau der Datensatz, der gesichtet wurde

### 6 Jeder Schülerzustand hat eine eigene Identität

Vorher blieb `version` auch nach dem Anhängen und Zurückrollen von Adaptern
gleich, sodass vier verschiedene Modellzustände im Bericht als einer erschienen.

* neu `student/identity.py`: `base_checkpoint_id`, geordnete `adapter_chain` mit
  Datei-Digest, `parent_state_id` → `student_state_id`
* die Identität hängt an der *Geschichte*: dieselbe Adapterdatei über einem
  anderen Elternzustand ergibt eine andere Id
* enthalten in jedem Evaluationsergebnis, jeder Trainingsaufzeichnung, jeder
  Rundenhistorie, jedem Bericht und jedem Freigabeartefakt
* neu unterschieden: `student_state_evaluated` (auf welchen Gewichten gemessen
  wurde) gegenüber `student_state_after` (wo die Runde endet — nach einer
  verworfenen Runde wieder der Elternzustand)
* nach `detach_adapter()` stimmt die Identität wieder exakt mit dem Basismodell
  überein

### 7 Kleine positive Effekte bleiben erhalten, ohne behauptet zu werden

* Dispositionen `ACCEPTED` / `CANDIDATE` / `REJECTED` / `ROLLED_BACK`
* ein positiver, aber unterpowerter Verlauf mit gehaltener Retention, ohne Leck
  und ohne Memorisierung wird `CANDIDATE`: eigener Zweig, keine Erfolgsaussage,
  nicht Teil der akzeptierten Kette
* eine Bestätigungsrunde läuft unter derselben vorregistrierten Hypothese;
  bestätigt sie, wird der Kandidat übernommen (`CANDIDATE_CONFIRMED`), sonst
  verworfen (`CANDIDATE_NOT_CONFIRMED`)

### 8 `train-smoke` gehärtet

* eindeutige Adapter-Id je Lauf (`smoke-<zeitstempel>-<pid>`), Zielordner muss
  leer sein — vorher konnte das Ergebnis eines früheren Laufs als Erfolg gelten
* Erfolg verlangt `adapter_model.safetensors`, `adapter_config.json` und
  `training_config.json`, nicht bloß `adapter.exists()`
* beide Verlustwerte werden mit `math.isfinite()` geprüft
* nach `detach_adapter()` wird `student.identity()["adapter"] is None` geprüft
* `adapter_attached`, `generation_completed` und `adapter_detached` sind drei
  getrennte Felder
* `--cpu` bedeutet standardmäßig `float32`; `--dtype` überschreibt das
* `--cpu` zusammen mit `--load-in-4bit` wird abgelehnt, ebenso `float16` auf CPU
* Modell- und Adapteridentität samt Prüfsummen im Bericht
* der Bericht trägt `marker: TECHNICAL_SMOKE` und sagt ausdrücklich, dass er
  nichts über Lernen aussagt

### 9 Konfiguration für die vorhandene lokale Umgebung

* `config/teachers.local-ahmet.yaml`: Granite auf 8080, Qwen auf 8081,
  `panel.mode: external`, keine Annahme eines Servers auf 8082
* der Preflight prüft weiterhin, dass hinter beiden Adressen verschiedene
  Modellidentitäten antworten

### 10 Ausführung von Modellcode

* neu `sandbox/isolation.py` mit den Backends `host`, `wsl`, `docker`
* der Container läuft ohne Netzwerk, read-only, mit eigenem tmpfs, als
  unprivilegierter Benutzer, ohne Capabilities, mit Prozess-, Speicher- und
  CPU-Grenzen, mit genau einem Mount (dem Arbeitsordner) und ohne API-Schlüssel
* ein echter Lauf auf dem blanken Host wird verweigert; die Verweigerung nennt
  beide Auswege und verlangt sonst `--allow-unsafe-host-execution`
* die Richtlinie wird als `execution_policy.json` mitgeschrieben

### 11 Dokumentation

* `docs/ABNAHMEKRITERIEN.md` neu geschrieben mit fünf Statusstufen:
  `IMPLEMENTIERT`, `DURCH UNIT-TEST GEPRÜFT`, `IN SIMULATION GEPRÜFT`,
  `MIT ECHTEM MODELL GEPRÜFT`, `OFFEN`. „Schnittstelle vorhanden" gilt nicht
  mehr als Abnahme
* **kein einziger Punkt trägt `MIT ECHTEM MODELL GEPRÜFT`**
* keine festen Testzahlen mehr im Fließtext; maßgeblich ist der Testlauf
* die falschen Angaben aus v0.1.0 sind korrigiert: Phase 4 und Phase 5 waren
  nicht abgenommen, die `--approve`-Anleitung war falsch, der Arbiter war nicht
  integriert
* neu `tools/evidence.py` erzeugt `NACHWEISE_v0.1.1.md`, indem es die Nachweise
  ausführt; ein gescheiterter Nachweis steht als gescheitert darin

### Bekannte Lücken

Vollständige Liste in `NACHWEISE_v0.1.1.md`, Abschnitt 8.

* kein echtes Training, kein echter Checkpoint, keine echten Lehrermodelle
* kein Lauf in Container oder WSL
* keine Live-Preflight-Prüfung gegen zwei laufende Server
* **keine Aussage darüber, ob zwei Lehrer ein Modell verbessern.** Der
  Simulationslauf kann das nicht beantworten: der simulierte Schüler reagiert
  nicht auf die Herkunft der Daten, weshalb B, C und D dieselben Zahlen zeigen.
  Das ist eine Eigenschaft des Simulators, kein Befund
* die Plan-Bestandsgrößen können den Zieleffekt von 5 Prozentpunkten nicht
  auflösen; der erste echte Rundenlauf ist als `TECHNICAL_SMOKE` zu markieren

## v0.1.0

Erster technischer Grundrahmen nach §23 des Projektplans, plus die Algorithmen
für Beurteilung und Anpassung.

**Erfüllt den Auftrag §23**

* zwei OpenAI-kompatible lokale Provider, nur Standardbibliothek
* feste JSON-Schemata für Diagnose, Trainingsbeispiel, Kritik, Rundenhypothese,
  Revision und Rundenentscheidung
* versionierte Run-Struktur mit Hashkette über alle Artefakte
* vollständiger simulierter Mikrozyklus ohne echtes Training
* Lehrer A entwirft, Lehrer B kritisiert, Lehrer A revidiert; Rollentausch
  zwischen den Runden
* alle Ein- und Ausgaben unverändert gespeichert, append-only
* keine verdeckten Testdaten an Lehrermodelle — mechanisch durchgesetzt
* keine Autonomie, kein Endlos-Loop, kein echtes Training

**Darüber hinaus**

* Statistikschicht: gepaarter Bootstrap, exakter McNemar, Wilson,
  Nicht-Unterlegenheit, Holm, Teststärke/MDE, Dirichlet-Posterior
* Entscheidungskaskade mit Begründungscodes, reine Funktion, geprüfte Reihenfolge
* Ursachenzuordnung über §11 A–D mit Evidenzlisten und Verweigerungsoption
* Vorschlagslogik: Leiter, Regelschicht mit Unterraumsperre, Gaußprozess mit
  Expected Improvement unter Retentionsbedingung, Trust-Region,
  Thompson-Sampling über Lehrstrategien
* Fähigkeitsmodell (Rasch) mit Zone der nächsten Entwicklung als
  Schwierigkeitsziel
* Fehlercluster-Priorisierung mit optimistischer Fehlerrate
* Datenqualität: MinHash/AST-Deduplikation, effektive Stichprobengröße,
  Kontaminationsprüfung in zwei Schweregraden, submodulare Auswahl unter Quoten
* Selbsttäuschungsschutz: LeakGuard, Vorregistrierung mit Hash,
  Memorisierungsscore, Lehrer-Kalibrierung, entscheidende Items,
  automatisch erzeugte Behauptungsmatrix
* Gremiumsverwaltung über `llama_autopilot.py` mit VRAM-Budgetprüfung,
  sequentiellem Modellwechsel und Ressourcen-Arbiter
* 230 ausführbare Aufgaben in vier nachweisbar getrennten Beständen
* `power`-Analyse: welcher Effekt ist mit diesen Beständen überhaupt nachweisbar
* Testsuite lauffähig ohne pytest (`tools/minipytest.py`)

**Nachgezogen nach Rückfrage „wie soll man die Änderung prüfen?"**

* `train-smoke`: ein winziger echter LoRA-Lauf (acht Beispiele, eine Epoche,
  CPU möglich), der Adapter schreibt, anhängt, eine Antwort erzeugt und abhängt
  — das Abnahmekriterium von Phase 4 in einem Befehl
* Fehler behoben: bei zu langem Prompt konnte die Rechts-Kürzung ein Beispiel
  vollständig maskieren; ein Batch daraus ergibt NaN-Verlust, was als „das
  Training hat nichts getan" fehlgedeutet und der Trainingskonfiguration
  zugeschrieben worden wäre. Der Prompt wird jetzt von links gekürzt, die
  Antwort bleibt immer erhalten; Beispiele, deren Antwort allein nicht passt,
  werden verworfen und protokolliert
* Abbruch mit Begründung, wenn der Verlust nicht endlich ist
* zehn Tests für die Tokenisierung mit Stub-Tokenizer: prüfen genau den Pfad,
  der ohne GPU nicht ausführbar ist (Maskierung, Links-Kürzung, Kettenvorlage)
* `docs/ECHTES_TRAINING.md`: Ablaufplan in fünf Schritten, mit den Feldern, an
  denen man erkennt, dass wirklich trainiert wurde, und den Fehlern, die zuerst
  auftreten
* `doctor` nennt die nächsten Schritte

**Bekannte Lücken**

* echter LoRA-Lauf noch nicht ausgeführt (Schnittstelle fertig, braucht torch)
* Live-Abnahme von Phase 1 braucht laufende Modellserver
* die Plan-Schwellen sind mit den Plan-Beständen nicht nachweisbar; siehe
  `docs/ABNAHMEKRITERIEN.md`, Phase 2
