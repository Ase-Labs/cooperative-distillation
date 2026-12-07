# Adaptive kooperative Mikro-Destillation — v0.1.2

## Überblick

Forschungsumgebung für die Frage, ob zwei größere Lehrermodelle gemeinsam einen zugeschnittenen Trainingsprozess (Diagnose, Mikrodatensatz, Kritik, Revision, LoRA-Training) erzeugen können, durch den ein kleines Schülermodell auf unbekannten Aufgaben messbar besser wird. Jede Runde wird gemessen und nach vorregistrierten statistischen Regeln bewertet; Kontrollarme (A–D) trennen den Beitrag der Lehrerkooperation von Messrauschen und beliebigen Daten.

- **Status:** Forschungsprototyp (Alpha, v0.1.2). Der vollständige Mikrozyklus läuft in der Simulation mit Mock-Lehrern; ein echter LoRA-Lauf und ein Zyklus mit zwei echten Lehrermodellen sind laut `NACHWEISE_v0.1.2.md` noch offen. Ein wissenschaftliches Ergebnis liegt nicht vor.
- **Voraussetzungen:** Python ≥ 3.9 und `pyyaml`. Für echte Läufe zusätzlich `torch`, `transformers`, `peft`, `accelerate` sowie OpenAI-kompatible Lehrer-Server (z. B. llama.cpp `llama-server`); für Tests `pytest` (sonst der mitgelieferte Ersatz-Runner).
- **Schnellstart:** `pip install pyyaml`, dann `python run.py check-pools`, `python run.py simulate --arms A,B,C` (offline, ohne Modellserver und GPU) und `python run.py doctor`; Tests: `python run_tests.py`.
- **Nachweise und Review:** `CHANGELOG.md`, `NACHWEISE_v0.1.2.md`, `docs/ABNAHMEKRITERIEN.md`, `docs/Projektreview_Gremium.md`.
- **Lizenz:** MIT – siehe [`LICENSE`](LICENSE). Nutzung, Änderung und Weitergabe sind frei, auch kommerziell; der Urhebervermerk „Copyright (c) 2026 Ahmet Ase“ muss erhalten bleiben.

---

Eine lokal ausführbare Forschungsumgebung für genau eine Frage:

> Können zwei größere Lehrermodelle gemeinsam einen zugeschnittenen
> Trainingsprozess erzeugen, durch den ein kleineres Schülermodell auf
> **unbekannten** Aufgaben messbar besser wird?

Der Zustand von v0.1.0 entspricht dem Auftrag aus §23 des Projektplans:
der vollständige Mikrozyklus läuft, aber **ohne echtes Training**. Dazu kommt
das, was der Plan als Lücke offenlässt und was den Unterschied zwischen einem
Ergebnis und einer Hoffnung macht: die Algorithmen für Beurteilung und
Anpassung.

---

## In 60 Sekunden

```bash
python run.py init-datasets          # 230 Aufgaben erzeugen und einzeln prüfen
python run.py check-pools            # beweisen, dass sich die Bestände nicht überschneiden
python run.py simulate --arms A,B,C  # kompletter Lauf, offline, ohne Modellserver
python run.py doctor                 # was ist erreichbar, was fehlt
```

`simulate` braucht keinen Modellserver, kein torch und keine GPU. Es prüft die
Pipeline, nicht ein Modell — jedes dabei erzeugte Artefakt trägt
`evidence_class: "SIMULATION"`, und jeder Bericht sagt das in der größten Zeile
oben auf der Seite.

Nur `pyyaml` ist Pflicht. Alles andere ist Standardbibliothek.

---

## Was hier über den Plan hinaus gebaut wurde

Der Plan beschreibt den Ablauf sehr genau und lässt eine Stelle offen: wie
genau aus Messungen eine Entscheidung wird und wie aus einer Entscheidung der
nächste Versuch. Das ist die eigentliche Substanz, weil das Hauptrisiko nicht
ein technischer Fehler ist, sondern ein falscher Erfolgsnachweis.

### 1. Beurteilung: die Runde wird nicht nach Gefühl bewertet

| Frage | Werkzeug |
|---|---|
| Ist Δ größer als das Messrauschen? | gepaarter Bootstrap über Item-Ergebnisse, exakter McNemar, Wilson-Intervalle |
| Darf man Ziel **und** Transfer gleichzeitig behaupten? | Holm-Korrektur über die Metrikfamilie |
| Ist „maximal 2 Punkte Retentionsverlust" erfüllt? | einseitiger Nicht-Unterlegenheitstest gegen die vorregistrierte Marge |
| Kann man den Effekt bei dieser Aufgabenzahl überhaupt sehen? | kleinster nachweisbarer Effekt (MDE) und erforderliche Stichprobengröße |
| Wie wahrscheinlich ist die Verbesserung? | Dirichlet-Posterior über die 2×2-Tabelle, `P(Δ > Schwelle)` |
| Hat das Modell gelernt oder auswendig gelernt? | n-Gramm- und AST-Überlappung der Antworten mit den Trainingszielen |
| Tragen drei Aufgaben das ganze Ergebnis? | Analyse der entscheidenden Items |
| Darf man dem Lehrerurteil glauben? | Cohens κ gegen die tatsächliche Programmausführung |

Daraus wird eine **geordnete Regelkaskade** mit Begründungscodes
(`src/.../algorithms/decision.py`). Erste zutreffende Regel gewinnt:
Integrität → Verschlechterung → Teststärke → Messstabilität → Memorisierung →
ACCEPT → REPEAT → ursachengetriebene Revision. Eine Runde kann nie akzeptiert
werden, weil eine spätere Regel die Zahlen mochte.

`INCONCLUSIVE` mit `UNDERPOWERED` ist ein **Ergebnis**, keine Lücke: wenn der
kleinste nachweisbare Effekt größer ist als die geforderte Verbesserung, dann
ist die Runde nicht ausgewertet, sondern nicht auswertbar.

### 2. Anpassung: der nächste Schritt folgt aus der Diagnose

* **Ursachenzuordnung** über die vier Klassen aus §11 (Daten, Training, Messung,
  Kapazität): gewichtete weiche Indikatoren auf vorregistrierten Schwellen,
  temperierter Softmax, und jede Klasse liefert ihre Evidenzliste mit. Liegen
  die beiden besten Ursachen zu dicht beieinander, lautet die Antwort
  `undetermined` — die Kaskade darf dann nicht raten.
* **Unterraumsuche**: die Ursache schaltet frei, welche Koordinaten sich
  bewegen dürfen. Ein Trainingsproblem wird nicht mit einer anderen
  Datensatzmischung beantwortet und ein Datenproblem nicht mit einer anderen
  Lernrate.
* **Bayes'sche Optimierung** über Datensatzgröße, Zusammensetzung,
  Schwierigkeit, Lernrate, Epochen, Rang und Alpha: Gaußprozess mit
  Matérn-5/2-Kern, Expected Improvement **multipliziert mit** der
  Wahrscheinlichkeit, dass die Retentionsbedingung hält. Ein zweiter GP
  modelliert diese Nebenbedingung.
* **Trust-Region** (TuRBO-Art): die Suche springt nicht nach einer glücklichen
  Runde durch den Raum und schrumpft nach Fehlschlägen auf den Titelverteidiger
  zusammen.
* **Thompson-Sampling** über die Lehrstrategien — kategorial, also gehört es in
  einen Banditen und nicht in den GP. Normal-Inverse-Gamma-Posterior, damit eine
  einzelne Beobachtung wirkt, ohne die Wahl zu dominieren.
* **Fähigkeitsmodell**: Rasch-Kalibrierung der Aufgabenbank, daraus die *Zone
  der nächsten Entwicklung* — der Schwierigkeitsbereich, in dem der Schüler
  gerade zwischen 25 und 55 Prozent löst. Das ist das Schwierigkeitsziel der
  nächsten Runde. „48 % richtig" gibt keine Anweisung; „Fähigkeit −0,3 Logits,
  lehrreich sind Aufgaben bei +0,4" schon.
* **Vor Runde 3** wird keine Surrogatoptimierung benutzt, sondern eine
  vorregistrierte, raumfüllende Leiter. Ein GP auf zwei Punkten ist schlechter
  als ein guter Prior.

### 3. Datenqualität: die Lehrer dürfen sich irren

Nichts, was ein Lehrermodell erzeugt, erreicht den Optimierer ungeprüft.

* Schema, Syntax, **Ausführung** der Zielantwort gegen ihren eigenen Selbsttest
* Near-Duplicate-Erkennung: MinHash-LSH, SimHash, kanonisierte AST-Fingerprints
  → **effektive Stichprobengröße** statt Beispielanzahl (48 Beispiele in 6
  Clustern lehren keine 48 Dinge)
* Kontaminationsprüfung gegen die geschützten Bestände mit vier Detektoren,
  darunter asymmetrische Containment-Prüfung für das kurze Beispiel, das
  wörtlich in einer langen Testaufgabe steckt
* **submodulare Auswahl** unter Quoten (Facility Location unter
  Partitionsmatroid, 1/2-Approximation) statt „die ersten N nehmen"
* deterministische Curriculum-Reihenfolge mit verschränkter Übung

### 4. Schutz vor Selbsttäuschung, mechanisch statt versprochen

* **`LeakGuard`** — eine Reißleine, keine Kennzahl. Jeder Prompt an ein
  Lehrermodell läuft durch eine n-Gramm-Prüfung gegen den verdeckten Bestand
  (bereinigt um alles, was die Lehrer sehen dürfen). Ein Treffer wirft eine
  Ausnahme, **bevor** die Anfrage den Prozess verlässt.
* **Vorregistrierung**: Schwellen, Seeds, Bestandsprüfsummen und der
  Ausgangscheckpoint werden vor Runde 1 gehasht. Jede Runde prüft nach; eine
  Abweichung setzt `PREREGISTRATION_MISMATCH` und macht die Runde ungültig.
* **Hashkette** über alle Artefakte (`manifest.jsonl`): jeder Eintrag enthält
  den Hash des vorigen. `python run.py verify runs/<id>` erkennt eine
  nachträglich geänderte oder gelöschte Runde als gebrochenes Glied.
* **Arm A** ist kein Formalismus, sondern liefert die **Rauschgrenze**: derselbe
  untrainierte Schüler, zweimal mit anderen Seeds gemessen. Bewegt sich der
  Wert dabei um 0,04, ist eine Schwelle von 0,05 bedeutungslos — und der Lauf
  sagt das, statt es zu überdecken.
* **Behauptungsmatrix**: automatisch aus den Zahlen erzeugt, nicht von Hand
  geschrieben. Jede Behauptung erhält den Status, den die Statistik trägt, und
  eine zulässige Formulierung. Was nicht gemessen wurde, steht als
  *Not claimed* mit Grund darin.
* Simulationsläufe sind nirgends mit echten Läufen verwechselbar.

---

## Aufgabenbestände

`python run.py init-datasets` erzeugt 230 ausführbare Aufgaben zur
Python-Fehlerkorrektur und **führt jede einzelne aus**: die Referenzlösung muss
alle ihre Tests erfüllen und die kaputte Version muss mindestens einen brechen.
Sonst bricht die Erzeugung ab. Die Erwartungswerte werden nicht von Hand
geschrieben, sondern aus der Referenz erzeugt — ein handgeschriebener Sollwert
wäre ein zweites Versteck für Fehler.

| Bestand | Aufgaben | Codeformen | Fehlerfamilien |
|---|---|---|---|
| Diagnose | 50 | `single`, `loop` | 16 Trainingsfamilien, Domänen 1–3 |
| Entwicklung | 40 | `single`, `loop` | dieselben, Domänen 4–6 |
| Verdeckt / Ziel | 60 | `single`, `loop` + Strukturvariante | dieselben, Domänen 7–9 |
| Verdeckt / Transfer | 40 | `dict`, `helper` | **plus 4 zurückgehaltene Familien** |
| Erhalt | 40 | allgemein | 14 allgemeine Python-Familien |

„Transfer" hat damit eine belastbare Bedeutung: Codeformen **und**
Fehlerkategorien, die in nichts vorkommen, was die Lehrer je sehen.

`check-pools` weist die Trennung nach. Geteilte *Struktur* zwischen Beständen
wird als Statistik ausgewiesen, nicht als Verletzung — sie ist es, die zwei
Aufgaben zur gleichen Fähigkeit macht. Für *Trainingsdaten* gegen den verdeckten
Bestand gilt das Gegenteil: dort ist AST-Gleichheit eine Kontamination.

---

## Lehrer-Gremium auf einer GPU

Der Plan nimmt zwei Lehrer auf Port 8080 und 8081 an. Auf einem echten Rechner
zerbricht diese Annahme, sobald einer davon Granite 4.1 30B Q4_K_M ist (17,5 GB)
— zwei davon liegen nicht gleichzeitig im VRAM, und der Schüler braucht auch
noch Platz zum Trainieren.

`src/.../panel/` misst das, statt es zu hoffen. Der Speicherplaner aus
`llama_autopilot.py` liest den GGUF-Header binär und rechnet die Belegung; die
Belegung des ersten Modells geht als `reserve_extra_mb` in die Planung des
zweiten. Daraus folgt der Modus:

* `concurrent` — beide dauerhaft geladen, getrennte Ports
* `sequential` — einer nach dem anderen auf einem Port; Modellwechsel werden
  gezählt und im Bericht ausgewiesen, weil sie in diesem Modus der Hauptkosten­
  faktor sind
* `external` — die Server laufen bereits (Autopilot-Oberfläche oder eigene
  PowerShell-Skripte); es wird nichts gestartet und nichts gestoppt

Dazu zwei Absicherungen: die **Modellidentität wird geprüft** (`/v1/models`),
denn zwei Gremiumsplätze auf demselben Server sind kein Zwei-Lehrer-Versuch,
sondern ein Modell im Selbstgespräch — der Preflight verweigert das. Und ein
**Ressourcen-Arbiter** serialisiert die Phasen: `train` stoppt vorher die
Lehrerserver, weil ein LoRA-Lauf, der bei Schritt 40 an OOM stirbt, jedes Mal
eine Stunde kostet.

Der Autopilot wird über **reine Funktionen** eingebunden (`read_model`,
`detect_hardware`, `build_plan`, `build_command`, `find_llama_server`,
`probe_binary`) und per Pfad geladen, nicht kopiert. Aktualisierungen dort
wirken hier. Seine Prozessverwaltung wird bewusst nicht mitbenutzt: sie ist auf
einen Server und eine Oberfläche ausgelegt, hier braucht es mehrere mit
eigenen Lebenszyklen und GPU-Pinning.

---

## Was auf diesem Rechner vorhanden ist

`python run.py discover-models "D:/trained_models"` beantwortet das direkt.
Gefunden wurden dort unter anderem:

* **Schüler (trainierbar, HF-Format):** `Qwen_Qwen2.5-0.5B-Instruct` (Empfehlung
  — 0,5 B, instruktionsgetunt, Qwen2-Architektur wird von PEFT gut unterstützt),
  `HuggingFaceTB_SmolLM2-360M`, `Llama-3.2-1B-Instruct`, `Qwen_Qwen3.5-2B`
* **Lehrer (GGUF):** `granite-4.1-30b.Q4_K_M.gguf` (17,5 GB)

Ein GGUF ist ein Inferenzformat. Als einzige Trainingsquelle ist es
ungeeignet — der Schüler braucht `config.json`, `safetensors` und Tokenizer.
`discover-models` sagt das explizit dazu.

---

## Ablauf einer Runde

```
1  Ausgangszustand laden (Adapter, Historie, Lernprofil)
2  Diagnose: Schüler bearbeitet den Diagnosebestand, Code wird ausgeführt
   → Fehlercluster, Priorisierung, Fähigkeitsschätzung, Zielschwierigkeit
3  Lehrer A analysiert  (Behauptungen ohne Evidenz werden verworfen)
4  Lehrer B widerspricht (Zustimmung ohne Einwand wird zurückgewiesen)
5  Entwurf des Mikrodatensatzes
6  Revision durch Lehrer A (jedes Votum muss beantwortet sein)
7  Technische Validierung   ← hier scheitert, was scheitern soll
8  Menschliche Freigabe     ← Plan §16, Vorgabe
9  Trainingsintervention
10 Wirkungsmessung: Ziel, Transfer, Erhalt, Trainingsanpassung, Wiederholungen
11 Entscheidung + Ursachenzuordnung + Vorschlag für die nächste Runde
12 Historie fortschreiben (append-only, gehasht)
```

Rollentausch findet **zwischen** den Runden statt, nicht innerhalb: Runde 1
A entwirft / B kritisiert, Runde 2 umgekehrt. So lässt sich später vergleichen,
welcher Lehrer in welcher Rolle bessere Datensätze erzeugt, bei sonst gleichen
Bedingungen.

---

## Kontrollarme

| Arm | Was | Wozu |
|---|---|---|
| A | kein Training, zweimal gemessen | Rauschgrenze. Zuerst laufen lassen. |
| B | ein Lehrer, Datensatz ungeprüft | isoliert den Beitrag der Kritik |
| C | zwei Lehrer: Entwurf, Kritik, Revision | die zu prüfende Hypothese |
| D | allgemeiner Datensatz gleicher Größe | trennt „zugeschnitten" von „irgendwelche Daten" |

Alle Arme starten von demselben Checkpoint, mit denselben Beständen, Seeds und
Trainingsparametern. Jeder Arm erhält eine frische Kopie des Schülerzustands.

---

## Aufbau

```
config/       experiment.yaml, teachers.yaml, student.yaml, training.yaml
protocols/    die fünf Rollenprompts (Diagnose, Curriculum, Kritik, Revision, Deutung)
schemas/      JSON-Schemata der Datenverträge
src/cooperative_distillation/
  algorithms/ stats, decision, attribution, proposal, gp, irt, clustering,
              dedup, contamination, selection, quality, fingerprint
  panel/      Gremiumsverwaltung, llama_autopilot-Brücke, Ressourcen-Arbiter
  providers/  OpenAI-kompatibel (nur urllib), Mock-Lehrer
  tasks/      Aufgabenmodell, Generator, Bestandstrennung
  student/    simuliert, llama-server, transformers+peft
  training/   simuliertes Surrogat, echtes LoRA/QLoRA
  evaluation/ Wiederholungsläufe, Item-Ergebnisse
  diagnosis/  Ausführung zuerst, Lehrerdeutung danach
  curriculum/ Kooperationsschleife mit Substanzprüfung
  dataset/    Validierung und Zusammenstellung
  controller/ Mikrozyklus und Arme
  history/    SQLite, Lernprofil
  report/     Rundenbericht, Dashboard, Behauptungsmatrix
  sandbox/    Codeausführung in eigenem Prozess
datasets/     die vier Bestände als JSONL
runs/         Artefakte, gehasht
tests/        Referenzwerttests der Algorithmen, Ende-zu-Ende-Zyklus
docs/         ALGORITHMEN.md, ENTSCHEIDUNGSLOGIK.md, GREMIUM.md,
              ABNAHMEKRITERIEN.md, SICHERHEIT.md
```

---

## Von hier nach v0.2.0

v0.1.0 trainiert nicht — aber der echte LoRA-Lauf ist gebaut, nicht fehlend
(`training/lora_peft.py`). Er ist eine Konfigurationszeile entfernt.
Vollständiger Ablaufplan in **`docs/ECHTES_TRAINING.md`**; die Kurzfassung:

```bash
pip install torch transformers peft accelerate

python run.py doctor                       # 1. grün bekommen
python run.py train-smoke --cpu            # 2. Trainingspfad in Minuten beweisen
python run.py run --arms A --experiment-id vorlauf-01
python run.py power runs/vorlauf-01        # 3. was ist überhaupt nachweisbar?
# dann: training.backend: transformers_peft, student.backend: transformers
python run.py run --arms C --rounds 1      # 4. eine echte Runde
python run.py run --arms A,B,C,D --rounds 5  # 5. Arme und Runden
```

Schritt 2 (`train-smoke`) ist das Abnahmekriterium von Phase 4 in einem Befehl:
acht Beispiele, eine Epoche, Adapter schreiben, anhängen, eine Antwort erzeugen,
abhängen. Das Modell muss dabei nicht besser werden.

Schritt 3 ist der wichtigste. Arm A trainiert nichts und liefert die
Rauschgrenze; `power` rechnet daraus, welchen Effekt diese Bestände zeigen
können. Beim Simulationslauf lautet die Antwort: mit 60 verdeckten Zielaufgaben
liegt der kleinste nachweisbare Effekt bei etwa 14 Prozentpunkten, die
Planschwelle bei 5. Erst Wiederholungen erhöhen oder Bestände vergrößern — die
Schwelle zu senken, nachdem die Zahlen da sind, verhindert der
Vorregistrierungs-Hash.

---

## Grenzen, ausdrücklich

* Die Sandbox ist **kein Sicherheitssandkasten**. Eigener Prozess, Zeitlimit,
  bereinigte Umgebung, POSIX-Ressourcengrenzen — aber der ausgeführte Code
  kommt von einem Modell. In einem Container oder einer eigenen VM laufen
  lassen.
* Das simulierte Trainings-Backend ist eine Testwelt für die Algorithmen, keine
  Vorhersage über ein Modell.
* Ein einzelner Armvergleich ist kein Ergebnis. §19 verlangt Wiederholung;
  die Behauptungsmatrix weigert sich, ohne Wiederholung Stabilität zu behaupten.
* Ein negatives Resultat wäre wertvoll und wird nicht entfernt.
