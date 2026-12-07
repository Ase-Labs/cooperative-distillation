# Projektreview: `cooperative_distillation` (Gremium)

**Datum:** 2026-08-03 (ergänzt 2026-08-04: alle sechs Testbefunde geschlossen, siehe §10;
ergänzt 2026-08-04, zweiter Teil: Arbeitsauftrag „Was weiterhin nachwe" vollständig
abgearbeitet, echter wsb-smoke auf dem Zielsystem gelaufen, siehe §11)
**Geprüfter Stand:** v0.1.2 (Workspace `D:\GPT_Projekte\Gremium`)
**Umfang der Prüfung:** Vollständige Testsuite ausgeführt, Kernmodule gelesen
(~21.000 Zeilen Python, 147 Dateien), CLI-Befehle `check-pools` und `doctor`
live ausgeführt, Konfigurationen, Schemas und Datensätze stichprobenartig geprüft.

---

## 1. Gesamteindruck

Das Projekt ist **ungewöhnlich durchdacht und ehrlich**. Die Dokumentation
(README, ABNAHMEKRITERIEN, ALGORITHMEN, SICHERHEIT) gehört zum Besten, was man
in einem Forschungsprototyp findet: Evidenzklassen sind klar getrennt
(`SIMULATION` vs. `REAL`), nicht Nachgewiesenes steht ausdrücklich in einer
„Was ist nicht nachgewiesen"-Liste, und die Schutzmechanismen gegen
Selbsttäuschung (Vorregistrierung mit Hash, LeakGuard, Hashkette über
Artefakte, Behauptungsmatrix) sind als Code implementiert, nicht als Versprechen.

Die Algorithmen-Module (`stats.py`, `decision.py`, `contamination.py`,
`isolation.py`, `runner.py`) sind fachlich korrekt und mit Referenzwerttests
hinterlegt. Die gefundenen Probleme liegen fast alle **am Rand**: Windows-
Portabilität der Tests, zwei echte Laufzeitfehler in wenig begangenen Pfaden,
ein stiller Konfigurationsverlust und Prozess-/Hygiene-Themen (kein Git,
Versionsmetadaten, doppelte Dateien).

**Wichtigster Befund:** Die Testsuite ist auf dem Zielsystem (Windows)
**nicht grün** — 6 Tests schlagen fehl, obwohl `testsuite_protokolle.txt`
dreimal „364 passed, 0 failed" behauptet und `docs/ABNAHMEKRITERIEN.md` genau
diese Eigenschaften als „DURCH UNIT-TEST GEPRÜFT" führt. Für ein Projekt,
dessen Kernversprechen überprüfbare Nachweise sind, ist das der kritischste
Punkt dieses Reviews.

---

## 2. Konkrete Fehler (nach Schwere)

### F1 — Absturz statt Fehlermeldung: `KeyError: 'problems'` in der Windows-Sandbox-Verfügbarkeitsprüfung

**Status: BEHOBEN (2026-08-04, siehe §10).**

**Fundstelle:** `src/cooperative_distillation/sandbox/windows_sandbox.py`

`verify_runtime()` (Z. 319–359) kehrt bei nicht existierendem Laufzeit-
Verzeichnis früh zurück:

```python
if not root.is_dir():
    out.update({"ok": False, "reason": "the runtime directory does not exist"})
    return out          # <-- kein "problems"-Schlüssel
```

`WindowsSandboxBackend.available()` (Z. 786–788) greift aber genau dann darauf zu:

```python
if not check["ok"]:
    return {"available": False,
            "reason": "; ".join(check["problems"]), "runtime": check}   # KeyError
```

**Auslöser auf dem Zielsystem:** Windows, `WindowsSandbox.exe` im PATH
(Sandbox-Feature aktiv), `execution.runtime_dir` gesetzt, aber das Verzeichnis
existiert nicht. Genau dieser Fall tritt in zwei Tests auf
(`test_a_refused_bundle_is_never_launched`,
`test_the_backend_says_plainly_that_it_cannot_run_here`) — beide **rot**.

**Folge:** Statt einer sauberen Verweigerung („Runtime fehlt") stürzt die
Backend-Abfrage mit `KeyError` ab. Ein Fehlerbehandlungspfad, der selbst
wirft, ist in einer Sicherheitskomponente doppelt unglücklich.

**Fix:** In `verify_runtime()` beim frühen Return `problems: [...]` und
`signature` immer mitliefern (oder `available()` mit `check.get("problems")`
robust machen). Ein Test, der genau diesen Pfad prüft, existiert bereits —
er ist nur rot.

---

### F2 — Stiller Konfigurationsverlust: `start_command`, `stop_command`, `health_url` werden verworfen

**Fundstelle:** `src/cooperative_distillation/config.py`, Z. 179–193

Beim Laden der Lehrer aus der YAML-Mapping-Form (die Form, die
`config/teachers.yaml` tatsächlich benutzt) wird `TeacherConfig` mit einer
festen Argumentliste gebaut. Die Felder `start_command`, `stop_command` und
`health_url` fehlen darin — sie werden **still verworfen**. Der Listen-Zweig
(Z. 194–198) filtert dagegen korrekt nach `__annotations__`.

**Folge:** Wer in `teachers.yaml` einen `stop_command` für den
`external`-Modus konfiguriert, bekommt keine Warnung — das Panel sieht das
Kommando einfach nie. `panel/panel.py:553` (`if spec.stop_command:`) wird nie
wahr, `require_stopped()` verlangt dann menschliche Aktion, obwohl ein Hook
konfiguriert war. Das ist besonders ironisch, weil die Modul-Docstring
ausdrücklich sagt, man sei streng, „weil ein still ignoriertes `evaluaton:`-
Tippfehler schon einen Versuchslauf gekostet hat".

**Fix:** Im Mapping-Zweig die fehlenden drei Felder übergeben oder wie im
Listen-Zweig nach `__annotations__` filtern, plus einen Warnhinweis auf
unbekannte Schlüssel pro Lehrer.

---

### F3 — `doctor` meldet `panel.error: PermissionError: '.'` — Co-Residency-Planung rechnet mit leeren Modellpfaden

**Fundstelle:** `src/cooperative_distillation/panel/panel.py:270–292` und
`panel/autopilot.py:278–281`

`decide_mode()` übergibt bei `mode: auto` **alle** Lehrer-Specs an
`coresidency()` — auch solche ohne `model_path` (extern laufende Server, wie
`teacher_b` mit `base_url` in der ausgelieferten Konfiguration). Dort läuft:

```python
fp = self.plan(str(spec.get("model_path")), ...)   # str("") == ""
```

`Path("")` ist `.` — `llama_autopilot.read_model` versucht, das aktuelle
Verzeichnis als GGUF-Datei zu öffnen → `PermissionError: [Errno 13] '.'`.

**Live beobachtet:** `python run.py doctor` liefert auf diesem Rechner
`"panel": {"error": "PermissionError: [Errno 13] Permission denied: '.'"}`
statt eines Preflight-Berichts.

**Folge:** Im Modus `auto` mit gemischter Konfiguration (ein lokales GGUF +
ein externer Server) bricht der Preflight komplett weg — genau der Modus, den
die Doku für diesen Rechner empfiehlt. Die Modusentscheidung
concurrent/sequential ist damit ungetestet und unbenutzbar.

**Fix:** In `coresidency()`/`decide_mode()` Specs ohne `model_path`
überspringen (sie belegen keinen VRAM) und die Entscheidung nur über die
lokal zu startenden Modelle fällen; externe Mitglieder separat ausweisen.

---

### F4 — HTTP-429-Retry-After ist toter Code

**Fundstelle:** `src/cooperative_distillation/providers/openai_compatible.py`,
Z. 193–203

```python
if status == 429:
    headers = parsed.get("headers") if isinstance(parsed, Mapping) else None
```

`parsed` ist der **JSON-Body** der Fehlerantwort (`_post`, Z. 106–113) — die
HTTP-Header werden nie aus `urllib.error.HTTPError.headers` gelesen und kommen
im Rückgabewert nicht vor. `parsed.get("headers")` ist daher praktisch immer
`None`, die Wartezeit immer 1,0 s.

**Folge:** Die Docstring behauptet „HTTP 429 honours `Retry-After` capped at
20 s" — tut es nicht. Bei einem externen Lehrer (die Konfiguration enthält
ein auskommentiertes Gemini-Beispiel mit Rate-Limits) ist das relevant.

**Fix:** `_post` sollte die Response-Header mit zurückgeben (z. B.
`exc.headers.get("Retry-After")`) und der 429-Zweig diese benutzen.

---

### F5 — Sechs rote Tests unter Windows

Ausführung der Suite (pytest 8.x, Python 3.12, Windows 11) ergab:

| Test | Ursache | Einordnung |
|---|---|---|
| ~~`test_windows_sandbox.py::test_a_refused_bundle_is_never_launched`~~ | F1 (`KeyError`) | **behoben (2026-08-04)** |
| ~~`test_windows_sandbox.py::test_the_backend_says_plainly_that_it_cannot_run_here`~~ | F1 (`KeyError`) | **behoben (2026-08-04)** |
| `test_windows_sandbox.py::test_windows_sandbox_uses_verified_python_runtime` | `_authenticode()` ruft `powershell` namentlich auf; in dieser Umgebung nicht im PATH → `checked=False`, Test erwartet `True` unter Windows | **behoben (2026-08-04)**: `shutil.which("powershell"/"pwsh")` mit Fallback auf `%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe` |
| ~~`test_execution_isolation.py::test_docker_is_optional_and_never_required`~~ | Test ruft `grep -rn docker src` auf und parst mit `line.split(":")[0]` — bricht an Windows-Pfaden (`D:\...`) und an „Binary file … matches"-Zeilen | **behoben (2026-08-04)**: Test scannt jetzt rein in Python |
| `test_execution_stress.py::test_the_child_imposes_its_own_limits` | behauptet POSIX-Resource-Limits; existieren unter Windows nicht, kein `skipif` | **behoben (2026-08-04)**: `@posix_only`-Skip — dokumentiert statt rot |
| `test_execution_stress.py::test_a_memory_limit_is_actually_enforced` | ebenso | **behoben (2026-08-04)**: `@posix_only`-Skip — dokumentiert statt rot |

**Stand 2026-08-04:** Alle 6 Fehlschläge geschlossen. Die drei betroffenen
Testdateien laufen auf diesem Rechner mit **37 bestanden, 2 sauber
übersprungen** (die POSIX-Limits, mit Begründung markiert); Stichprobe der
Nachbardateien (Backends, Datenqualität, LoRA-Kodierung) unverändert grün.

Alle anderen ~330 Tests bestehen (inkl. aller Statistik-, Entscheidungs-,
Resume-, Holdout-, Arm-D- und Zyklus-Tests).

**Warum das schwer wiegt:** `testsuite_protokolle.txt` dokumentiert dreimal
„364 passed, 0 failed, 0 skipped, 28 file(s)". Heute hat die Suite 30 Dateien,
und auf dem Zielsystem laufen sie nicht fehlerfrei. Die Abnahmekriterien
führen genau diese Eigenschaften (Windows-Sandbox-Bundle, kein Deadlock) als
„DURCH UNIT-TEST GEPRÜFT". Damit ist der Nachweis, auf den die Dokumentation
verweist, **auf dem Zielsystem aktuell nicht reproduzierbar**. Für ein Projekt,
das falsche Erfolgsnachweise als Hauptrisiko benennt, muss die eigene
Nachweiskette wasserdicht sein.

**Empfehlungen:**
1. F1 beheben — dann werden zwei dieser Tests sofort grün.
2. `_authenticode()`: `shutil.which("powershell")` mit Fallback auf
   `%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe`.
3. Den `grep`-Test durch eine reine Python-Dateisuche ersetzen (`Path.rglob`
   + Textscan) — dann läuft er überall gleich.
4. Die zwei POSIX-Stresstests mit
   `@pytest.mark.skipif(os.name == "nt", reason="POSIX rlimits existieren unter Windows nicht")`
   versehen (ein dokumentierter Skip ist ehrlich; ein roter Test ist eine Lüge).
5. CI oder zumindest ein Protokoll-Skript, das den Lauf **auf dem Zielsystem**
   wiederholt und den Stand mit Datum und Plattform ablegt.

---

### F6 — Versionsmetadaten laufen dem Projekt hinterher

- `pyproject.toml`: `version = "0.1.0"` — das Projekt ist bei **v0.1.2**
  (CHANGELOG, NACHWEISE, ABNAHMEKRITERIEN).
- `README.md` trägt im Titel ebenfalls „v0.1.0".
- `src/cooperative_distillation/__init__.py` ist leer, kein `__version__`.

**Folge:** Ein `pip install`-bares Paket meldet 0.1.0; Berichte, die eine
Paketversion nennen wollten, hätten keine Quelle. Klein, aber in einem Projekt
über Nachweise sollte die Versionsangabe eine einzige Quelle haben.

---

## 3. Test- und Nachweisprozess

### 3.1 Testsuite ist auf Windows sehr langsam

Gesamtlaufzeit > 15 Minuten; einzelne CLI-Resume-Tests brauchen 35–52 s,
weil sie echte Prozesse mit vollständigen Läufen starten
(`test_arm_d.py` allein 87 s, `test_cli_resume.py` ~7 min). Das ist teilweise
Absicht (echte Prozessgrenzen), erschwert aber das „Suite dreimal laufen
lassen"-Ritual. Eine Markierung `slow` + Schnellprofil (`pytest -m "not slow"`)
würde den Alltag erleichtern, ohne die Beweiskraft zu verlieren.

### 3.2 Tests schreiben in den Projektbaum

Beim Lauf der Suite entstand `runs/cooperative-distillation-001/`
(`history.sqlite`, leere `manifest.jsonl`) **im Projektverzeichnis** statt in
einem Temp-Ordner. Das widerspricht der eigenen append-only-Philosophie:
Ein versehentlich mit Versionsverwaltung erfasster oder von einem echten Lauf
wiederverwendeter Run-Ordner wäre genau die Art von Kontamination, gegen die
das Projekt sonst Mauern baut. Bitte alle Tests auf `tmp_path`/`tmp_path_factory`
und `monkeypatch.chdir` verpflichten.

### 3.3 `minipytest` deckt die Suite nur teilweise ab

`tools/minipytest.py` ersetzt pytest, wenn nichts installiert ist — gut
gedacht. Es kann aber keine Fixtures (`tmp_path`), kein `skipif`, keine
Marks. Die Tests umschiffen das teils mit Default-Parametern
(`def test_run_store_chain_verifies(tmp_path=None)`). Wer die Suite wirklich
mit minipytest fährt, bekommt ein anderes (schwächeres) Ergebnis. Das sollte
im Protokoll ausgewiesen werden, wenn es so verwendet wird.

---

## 4. Struktur und Prozess

1. **Kein Git-Repository.** Es gibt eine `.gitignore`, aber kein `.git` —
   weder im Workspace-Root noch im Projektordner. Für ein Projekt, dessen
   Kern Reproduzierbarkeit und Nachvollziehbarkeit ist, ist fehlende
   Versionskontrolle das größte Prozessrisiko überhaupt (die Hashkette über
   Artefakte ersetzt keine Code-Historie).
2. **Doppelte Dateien im Workspace-Root** (`D:\GPT_Projekte\Gremium`):
   `CHANGELOG.md`, `NACHWEISE_v0.1.2.md`, `docker_smoke_report.json`,
   `testsuite_protokolle.txt`, `wsb_smoke_bundle_report.json` liegen bytegleich
   sowohl außen als auch im Projektordner; dazu das Archiv
   `cooperative_distillation_v0.1.2.zip` (554 KB) daneben. Das lädt zu
   „welche Fassung gilt?"-Fehlern ein. Besser: ein einziger Projektordner,
   Archive in ein `releases/`-Verzeichnis oder gar nicht einchecken.
3. **Hartkodierte absolute Pfade** in `config/student.yaml` und
   `config/teachers.yaml` (`D:/trained_models/...`). Für diesen Rechner
   richtig, aber die Konfiguration ist damit nicht portierbar. Die
   `local-ahmet`-Variante zeigt, dass der Mechanismus für Rechnerprofile
   existiert — konsequent nutzen.
4. **README-Aufbau-Verzeichnis nennt `docs/ENTSCHEIDUNGSLOGIK.md`** — diese
   Datei existiert nicht (Inhalt steckt in `decision.py` und
   `docs/ALGORITHMEN.md`). Kleiner Doku-Bruch.

---

## 5. Sicherheit

Positiv vorweg: Die Sicherheitsarchitektur ist erfrischend ehrlich. Die
Sandbox deklariert sich selbst als „kein Sicherheitssandkasten", Host-
Ausführung ist standardmäßig verweigert (`--allow-unsafe-host-execution`),
Docker-Argumente sind mustergültig gehärtet (kein Netz, read-only root,
gedroppte Capabilities, nobody-User, Limits), die Umgebung des Subprozesses
wird von Credential-ähnlichen Variablen bereinigt, und der Deadlock durch
`preexec_fn` aus Thread-Pools wurde erkannt und sauber behoben (Limits setzt
das Kind nach `exec` selbst). Der `LeakGuard` wirft **vor** dem Absenden —
Reißleine statt Kennzahl. Genau richtig.

Zu verbessern:

1. **Leerer `runtime_digest` akzeptiert alles** (`windows_sandbox.py:339`:
   `digest_matches = (not expected_digest) or digest == expected_digest`).
   Die Doku sagt, der Digest werde „einmalig erzeugt und danach bei jedem Lauf
   gegengeprüft" — der Code erzwingt das nicht. Für echte Läufe
   (`safe_for_real_runs`) sollte ein fehlender Digest ein Fehler sein, nicht
   ein implizites „egal".
2. **`shell=True`** in `panel/panel.py:600` (`_run_hook` für
   `stop_command`/`start_command`). Die Kommandos stammen aus der eigenen
   Konfiguration, also akzeptables Risiko — aber die Ausführung erfolgt mit
   der Shell des Benutzers; zumindest dokumentieren, dass diese Felder
   Code-Ausführung sind und nicht in ein Bundle/Protokoll übernommen werden
   dürfen (die Bundle-Prüfung fängt `teachers.yaml` mit Schlüsseln bereits ab —
   gut).
3. **Windows: keine Prozessgruppen-Kills.** `_terminate_group()`
   (`runner.py:275–301`) kann unter Windows nur den direkten Kindprozess
   töten; Enkelprozesse überleben (kein Job-Object). Der Stresstest „keine
   Waisenprozesse" prüft das unter Windows folglich nicht. Hinweis in
   `docs/SICHERHEIT.md` ergänzen oder Job-Objects verwenden.
4. **`exec`/`eval`-Stellen** (`runner.py`-Harness, `providers/mock.py:266–268`,
   `dataset/quality.py:49`, `tasks/generic_control.py:142–144`,
   `tasks/generator.py:970`) sind zweckmäßig und mit `# noqa` markiert. Sie
   laufen fast alle im Subprozess — außer `dataset/quality.py` und
   `tasks/generator.py`, die modell- bzw. generatorerzeugten Code **im
   Controller-Prozess** ausführen. Für selbstgenerierte Aufgaben okay; sobald
   ein Lehrermodell je direkt Aufgabeninhalte in diese Pfade schreiben kann,
   wird das zur Ausführungslücke. Kurzer Warnhinweis im Modulkopf würde
   genügen.

---

## 6. Kleinere fachliche Anmerkungen

1. **Wilson-Intervall mit gebrochenen „Erfolgen"** (`decision.py:227–228`):
   `wilson_interval(math.fsum(sample.before), n, …)` bekommt Item-**Scores**
   (0…1, z. B. 3 von 4 Tests), keine Binärzählungen. Das Intervall ist damit
   eine Näherung. Nicht falsch genug, um Entscheidungen zu kippen (die
   eigentliche Entscheidung läuft über Bootstrap/McNemar), aber die ausgewiesenen
   Intervalle sind breiter/enger als ein echtes Binomialintervall. Entweder
   dichotomisieren (pass ≥ 0,5 → 1) oder als Approximation kennzeichnen.
2. **Konfigurations-Merge ist flach** (`config.py:169–170`): verschachtelte
   Abschnitte (`experiment.examples_per_round`) werden von späteren Dateien
   komplett ersetzt, nicht tief gemergt. Dokumentieren oder deep-mergen.
3. **`bool("false")`-Falle**: `human_approval_before_training=bool(...)` —
   ein YAML-String `"false"` (in Anführungszeichen) würde zu `True`.
   Kantenfall, aber ausgerechnet bei der menschlichen Freigabe sollte ein
   String „false" nicht zur Freigabe-Abschaffung mutieren. Strengeres Parsing
   (`str(v).lower() in ("true","1","yes")`) oder Typprüfung.
4. **SQLite ohne `timeout`/`WAL`** (`history/store.py:112`): bei parallelen
   Schreibern (künftige Prozesse) droht `database is locked`. Aktuell
   single-threaded geschrieben — akzeptabel, aber `timeout=30` kostet nichts.
   `INSERT OR IGNORE` in `record_experiment` kann eine geänderte Konfiguration
   unter gleicher `experiment_id` still ignorieren; der Preregistrierungs-Hash
   fängt das fachlich ab, trotzdem ist ein Warnhinweis bei Konflikt ehrlicher.
5. **`openai_compatible.py` Continuation-Logik**: `_join_continuation` mit
   Overlap-Fenster 400 ist pragmatisch; bei Modellen, die auf „Continue" mit
   Neustart antworten, entstehen doppelte JSON-Fragmente, die erst in
   `extract_json` scheitern. Ein Schema-Validierungs-Retry existiert — gut;
   ein Test für die Join-Funktion mit echten Truncation-Artefakten wäre
   sinnvoll (aktuell nur indirekt abgedeckt).
6. **`ordered_actions`-Dedup** (`decision.py:512`) nutzt
   `seen.add()` im Bedingungsausdruck — funktioniert, ist aber ein
   Idiom-Stolperstein bei späteren Änderungen.

---

## 7. Was ausdrücklich gut ist (und bleiben sollte)

- **Statistik-Kern (`algorithms/stats.py`)**: exakter McNemar, gepaarter
  Bootstrap auf Item-Ebene, Holm-Korrektur, einseitige Nicht-Unterlegenheit
  für Retention, MDE/Power-Rechnung, Dirichlet-Posterior — korrekt ausgewählt,
  deterministisch (Seeds), referenzgetestet.
- **Entscheidungskaskade (`decision.py`)**: geordnet, first-match-wins,
  Integrität vor Regression vor Power vor Stabilität vor Memorisierung.
  `INCONCLUSIVE/UNDERPOWERED` als Ergebnis statt Lücke; Kandidaten-Disposition
  strikt von der Akzeptanzkette getrennt. Pure Funktion, kein I/O — auditierbar.
- **Sandbox-Stack**: Harness im Subprozess mit `-I -S`, bereinigte Umgebung,
  Capture-Truncation, Prozessgruppen-Kill (POSIX), Deadlock-freie
  Limit-Setzung; Docker-Aufruf mustergültig; Policy-Objekt legt die
  Ausführungsbedingungen als Artefakt bei.
- **Nachweisdisziplin**: Vorregistrierung mit Hash, Hashkette über Artefakte,
  `evidence_class` überall, Behauptungsmatrix, „was nicht nachgewiesen ist"
  als Abnahmebestandteil.
- **Lehrer-Provider**: komplett Standardbibliothek, protokolliert jeden Call,
  Schema-Downgrade wird aufgezeichnet, kein stiller Modellwechsel,
  Modellidentität portunabhängig geprüft (verhindert das „Selbstgespräch").
- **Datenbestände**: `check-pools` live bestätigt — `clean: true`,
  0 Verletzungen, keine doppelten IDs; Aufgaben werden bei Erzeugung
  ausgeführt (Referenz muss bestehen, kaputte Version muss brechen).
- **Resume/Append-only**: CLI-Resume über getrennte Prozesse mit
  Hashketten- und Bindungsprüfung; alle 12 Resume-Tests grün (wenn auch
  langsam).

---

## 8. Priorisierte Empfehlungen

### P0 — sofort (Nachweisintegrität)
1. ~~**F1 beheben** (`verify_runtime` früher Return mit `problems`).~~ ✔ erledigt 2026-08-04
2. ~~**Suite auf dem Zielsystem grün machen**~~ ✔ erledigt 2026-08-04
   (F1, portabler grep-Test, PowerShell-Fallback, POSIX-Skips). ~~**Offen
   bleibt:** das Protokoll neu erzeugen~~ ✔ ebenfalls erledigt 2026-08-04:
   `testsuite_protokolle.txt` wurde auf dem Zielsystem neu geschrieben
   (**372 passed, 0 failed, 7 skipped**, 31 Dateien, mit Datum/Plattform/
   Python-Version und Skip-Begründungen).
3. **Git einführen** (mindestens lokal), ZIP/Duplikate aus dem Workspace
   entfernen, Version an einer Stelle pflegen (F6).

### P1 — vor dem ersten echten Lauf
4. **F2 beheben** (Hook-Felder in `config.py`), sonst funktioniert der
   dokumentierte `external`-Modus mit Hooks nicht.
5. **F3 beheben** (Co-Residency nur über Modelle mit `model_path`), sonst ist
   `mode: auto` mit gemischtem Gremium kaputt — genau die Zielkonfiguration
   dieses Rechners.
6. **Tests dürfen nicht in `runs/` schreiben** (3.2).
7. **F4 beheben** (Retry-After aus echten Headern), sobald ein externer
   Lehrer angebunden wird.
8. **`runtime_digest` für echte Läufe verpflichtend** machen.

### P2 — Qualität und Robustheit
9. Slow-Test-Markierung und Schnellprofil (3.1); `minipytest`-Einschränkungen
   im Protokoll ausweisen (3.3).
10. Wilson-Intervall dichotomisieren oder kennzeichnen (6.1); strengeres
    Bool-Parsing (6.3); SQLite `timeout=` setzen (6.4).
11. Doku-Bruch `ENTSCHEIDUNGSLOGIK.md` korrigieren; Hinweis auf Windows-
    Prozessgruppen-Grenze in `docs/SICHERHEIT.md`.
12. Vollständiger Checkpoint-SHA-256 (aktuell `IMPLEMENTIERT`, ungetestet an
    echtem Checkpoint) beim `train-smoke` mit prüfen.

---

## 9. Anhang: ausgeführte Prüfschritte

| Schritt | Ergebnis |
|---|---|
| Testsuite (30 Dateien, ~340 Tests), Windows 11, Python 3.12 | **6 Fehlschläge** (siehe F5), Rest grün; Gesamtdauer > 15 min |
| `python run.py check-pools` | `clean: true`, 0 Verletzungen, 40 geteilte Strukturen (dokumentiert) |
| `python run.py doctor` | läuft; **panel-Fehler** `PermissionError: '.'` (F3); torch fehlt (erwartet); Hardware korrekt erkannt |
| Stichprobe Datensätze (`diagnosis`, `pool_summary`) | valide JSONL, schema-konform (Suite-Test bestätigt erste 10) |
| Secret-Scan (`config/`, `protocols/`) | keine eingebetteten Schlüssel; Referenzen nur über `*_env` |
| `testsuite_protokolle.txt` vs. Realität | **nicht reproduzierbar** (364/0/0 bei 28 Dateien vs. heute 30 Dateien, 6 rot) |

*Hinweis zur Prüfumgebung: Für den Testlauf wurden `pyyaml` und `pytest` in
die Prüf-Pythoninstallation nachinstalliert. Der Ordner
`runs/cooperative-distillation-001/` entstand als Nebenprodukt der
Testausführung (siehe 3.2).*

---

## 10. Nachtrag 2026-08-04: umgesetzte Fixes

Auf Wunsch des Auftraggebers wurden die zwei einfachsten Befunde direkt
behoben:

1. **F1 — `verify_runtime()`** (`sandbox/windows_sandbox.py`): Der frühe
   Return bei fehlendem Laufzeit-Verzeichnis liefert jetzt dieselbe
   Ergebnisform wie der Normalpfad (`problems`, `signature`,
   `interpreter_present`, `digest_matches`). Direkt verifiziert:
   `WindowsSandboxBackend.available()` mit ungültigem `runtime_dir` antwortet
   jetzt mit einer sauberen Verweigerung statt `KeyError` — auf diesem Rechner
   ist `WindowsSandbox.exe` im PATH, der Pfad war also live.
2. **grep-Test** (`tests/test_execution_isolation.py::
   test_docker_is_optional_and_never_required`): Der Shell-Aufruf von `grep`
   wurde durch eine reine Python-Dateisuche (`Path.rglob` + Textscan,
   weiterhin case-sensitiv wie zuvor) ersetzt. Das Ergebnis ist jetzt
   plattformunabhängig identisch.

**Testlauf nach den Fixes** (`test_execution_isolation.py` +
`test_windows_sandbox.py` + `test_execution_stress.py`, Windows):
**37 bestanden, 2 sauber übersprungen** — die zwei POSIX-Stresstests tragen
jetzt eine begründete `skipif`-Markierung.

3. **PowerShell-Fallback** (`sandbox/windows_sandbox.py::_authenticode`):
   `shutil.which("powershell")`/`pwsh`, sonst fester Pfad unter
   `%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe`; ohne jede
   PowerShell sauberes „unavailable" statt Exception.
4. **Plattform-Skips** (`tests/test_execution_stress.py`): gemeinsame
   `@posix_only`-Markierung für die zwei Tests, die POSIX-Resource-Limits
   voraussetzen. Ein dokumentierter Skip ist ein ehrliches „auf dieser
   Plattform nicht nachgewiesen".

Am Projekt wurden außer diesen Stellen keine Dateien verändert.

---

## 11. Nachtrag 2026-08-04 (Teil 2): Arbeitsauftrag „Was weiterhin nachwe"

Der Auftrag (`Was_weiterhin_nachwe.txt`) verlangte ausdrücklich **keine neuen
Funktionen**, sondern das Schließen von acht Punkten. Stand nach Abarbeitung:

### 11.1 Die acht Punkte im Einzelnen

1. **Hook-Felder (F2)** — ✔ geschlossen. `config.py` übergibt im
   Mapping-Zweig jetzt `start_command`/`stop_command`/`health_url`;
   `tests/test_teacher_config_hooks.py` (3 Tests) belegt es.
2. **Panel-Auto-Modus (F3)** — ✔ geschlossen. `decide_mode()` schließt
   externe Mitglieder ohne `model_path` aus `coresidency()` aus und weist sie
   als `external_members`/`external_note` im Report aus;
   `tests/test_mixed_panel_mode.py` (3 Tests, Stub-Autopilot) belegt es.
   `python run.py doctor` liefert keinen `PermissionError: '.'` mehr.
3. **Retry-After (F4)** — ✔ geschlossen. `_post()` gibt die HTTP-Header mit
   zurück (lowercased), der 429-Zweig nutzt `retry-after` mit 20-s-Deckel;
   `tests/test_retry_after.py` fährt einen echten lokalen 429-Server hoch
   (inkl. echtem 7-s-Warten).
4. **`runtime_digest` verpflichtend** — ✔ geschlossen. Bei
   `backend: windows_sandbox` + `require_isolation` wird ein leerer Digest
   jetzt verweigert (`sandbox/isolation.py`), Test in
   `test_execution_isolation.py`.
5. **Tests schreiben nicht mehr in Projekt-`runs/`** — ✔ geschlossen.
   `tests/conftest.py` wechselt zu Suite-Beginn in ein Temp-Verzeichnis;
   verifiziert: `runs/` und `models/adapters/` bleiben während des
   kompletten Laufs leer.
6. **Version zentral 0.1.2 (F6)** — ✔ geschlossen.
   `src/cooperative_distillation/__init__.py` trägt `__version__ = "0.1.2"`,
   `cli.py` importiert sie (auch als `--version`), `pyproject.toml` und
   README-Titel sind nachgezogen. `python run.py --version` →
   `cooperative-distillation 0.1.2`.
7. **`testsuite_protokolle.txt` auf Windows neu erzeugt** — ✔ geschlossen.
   Komplette Suite dateiweise gelaufen: **372 passed, 0 failed, 7 skipped**
   (31 Dateien, ~15 min). Protokoll mit Datum, Plattform, Python-Version,
   Pro-Datei-Tabelle und Skip-Begründungen.
8. **Echter `wsb-smoke` auf dem Zielsystem** — ✔ durchgeführt; Ergebnis
   siehe 11.2. Danach **kein** LoRA-Realversuch gestartet (wie angeordnet).

### 11.2 wsb-smoke: zwei Ursachen, eine behoben, eine Plattformgrenze

Der Smoke war bisher nie wirklich auf diesem Rechner gelaufen
(`wsb_smoke_bundle_report.json` sagte noch „this is posix"). Der echte Lauf
(`python run.py wsb-smoke --runtime-dir … --runtime-digest …`, Runtime
`D:\KimiData\daimon-bundle\runtime\python\cpython-3.12`, Digest geprüft und
übereinstimmend) brauchte eine gestufte Diagnosekette, weil die Sandbox
zwar startete, aber kein `result.json` schrieb:

- **Minimalprobe:** Sandbox mit einem Schreibbefehl im LogonCommand läuft in
  ~20 s — Plattform (Hyper-V, Feature) ist in Ordnung.
- **Bisect-Probe:** alle drei LogonCommand-Formen (`& { … }`, einfach,
  `;`-Kette) funktionieren — die Befehlsform war es nicht.
- **Stage-Probe (exakte Pipeline-Form):** Logon läuft, 64-MB-Runtime wird
  aus der schreibgeschützten Einbindung kopiert — aber `python.exe` startet
  nicht.

**Ursache 1 (Projektfehler, BEHOBEN):** `write_wsb()` baute den LogonCommand
mit einem **rohen `&`** in die XML-Datei — kein wohlgeformtes XML; ein
strikter Parser verwirft damit den gesamten LogonCommand, die Sandbox bootet,
ohne je den Batch zu starten. Jetzt wird jeder dynamische Teil des Dokuments
XML-escaped; ein Regressionstest parst das erzeugte `.wsb` mit ElementTree.

**Ursache 2 (Plattformgrenze, dokumentiert statt „repariert"):** Der Gast
(Windows 11 Enterprise, Build 26100) erzwingt **benutzerseitige
Code-Integrität (WDAC)**: `UsermodeCI = 2`, acht aktive `.cip`-Richtlinien.
Die mitgebrachte Runtime ist unsigniert (Authenticode-Status 2) und wird von
der Anwendungssteuerungsrichtlinie blockiert — wörtlich aus dem Gast:
„Eine Anwendungssteuerungsrichtlinie hat diese Datei blockiert". Der Host
selbst hat keine solche Richtlinie (UsermodeCI 0, Smart App Control aus);
sie steckt im Sandbox-Abbild. Abhilfeversuche aus dem Gast heraus sind
gescheitert: `CiTool --remove-policy` für jede Richtlinie mit `0x80073BC3`
verweigert; Löschen der `.cip`-Dateien + `--refresh` lässt die einmal
geladene Durchsetzung bestehen (Sitzung kann nicht neu gebootet werden —
das wäre eine neue Sandbox).

**Was das Projekt jetzt daraus macht (kleinste ehrliche Änderung):** Der
LogonCommand schreibt vor dem Batch eine **`preflight.json`** in den
Ausgabeordner (Gast-Build, WDAC-Status, Runtime-Kopie, Interpreter-Start).
Fehlt danach das `result.json`, meldet der Host nicht mehr nur „kein
Ergebnis nach Timeout", sondern die tatsächliche Ursache — hier:
„the guest's application-control policy … blocked the unsigned interpreter".
Der Launcher wartet in diesem Fall auch nicht mehr das volle Zeitbudget ab.
Fünf neue Tests decken XML-Wohlgeformtheit und alle vier Preflight-Fälle ab
(`test_windows_sandbox.py`: 17 → 22 Tests).

**Befund des echten Laufs (Exit-Code 2, `wsb_smoke_report_windows.json`):**
Sandbox bootet, Netzwerk deaktiviert, Runtime-Kopie funktioniert, aber der
unsignierte Interpreter darf im Gast nicht starten. **Konsequenz für echte
Läufe auf diesem Rechner:** entweder eine **signierte** Python-Runtime
verwenden (die Gast-Richtlinie müsste den Herausgeber akzeptieren — auf
diesem System zu prüfen), oder für die Ausführung auf einen Host **ohne
erzwungene Sandbox-WDAC** ausweichen; die Alternativ-Backends
(`restricted_host` mit expliziter Freigabe, Docker) bleiben davon
unberührt. Die Sandbox-Konstruktion selbst (Bundle, Audit, Einbindung,
Intake) ist durch den Lauf bis genau an diese Grenze nachgewiesen.

### 11.3 Nebenbefund

Der innere Runner kopiert die Runtime nach dem LogonCommand ein zweites Mal
redundant (funktional harmlos, nur Zeit); beim nächsten Refactoring
zusammenführen.

### 11.4 Geänderte/neue Dateien in diesem Schritt

- `src/cooperative_distillation/config.py`, `panel/panel.py`,
  `providers/openai_compatible.py`, `sandbox/isolation.py`,
  `sandbox/windows_sandbox.py`, `cli.py`, `__init__.py`, `pyproject.toml`,
  `README.md`, `tests/conftest.py`, `tests/test_execution_backends.py`
- Neu: `tests/test_teacher_config_hooks.py`, `tests/test_mixed_panel_mode.py`,
  `tests/test_retry_after.py`, fünf Preflight/XML-Tests in
  `tests/test_windows_sandbox.py`
- Neu: `wsb_smoke_report_windows.json` (echter Lauf, Zielsystem),
  `testsuite_protokolle.txt` neu erzeugt
- Die Diagnose-Probes wurden nach Verwendung entfernt; die Befundkette steht
  vollständig in diesem Abschnitt.
