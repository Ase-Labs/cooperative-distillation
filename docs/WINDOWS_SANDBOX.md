# Windows Sandbox als Ausführungsweg

Docker ist für dieses Projekt optional. Der Standard für modellgenerierten
Python-Code ist Windows Sandbox, nach dem produktiven Referenzpfad des
EvoGenesis App Creators — es gibt kein zweites, inkompatibles Sandbox-System.

## Ablauf

```text
Runde sammelt Kandidatenbeispiele
→ build_bundle: unveränderliches Bundle (Programme, Prüffälle, Manifest,
  Runtime-Erwartung, host-eigener Inner-Runner)
→ audit_bundle: verweigert Schlüssel, Gewichte, Historien, Lehrerkonfigurationen
→ write_wsb: Netzwerk deaktiviert, Eingabe read-only, Runtime read-only,
  eigener beschreibbarer Ausgabeordner
→ Windows Sandbox startet, kopiert die Runtime auf das Sandbox-Laufwerk,
  prüft Digest und Importfähigkeit, führt die Beispiele stapelweise aus
→ result.json in den Ausgabeordner
→ intake_results: Bindung an Bundle-Id, Manifest-Digest und Programmdigests;
  fehlende oder abweichende Ergebnisse verwerfen den Stapel
```

**Ein Sandbox-Lauf pro Mikrodatensatz.** Eine Sandbox pro Beispiel würde mehr
kosten als das Training, das sie absichert.

## Einrichtung auf dem Zielsystem

1. Windows-Feature „Windows Sandbox" aktivieren.
2. Eine eingebettete CPython-Distribution ablegen (z. B.
   `C:\runtimes\cpython-3.11-embed`).
3. Registrieren:

   ```bash
   python run.py sandbox-runtime C:\runtimes\cpython-3.11-embed
   ```

   Der Befehl druckt den `runtime_digest` für `config/experiment.yaml`:

   ```yaml
   execution:
     backend: windows_sandbox
     runtime_dir: C:\runtimes\cpython-3.11-embed
     runtime_digest: <ausgegebener digest>
   ```

4. Smoke-Lauf (ein gültiges, ein falsches, ein hängendes Beispiel):

   ```bash
   python run.py wsb-smoke --runtime-dir C:\runtimes\cpython-3.11-embed --runtime-digest <digest>
   ```

   Erwartete Ausgabe: gültig akzeptiert, falsch verworfen, Timeout verworfen,
   Netzwerk deaktiviert, Runtime-Integrität bestätigt. Der Lauf trägt
   `marker: TECHNICAL_SMOKE` und sagt nichts über Modelllernen.

## Sicherheitsgrenzen

Der Eingabeordner enthält ausschließlich: Inner-Runner, Programme, Prüffälle,
Laufmanifest, Runtime-Erwartung. `audit_bundle` verweigert vor dem Start:
`.env`, Schlüsseldateien, `.gguf`/`.safetensors`/`.bin`, `history.sqlite`,
Lehrerkonfigurationen, auffällig große Dateien und Inhalte mit
Credential-Mustern. Der Ausgabeordner nimmt nur Ergebnisartefakte auf.

## Betriebsarten

| Modus | Sicherheitsstufe | Bedingung |
|---|---|---|
| `windows_sandbox` | isolated | Standard für erzeugten Code |
| `restricted_host` | none | nur mit sichtbarer Warnung und `--allow-unsafe-host-execution` |
| `docker` | isolated | optional; `tools/build_sandbox_image.sh` baut ein Bild offline |
| `wsl` | separation_only | wird nie als Isolation bezeichnet |

## Ergebnisvalidierung

Ein Beispiel wird nur übernommen, wenn der Lauf abgeschlossen ist, die
Runtime-Identität stimmt, der Code parst, alle verpflichtenden Prüfungen
bestehen, kein Timeout auftrat, die Digests dem vorbereiteten Beispiel
entsprechen und keine Ergebnisdatei fehlt. Schweigen ist keine Zustimmung:
ein fehlendes `result.json` verwirft den gesamten Stapel.
