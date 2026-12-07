# Lehrer-Gremium auf einer GPU

Der Plan setzt zwei Lehrer auf Port 8080 und 8081 voraus. Diese Annahme hält
nicht, sobald einer davon Granite 4.1 30B Q4_K_M ist: 17,5 GB, und der Schüler
braucht denselben Speicher zum Trainieren.

## Betriebsarten

Der Modus wird **gemessen**, nicht gewählt (`panel.mode: auto`). Der
Speicherplaner aus `llama_autopilot.py` liest den GGUF-Header binär — Layerzahl,
Head-Dimensionen, Tensorgrößen je Layer, Experten — und rechnet die Belegung
daraus. Die Belegung des ersten Modells geht als `reserve_extra_mb` in die
Planung des zweiten; genau dafür ist der Parameter da.

| Modus | Wann | Kosten |
|---|---|---|
| `concurrent` | die Fußabdrücke passen zusammen in den freien VRAM | zwei Ladevorgänge insgesamt |
| `sequential` | sonst | drei Ladevorgänge pro Runde (A entwirft, B kritisiert, A revidiert) |
| `external` | die Server laufen schon | keine; es wird nichts gestartet oder gestoppt |

Bei 30B Q4 auf einer Consumer-GPU ist `sequential` der Normalfall. Ein
Ladevorgang kostet etwa die Zeit, 17 GB von der Platte zu lesen. Der einzige
Hebel ist, alle Arbeit einer Rolle zu bündeln — was das Protokoll schon tut:
ein Entwurf für den ganzen Datensatz, eine Kritik über alles, eine Revision.
Drei Ladevorgänge pro Runde sind der Design-Preis der Kooperation und stehen
deshalb im Rundenbericht neben der Laufzeit, statt unerklärt zu bleiben.

## GPU-Zuweisung

Pro Mitglied setzbar über `device`:

* `auto` — der Planer entscheidet
* `gpu:0`, `gpu:1` — `CUDA_VISIBLE_DEVICES` wird auf diese Karte gesetzt
* `cpu` — `CUDA_VISIBLE_DEVICES=-1` und `-ngl 0`

Das ist genau der Trick, der sich in den vorhandenen PowerShell-Skripten schon
bewährt hat: ein CPU-Lehrer belegt keinen VRAM des GPU-Lehrers, wird dafür
deutlich langsamer, und braucht ein entsprechend höheres `timeout_seconds`
(1800 statt 900).

## Ressourcen-Arbiter

Vier Phasen, jeweils exklusiv:

```
diagnose  → Schüler
teach     → Gremium
train     → die ganze GPU  (stoppt vorher die Lehrerserver)
evaluate  → Schüler
```

Ohne diese Serialisierung ist das einzige Symptom ein Speicherfehler mitten im
teuersten Schritt.

## Selbstreparatur beim Start

Der Prozessstart versucht drei Reparaturen, jede protokolliert:

1. eine Option, die dieser Build nicht kennt, wird entfernt und neu gestartet
2. Ärger mit dem Chat-Template → erneut ohne `--jinja`
3. Speicherfehler → `-ngl` reduzieren und erneut

## Warum der Autopilot nur als reine Funktionen eingebunden wird

Genutzt werden `read_model`, `detect_hardware`, `build_plan`, `build_command`,
`find_llama_server`, `probe_binary`. Nicht genutzt wird `ServerProcess`: sie ist
um einen Server und eine Oberfläche gebaut, hier braucht es mehrere mit
eigenen Lebenszyklen und GPU-Pinning. Die Kopplung auf seiteneffektfreie
Funktionen bedeutet, dass eine Aktualisierung des Autopiloten hier wirkt, ohne
etwas zu brechen.

Auffindung: Umgebungsvariable `LLAMA_AUTOPILOT`, dann `panel.autopilot_path`,
dann Projektordner, `tools/`, `third_party/` und übergeordnete Ordner. Fehlt er,
degradiert das Panel auf eine einfache `llama-server`-Kommandozeile und sagt es
im `doctor`-Bericht — statt den Lauf abzubrechen.

## Ein dritter, externer Lehrer

`teachers.yaml` erlaubt weitere Mitglieder mit `base_url` und `api_key_env`
(zum Beispiel Gemini). Erst einschalten, wenn zwei lokale Lehrer nachweislich
funktionieren — so steht es im Plan (§3), und es ist auch die richtige
Reihenfolge, weil ein externer Lehrer die Reproduzierbarkeit des Laufs an einen
Dienst bindet, der sich ohne Ankündigung ändern kann.
