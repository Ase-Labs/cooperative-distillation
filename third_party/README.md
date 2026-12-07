# third_party

## llama_autopilot.py

Ihr eigenes Werkzeug, hier abgelegt, damit das Gremium ohne weitere
Konfiguration funktioniert. Verwendet werden ausschließlich seine reinen
Funktionen: `read_model`, `read_model_cached`, `detect_hardware`, `build_plan`,
`build_command`, `find_llama_server`, `probe_binary`.

**Vorrang:** existiert eine neuere Fassung, gewinnt sie:

1. Umgebungsvariable `LLAMA_AUTOPILOT` (voller Pfad zur Datei)
2. `panel.autopilot_path` in `config/teachers.yaml`
3. Projektordner, `tools/`, `third_party/`, übergeordnete Ordner

Diese Kopie also gefahrlos überschreiben oder per Umgebungsvariable umgehen.
Fehlt die Datei vollständig, degradiert das Panel auf eine einfache
`llama-server`-Kommandozeile und sagt es im `doctor`-Bericht.
