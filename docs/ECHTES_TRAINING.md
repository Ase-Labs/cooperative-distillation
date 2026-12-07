# Von der Simulation zum echten Training

## Warum v0.1.0 nicht trainiert

Weil §23 des Plans es so verlangt: erst der Rahmen, dann das Training. Der Grund
dahinter ist praktisch. Wenn Runde 1 gleich mit einem echten LoRA-Lauf beginnt
und danach eine Zahl im Bericht steht, gibt es sechs Stellen, an denen diese Zahl
falsch sein kann — Aufgabenerzeugung, Antwortextraktion, Codeausführung,
Datensatzvalidierung, Trainingsschleife, Statistik — und keine Möglichkeit, sie
auseinanderzuhalten. Also wird zuerst der Apparat geprüft und dann das Modell.

**Wichtig:** „kein echtes Training" heißt nicht „nicht gebaut".
`src/cooperative_distillation/training/lora_peft.py` ist der vollständige
LoRA-/QLoRA-Lauf. Er ist eine Konfigurationszeile entfernt.

## Was die Simulation prüft — und was nicht

| geprüft | nicht geprüft |
|---|---|
| jede der 230 Aufgaben wird ausgeführt: Referenz besteht, kaputte Version fällt durch | ob ein echtes Modell diese Aufgaben lösen kann |
| Bestände überschneiden sich nachweisbar nicht | — |
| Kritik hat Substanz, Revision beantwortet jedes Votum | ob ein 30B-Modell brauchbare Kritik schreibt |
| Validierung fängt Duplikate, kaputte Antworten, Kontamination | — |
| Reißleine blockiert einen Prompt mit verdeckten Inhalten | — |
| Entscheidungskaskade in der richtigen Reihenfolge, reproduzierbar | — |
| Hashkette erkennt geänderte und gelöschte Artefakte | — |
| Freigabetor hält vor dem Training an | — |
| Adapter wird geschrieben, angehängt, abgehängt | ob das Anhängen die Antworten verbessert |
| **wie groß ein Effekt sein muss, um überhaupt sichtbar zu sein** | — |

Die letzte Zeile ist die, die vor dem Training wichtig ist.

## Reihenfolge

### Schritt 1 — Pakete

```
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers peft accelerate
pip install bitsandbytes            # nur für QLoRA bei 2B+
```

`python run.py doctor` sagt, ob torch gefunden wird und ob
`student.model_path` ein trainierbarer Checkpoint ist.

### Schritt 2 — Trainingspfad einmal beweisen (Minuten)

```
python run.py train-smoke --cpu --examples 8
```

Acht Beispiele, eine Epoche, Rang 4, CPU. Der Befehl schreibt einen Adapter,
hängt ihn an den Schüler, erzeugt eine Antwort damit und hängt ihn wieder ab.
Er scheitert laut an genau den drei Dingen, die zuerst schiefgehen:

* Pakete fehlen → Meldung nennt, was zu installieren ist
* die LoRA-Zielmodule existieren in dieser Architektur nicht → Meldung nennt
  `model.named_modules()` als nächsten Schritt
* der Verlust ist nicht endlich → Abbruch mit Begründung, statt still NaN zu
  rechnen (was später als „das Training hat nichts getan" fehlgedeutet würde)

Das ist das Abnahmekriterium von Phase 4 in einem Befehl. Das Modell muss dabei
nicht besser werden.

### Schritt 3 — Rauschgrenze und Teststärke, **vor** dem ersten Experiment

```
python run.py run --arms A --experiment-id vorlauf-01
python run.py power runs/vorlauf-01
```

Arm A trainiert nichts. Er misst denselben Schüler zweimal mit anderen Seeds und
liefert damit die Streuung der gepaarten Differenzen — die einzige Größe der
Teststärkerechnung, die sich nicht raten lässt.

Im Simulationslauf sagt `power` dies:

```
hidden_target:  60 Aufgaben, MDE 0,144, Schwelle 0,050
                → 507 Aufgaben nötig, oder etwa 26 Wiederholungsläufe
hidden_transfer: 40 Aufgaben, MDE 0,167, Schwelle 0,030
                → 1233 Aufgaben nötig
retention:       40 Aufgaben, MDE 0,161, Marge 0,020
                → 2594 Aufgaben nötig
```

Mit den Beständen aus §8 und den Schwellen aus §10 ist ein echter Effekt von
5 Prozentpunkten also **nicht nachweisbar**. Das ist kein Fehler im Aufbau,
sondern eine Eigenschaft der Kombination, und ein Lauf, der das nicht wüsste,
würde drei Runden lang Zahlen produzieren und sie für Befunde halten.

Drei zulässige Reaktionen, in dieser Reihenfolge:

1. **Wiederholungen erhöhen.** Am billigsten. `evaluation.repeat_runs: 3 → 8`
   senkt die Streuung des Item-Werts, ohne eine einzige neue Aufgabe. Danach
   `power` erneut.
2. **Bestände vergrößern.** Der Generator kann mehr: mehr Domänen, mehr Familien,
   mehr Codeformen. Vier Domänen mehr pro Bestand kosten Minuten Rechenzeit.
3. **Eine größere Wirkung erwarten.** Wenn eine Intervention 15 Punkte bringt,
   ist sie mit 60 Aufgaben messbar. Dann ist die Schwelle bei 5 nur zu scharf
   gesetzt — aber diese Entscheidung gehört **vor** den Lauf und in die
   Vorregistrierung.

Nicht zulässig: die Schwelle senken, nachdem die Zahlen da sind. Der
Vorregistrierungs-Hash macht daraus keine Frage der Disziplin mehr — die Runde
wird ungültig gesetzt.

### Schritt 4 — eine einzelne echte Runde

In `config/training.yaml`:

```yaml
training:
  backend: transformers_peft
```

In `config/student.yaml`:

```yaml
student:
  backend: transformers
  model_path: "D:/trained_models/Qwen_Qwen2.5-0.5B-Instruct"
```

Dann:

```
python run.py run --arms C --rounds 1 --experiment-id echt-01
```

Der Lauf hält nach der Validierung an (`human_approval_before_training: true`).
Auf der Platte liegen dann `round_001/dataset.jsonl` und
`round_001/06_validation.json`. Datensatz ansehen — das ist der Moment, in dem
ein Mensch den größten Hebel hat. Danach mit `--approve` fortsetzen.

**Woran man erkennt, dass das Training wirklich gelaufen ist**, in
`round_001/07_training.json`:

* `evidence_class: "REAL"` (nicht `SIMULATION`)
* `backend: "transformers_peft"`
* `trainable_parameters` und `trainable_share` — bei Rang 16 auf einem 0,5-B-Modell
  liegt der Anteil im Promillebereich; steht dort 1,0, wurde nicht LoRA trainiert
* `loss_curve` mit so vielen Einträgen wie Schritten, `train_loss_drop` > 0
* `peak_memory_mb` gesetzt, wenn CUDA benutzt wurde
* `warnings` enthält die tatsächlich getroffenen LoRA-Zielmodule und den Anteil
  maskierter Prompt-Tokens

Und in `models/adapters/<adapter_id>/` liegen `adapter_model.safetensors`,
`adapter_config.json` und `training_config.json`.

### Schritt 5 — Arme und Runden

```
python run.py run --arms A,B,C,D --rounds 5 --experiment-id echt-02
python run.py verify runs/echt-02
```

Erst hier bekommt der Armvergleich eine Bedeutung. Und selbst dann verweigert
die Behauptungsmatrix nach einem einzigen Lauf die Aussage „der Effekt bleibt
bei Wiederholung" — §19 verlangt mindestens eine Wiederholung, und die Matrix
schreibt *Not claimed* hinein, statt es zu übergehen.

## Was am echten Lauf zuerst weh tut

| Symptom | Ursache | Abhilfe |
|---|---|---|
| `none of the configured LoRA target modules exist` | andere Architektur | `model.named_modules()` ansehen, `training.target_modules` setzen |
| Speicherfehler beim Training, obwohl vorher gemessen | ein Lehrerserver liegt noch im VRAM | Ressourcen-Arbiter benutzen, oder `panel.mode: sequential` |
| `loss is nan` | Lernrate zu hoch, oder Batch vollständig maskiert | Meldung nennt beides; das Encoding kürzt Prompts inzwischen von links, damit die Antwort niemals wegfällt |
| Schüler antwortet ohne Codeblock | 0,5-B-Modell hält Formatvorgaben nicht immer ein | `extraction.unusable_share` im Bericht ansehen; über etwa 15 % ist die Systemvorgabe zu ändern, nicht die Auswertung |
| jede Runde `UNDERPOWERED` | Schritt 3 übersprungen | `power` ausführen |
| jede Runde `REVISE_DATA` mit `MEMORISATION` | Lehrer erzeugt 40 Varianten einer Idee | `diversity.effective_size` im Rundenbericht ansehen; er ist die ehrliche Datensatzgröße |

## Ein Satz zur Einordnung

Der Simulationslauf beweist nicht, dass die Methode funktioniert. Er beweist,
dass der Apparat ein Ergebnis erkennen könnte, wenn es eines gäbe — und, was
mehr wert ist, dass er in seinem jetzigen Zuschnitt ein Ergebnis von
5 Prozentpunkten **nicht** erkennen könnte. Das ist der Befund, mit dem man in
Schritt 3 geht.
