# Nachweise für v0.1.1

Erzeugt von `python tools/evidence.py` am 2026-08-03 19:04:46 UTC.
Jeder Abschnitt stammt aus einem Befehl, der bei der Erzeugung dieses
Dokuments ausgeführt wurde. Ein Nachweis, der scheitert, steht als
gescheitert darin.

| Nachweis | Ergebnis |
|---|---|
| 1 Testsuite | erbracht |
| 2 Arm D | erbracht |
| 3 Trainingskonfiguration | erbracht |
| 4 Freigabe und Fortsetzung | erbracht |
| 5 Ressourcenphasen | erbracht |
| 6 Adapterkette | erbracht |
| 7 Zustandsidentität | erbracht |

Alle Läufe in diesem Dokument sind Simulationen oder Unit-Tests. Es gibt keinen Nachweis mit echten Modellgewichten.

## 1 Testsuite

**Frage:** Bestehen alle anwendbaren Tests?

**Ergebnis:** erbracht

```text
$ python run_tests.py
.................................................................................................................................................................................................................................................................
----------------------------------------------------------------------
257 passed, 0 failed, 0 skipped, 16 file(s)
```
Die Zahl der Tests steht bewusst nur hier und nicht im Fließtext der Dokumentation: sie ändert sich mit jedem Zusatz.

## 2 Arm D

**Frage:** Ist Arm D ein echter allgemeiner Kontrollarm?

**Ergebnis:** erbracht

**Provenienz von Arm D**
```json
{
  "dataset_source": "generic_control",
  "provenance": {
    "bank_size": 476,
    "created_at": "2026-07-30T05:59:37Z",
    "dataset_source": "generic_control",
    "diagnosis_inputs_used": [],
    "drawn": 81,
    "generated_before_experiment": true,
    "manifest_digest": "cc63c95aaa630489ce72e424f099ffea9d6a19d66dc6835f3b85e100934fbcb4",
    "path": "datasets/generic_control",
    "requested": {
      "counterexample": 7,
      "direct_solution": 8,
      "error_correction": 11,
      "transfer": 6
    },
    "source": "generic_control",
    "student_diagnosis_used": false,
    "teacher_calls": 0
  }
}
```
**Keine studentenspezifische Diagnose**
```json
{
  "01_diagnosis.json.skipped": true,
  "03_design.json.skipped": true,
  "teacher_calls": 0,
  "diagnosis_inputs_used": []
}
```
**D ist nicht B und nicht C** (gemeinsame Trainingsbeispiele)
```json
{
  "D\u2229B": 0,
  "D\u2229C": 0,
  "|D|": 32
}
```
**Tatsächliche Trainingsbudgets**
```json
{
  "arms": {
    "B": {
      "count_ratio_vs_median": 1.0,
      "difficulty_distance_vs_B": 0.0,
      "examples": 32.0,
      "token_ratio_vs_median": 1.0,
      "tokens": 4522.0,
      "type_distance_vs_B": 0.0,
      "within_tolerance": true
    },
    "C": {
      "count_ratio_vs_median": 1.0,
      "difficulty_distance_vs_B": 0.0,
      "examples": 32.0,
      "token_ratio_vs_median": 1.0,
      "tokens": 4522.0,
      "type_distance_vs_B": 0.0,
      "within_tolerance": true
    },
    "D": {
      "count_ratio_vs_median": 1.0,
      "difficulty_distance_vs_B": 0.188,
      "examples": 32.0,
      "token_ratio_vs_median": 1.076,
      "tokens": 4866.0,
      "type_distance_vs_B": 0.125,
      "within_tolerance": true
    }
  },
  "comparable": true,
  "median_examples": 32.0,
  "median_tokens": 4522.0,
  "outliers": [],
  "reference_arm": "B",
  "tolerances": {
    "count": 0.25,
    "histogram": 0.35,
    "tokens": 0.4
  }
}
```

## 3 Trainingskonfiguration

**Frage:** Erreichen ungewöhnliche Konfigurationswerte das Backend?

**Ergebnis:** erbracht

Gesetzt wurden ungewöhnliche Werte, die nirgends Standard sind:
```json
{
  "batch_size": 7,
  "gradient_accumulation": 3,
  "max_sequence_length": 333,
  "lora_dropout": 0.17,
  "validation_split": 0.21,
  "max_grad_norm": 0.73,
  "warmup_ratio": 0.11,
  "weight_decay": 0.013,
  "gradient_checkpointing": false,
  "target_modules": [
    "q_proj",
    "v_proj"
  ],
  "method": "lora"
}
```
Beim Trainingsbackend angekommen:
```json
{
  "batch_size": 7,
  "effective_batch": 21,
  "epochs": 5,
  "gradient_accumulation": 3,
  "gradient_checkpointing": false,
  "learning_rate": 3.7e-05,
  "load_in_4bit": false,
  "lora_alpha": 64,
  "lora_dropout": 0.17,
  "lora_rank": 8,
  "max_grad_norm": 0.73,
  "max_sequence_length": 333,
  "method": "lora",
  "seed": 1001,
  "target_modules": [
    "q_proj",
    "v_proj"
  ],
  "validation_split": 0.21,
  "warmup_ratio": 0.11,
  "weight_decay": 0.013
}
```
In `07_training.json` gespeichert, mit den fünf adaptiven Überschreibungen ausgewiesen:
```json
{
  "adaptive_overrides": {
    "epochs": 5,
    "learning_rate": 3.7e-05,
    "lora_alpha": 64,
    "lora_rank": 8,
    "seed": 1001
  },
  "config": {
    "batch_size": 7,
    "effective_batch": 21,
    "epochs": 5,
    "gradient_accumulation": 3,
    "gradient_checkpointing": false,
    "learning_rate": 3.7e-05,
    "load_in_4bit": false,
    "lora_alpha": 64,
    "lora_dropout": 0.17,
    "lora_rank": 8,
    "max_grad_norm": 0.73,
    "max_sequence_length": 333,
    "method": "lora",
    "seed": 1001,
    "target_modules": [
      "q_proj",
      "v_proj"
    ],
    "validation_split": 0.21,
    "warmup_ratio": 0.11,
    "weight_decay": 0.013
  }
}
```

## 4 Freigabe und Fortsetzung

**Frage:** Hält die Runde an, kann ein Mensch freigeben, und setzt der Lauf ohne erneute Lehreraufrufe fort?

**Ergebnis:** erbracht

```json
[
  {
    "schritt": "Runde starten",
    "status": "AWAITING_APPROVAL",
    "phase": "awaiting_approval",
    "lehreraufrufe": 6
  },
  {
    "schritt": "Datensatz freigeben",
    "status": "APPROVED",
    "phase": "approved",
    "dataset_digest": "596eccc18769648e…",
    "parent_state_id": "sha256:c21c308eef4a9078d…"
  },
  {
    "schritt": "Lauf fortsetzen",
    "status": "INCONCLUSIVE",
    "phase": "complete",
    "lehreraufrufe": 0,
    "training_gestartet": true
  }
]
```
Was beim Fortsetzen von der Platte gelesen und was ausgeführt wird:
```json
{
  "replay_from_disk": [
    "diagnosis",
    "design",
    "review",
    "revision",
    "validation"
  ],
  "execute": [
    "training",
    "evaluation",
    "decision",
    "proposal"
  ]
}
```
Die Freigabe ist an vier Größen gebunden. Bewegt sich eine, wird sie verweigert:
```json
{
  "unverändert": true,
  "anderer Elternzustand": false,
  "andere Vorregistrierung": false
}
```

## 5 Ressourcenphasen

**Frage:** Werden Schüler, Lehrer und Trainer in der geforderten Reihenfolge freigegeben?

**Ergebnis:** erbracht

Beobachtete Aufrufreihenfolge um die Trainingsphase, mit Spy-Objekten aufgezeichnet:
```text
 0  student.release
 1  panel.stop_all
 2  trainer.train
 3  trainer.release
 4  trainer.release
 5  panel.stop_all
 6  student.attach_adapter
 7  student.answer
 8  student.answer
 9  student.answer
10  student.answer
11  student.answer
12  student.answer
13  student.answer
14  student.answer
15  student.answer
16  student.answer
17  student.answer
18  student.answer
19  student.answer
20  student.answer
21  student.answer
22  student.answer
23  student.answer
24  student.answer
25  student.answer
26  student.answer
27  student.answer
28  student.answer
29  student.answer
30  student.answer
31  student.answer
32  student.answer
33  student.answer
34  student.answer
35  student.answer
36  student.answer
37  student.answer
```
Geforderte Reihenfolge: `student.release → panel.stop_all → trainer.train → trainer.release → student.attach_adapter → student.answer`
Ereignisstrom des Arbiters:
```text
resource_released:panel
resource_released:trainer
phase_enter:diagnose
phase_exit:diagnose
resource_released:student
resource_released:trainer
phase_enter:teach
phase_exit:teach
resource_released:trainer
resource_released:panel
phase_enter:evaluate
phase_exit:evaluate
resource_released:student
resource_released:panel
phase_enter:train
phase_exit:train
resource_released:trainer
resource_released:panel
phase_enter:evaluate
phase_exit:evaluate
```
Ressourcenbericht der Runde:
```json
{
  "releases": [
    {
      "phase": "diagnose",
      "released": "panel"
    },
    {
      "phase": "diagnose",
      "released": "trainer"
    },
    {
      "phase": "teach",
      "released": "student"
    },
    {
      "phase": "teach",
      "released": "trainer"
    },
    {
      "phase": "evaluate",
      "released": "trainer"
    },
    {
      "phase": "evaluate",
      "released": "panel"
    },
    {
      "phase": "train",
      "released": "student"
    },
    {
      "phase": "train",
      "released": "panel"
    },
    {
      "phase": "evaluate",
      "released": "trainer"
    },
    {
      "phase": "evaluate",
      "released": "panel"
    }
  ],
  "totals": {
    "diagnose": 0.13,
    "evaluate": 0.95,
    "teach": 0.0,
    "train": 0.06
  }
}
```
Dasselbe im A/B/C/D-Simulationslauf:
```json
{
  "diagnose": 4.78,
  "evaluate": 27.75,
  "teach": 0.02,
  "train": 0.39
}
```

## 6 Adapterkette

**Frage:** Wird eine strukturelle Änderung innerhalb einer Kette verweigert?

**Ergebnis:** erbracht

Elternadapter auf der Platte:
```json
{"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
```
Versuchte strukturelle Änderungen innerhalb der Kette:
**Rang 16 → 32**
```text
STRUCTURAL_ADAPTER_CONFIG_MISMATCH: continuing adapter /tmp/tmpp08wlbb7/parent but the requested LoRA structure differs (lora_rank parent=16 requested=32). Inside a cumulative chain the structure is frozen in v0.1.1; PEFT would keep training the parent's shape while the report claimed the new one. Either keep the structure, or start a new chain from the base checkpoint.
```
**Alpha 32 → 64**
```text
STRUCTURAL_ADAPTER_CONFIG_MISMATCH: continuing adapter /tmp/tmpp08wlbb7/parent but the requested LoRA structure differs (lora_alpha parent=32 requested=64). Inside a cumulative chain the structure is frozen in v0.1.1; PEFT would keep training the parent's shape while the report claimed the new one. Either keep the structure, or start a new chain from the base checkpoint.
```
**Dropout 0.05 → 0.17**
```text
STRUCTURAL_ADAPTER_CONFIG_MISMATCH: continuing adapter /tmp/tmpp08wlbb7/parent but the requested LoRA structure differs (lora_dropout parent=0.05 requested=0.17). Inside a cumulative chain the structure is frozen in v0.1.1; PEFT would keep training the parent's shape while the report claimed the new one. Either keep the structure, or start a new chain from the base checkpoint.
```
**Zielmodule verkleinert**
```text
STRUCTURAL_ADAPTER_CONFIG_MISMATCH: continuing adapter /tmp/tmpp08wlbb7/parent but the requested LoRA structure differs (target_modules parent=['down_proj', 'gate_proj', 'k_proj', 'o_proj', 'q_proj', 'up_proj', 'v_proj'] requested=['q_proj', 'v_proj']). Inside a cumulative chain the structure is frozen in v0.1.1; PEFT would keep training the parent's shape while the report claimed the new one. Either keep the structure, or start a new chain from the base checkpoint.
```
Nicht-strukturelle Änderungen bleiben erlaubt (Lernrate, Epochen, Datensatz):
```json
[]
```

## 7 Zustandsidentität

**Frage:** Besitzt jeder Modellzustand eine eigene `student_state_id`?

**Ergebnis:** erbracht

```json
[
  {
    "zustand": "Basismodell",
    "student_state_id": "sha256:c21c308eef4a9078d9de4ee7daf34237",
    "tiefe": 0
  },
  {
    "zustand": "Basis + Adapter Runde 1",
    "student_state_id": "sha256:2d64be1c1eab6a12b616411665426387",
    "tiefe": 1
  },
  {
    "zustand": "Basis + Adapter Runde 2",
    "student_state_id": "sha256:aafcf1b39709c2286c9b03912f662f37",
    "tiefe": 2
  },
  {
    "zustand": "nach detach_adapter()",
    "student_state_id": "sha256:c21c308eef4a9078d9de4ee7daf34237",
    "tiefe": 0
  }
]
```
Verschiedene Identitäten: 3 von 4 Zuständen; der letzte ist wieder der erste.
Im Simulationslauf: jede Messung nennt den Zustand, auf dem sie entstanden ist.
```json
{
  "student_state_before": "sha256:c21c308eef4a9078d9de4ee7daf34237",
  "student_state_evaluated": "sha256:057367a8afa5860aa626d7d69c462bf2",
  "after-Messungen": {
    "development": "sha256:057367a8afa5860aa626d7d69c462bf2",
    "hidden_target": "sha256:057367a8afa5860aa626d7d69c462bf2",
    "hidden_transfer": "sha256:057367a8afa5860aa626d7d69c462bf2",
    "retention": "sha256:057367a8afa5860aa626d7d69c462bf2"
  }
}
```

## 8 Was noch nicht real ausgeführt wurde

Diese Punkte sind **nicht** nachgewiesen. Sie stehen hier, damit die Liste
vollständig ist, und nicht, weil sie später verschwinden sollen.

| Punkt | Zustand | Was fehlt |
|---|---|---|
| echtes LoRA-Training | `OFFEN` | `train-smoke` ist gehärtet und seine Regeln sind getestet, aber nie gegen echte Gewichte gelaufen — in dieser Umgebung liegt kein Checkpoint und kein torch/peft. |
| echter Rundenlauf mit echtem Modell | `OFFEN` | Muss als `TECHNICAL_SMOKE` markiert werden und darf nicht in die Behauptungsmatrix. |
| zwei echte Lehrermodelle | `OFFEN` | Alle Lehrerantworten stammen bisher von `MockTeacherProvider`. `config/teachers.local-ahmet.yaml` ist vorbereitet, aber ungetestet gegen laufende Server. |
| Live-Preflight (zwei verschiedene Modellidentitäten) | `OFFEN` | Braucht zwei laufende Server auf 8080 und 8081. |
| Ausführung in Container oder WSL | `OFFEN` | Die Richtlinie ist getestet, der Lauf nicht. |
| A/B/C/D mit echten Modellen | `OFFEN` | Ausdrücklich untersagt, solange die Kernpfade nicht nachgewiesen sind. |
| Aussage „zwei Lehrer verbessern ein Modell" | `OFFEN` | Kein kontrollierter Vergleich mit echten Modellen durchgeführt. Der Simulationslauf kann diese Frage grundsätzlich nicht beantworten: der simulierte Schüler reagiert nicht auf die Herkunft der Daten. |
| statistische Auflösung der Bestandsgrößen | `OFFEN` | `power` zeigt, dass die Plangrößen den 5-Punkte-Zieleffekt nicht auflösen können. |
