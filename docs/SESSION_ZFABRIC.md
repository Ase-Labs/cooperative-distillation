# Sitzungen, Revisionsketten und zeitlicher Lernkontext (nach Z-Fabric)

Z-Fabric (`z_fabric_v0.9.1_local_first_release`) hat die Buchführung, die
dieses Experiment braucht, bereits gelöst. `session/core.py` übernimmt die
erprobten Prinzipien — nicht die Dateien, und ausdrücklich nicht die Z-Layer
(keine Tokenizer-Brücken, keine Wahrscheinlichkeitsmassen, keine
Logit-Kopplung, kein Z-only-Verkehr).

## Übernommen, und woher

| Baustein | Z-Fabric-Referenz | Hier |
|---|---|---|
| alternierende Vollrevision, hash-verkettet, kein Best-of | `chat/collaborative.py` | `RevisionChain`; `05_revision.json → revision_chain` |
| Sitzungszustände, Pause/Fortsetzung | `z_s/bus/session.py` | `SessionState` (`session_state.json`, atomar ersetzt) |
| Trace mit Sequenznummern, Kausalität, Geheimnis-Scrubbing | `z_s/trace/events.py` | `TraceLog` |
| versionierte Zustände mit Elternbezug | `core/state.py`, `core/envelope.py` | `state_version`, `parent_state_id`/`result_state_id` |
| Checkpoints für Dauerläufe | `z_t/soak.py` | `checkpoints/checkpoint_*.json`, atomar, mit allen Identitäten |

## Revisionsverträge

Zwischen den Lehrern läuft kein freier Text. Jeder Schritt ist einer der
versionierten JSON-Verträge `DiagnosisDocument`, `TrainingHypothesis`,
`DatasetProposal`, `DatasetReview`, `DatasetRevision`, `RoundInterpretation`,
`NextInterventionProposal`. Jede Revision trägt `session_id`, `round_id`,
`revision_index`, `model_id`, `role`, `parent_hash`, `output_hash`,
`created_at`. Die Reihenfolge ist eine Funktion des Index, nie der
Antwortqualität — keine Mehrheitsabstimmung, kein Best-of.

## Zeit

Alle Zeiten stammen vom Controller (`Clock`). `12_timeline.json` je Runde:
`round_started_at`, `dataset_finalized_at`, `approval_received_at`,
`training_started_at`, `training_completed_at`, `evaluation_started_at`,
`evaluation_completed_at`, `elapsed_seconds`. Bei einer Fortsetzung stammen
`dataset_finalized_at` und `approval_received_at` aus den Artefakten des
ersten Prozesses — der zweite Prozess erfindet keine Zeiten, und Lehrermodelle
erst recht nicht: Zeitangaben in Modellantworten sind Payload, nie Chronologie.

## Kausalkette

`TraceLog` vergibt monotone Sequenznummern; jedes Ereignis trägt
`correlation_id` (die Runde) und `causation_id` (das verursachende Ereignis).
Ein Ergebnis darf einer Trainingsintervention nur zugerechnet werden, wenn die
Kette Diagnose → Hypothese → Datensatz → Revision → Freigabe → Training →
Schülerzustand → Evaluation → Entscheidung vollständig ist
(`causation_chain`).

## Lernkontext und überholte Erkenntnisse

Vor einer Runde erhält das Gremium einen `LearningContext`: deterministisch
aus der gespeicherten Historie erzeugt, read-only. Beobachtungen sind an den
Zustand gebunden, auf dem sie entstanden (`observed_on_state_id`,
`valid_from_state_version`); spätere Zustände können sie bestätigen,
einschränken, widerlegen oder überholen (`superseded_by_state_id`) — löschen
können sie sie nicht.

Zulässige Form einer Beobachtung: „Beim Schülerzustand S2 führten 40
Fehlerkorrekturen in zwei Läufen zu einem positiven Transfertrend." Nicht
zulässig: „Dieses Modell lernt gut mit 40 Fehlerkorrekturen."

## Wiederaufnahme

Zustände: `ACTIVE / PAUSED / CLOSED / FAILED` plus `AWAITING_APPROVAL`,
`AWAITING_TEACHER_SHUTDOWN`, `TRAINING`, `EVALUATING`,
`CANDIDATE_PENDING_CONFIRMATION`. Vor jedem Resume: Hashkette, registrierte
Konfiguration, Preregistrierung, Modell- und Adapteridentität. Nach einem
Neustart beantwortet `session_state.json` die drei Fragen direkt:
`completed_steps` (was ist abgeschlossen), `forbidden_repeats` (was darf nicht
erneut laufen), `next_required_action` (was folgt).
