# Algorithmen für Beurteilung und Anpassung

Dieses Dokument beschreibt die Verfahren, mit denen aus Messungen eine
Entscheidung wird und aus einer Entscheidung der nächste Versuch. Es ist die
Ergänzung zum Projektplan an der Stelle, an der der Plan „die genauen Grenzwerte
müssen vorher festgelegt werden" sagt — richtig, aber nicht ausreichend, denn
ein Grenzwert ohne Teststärke ist eine Münze mit Nachkommastellen.

Reihenfolge: erst wie gemessen wird, dann wie entschieden wird, dann wie
angepasst wird, dann was gegen Selbsttäuschung wirkt.

---

## 0. Die Messgröße

**Primärmetrik:** Anteil der Versuche, in denen eine Aufgabe *vollständig*
gelöst wurde, gemittelt über die Wiederholungsläufe. Also der übliche
pass@1-Schätzer aus *k* Ziehungen.

Drei Alternativen und warum sie schlechter sind:

* *Anteil bestandener Einzeltests* (Teilpunkte). Inflationiert das Niveau — bei
  diesen Aufgaben bestehen die meisten Tests auch mit falschem Handler — und
  erlaubt eine erfolgreiche Runde, in der nichts repariert wurde. Wird
  ausschließlich zur Diagnose mitgeführt.
* *Mehrheitsentscheid über die Wiederholungen*. Wirft die Information innerhalb
  eines Items weg und erhöht die Diskordanzrate; die gepaarte Varianz steigt und
  damit der kleinste nachweisbare Effekt.
* *Ein einzelner Durchlauf*. Ein kleines Modell bei Temperatur 0,2 antwortet
  nicht zweimal gleich. Ohne Wiederholungen ist die Streuung nicht schätzbar und
  „Messproblem" nicht diagnostizierbar.

Eine unbrauchbare Antwort (kein Codeblock, nicht parsebar, falscher
Einsprungpunkt, Zeitüberschreitung) zählt **null** und wird nicht übersprungen.
Überspringen würde genau das Modell besserstellen, das am schlechtesten
antwortet.

Alle Ergebnisse werden **item-weise** gespeichert. Aggregierte Bestehensquoten
lassen sich nicht gepaart testen.

---

## 1. Ist der Unterschied größer als das Rauschen?

### 1.1 Gepaarter Bootstrap

Neu gezogen wird das **Item**, nicht die Antwort — so bleibt die Korrelation
zwischen Vor- und Nachmessung derselben Aufgabe erhalten. Perzentilintervall
über die Verteilung der Mittelwerte der Differenzen; p-Wert zweiseitig als
`2·min(P(boot ≤ 0), P(boot ≥ 0))`. `iterations` und `seed` stehen in der
Vorregistrierung, damit jede Entscheidung reproduzierbar ist.

### 1.2 Exakter McNemar

Auf den diskordanten Paaren, binomial exakt:

```
p = 2 · P(X ≤ min(b, c)),   X ~ Bin(b + c, ½)
```

Bei 40–100 Aufgaben liegt die Diskordanzzahl oft unter 25 — genau der Bereich,
in dem die χ²-Approximation in die falsche Richtung irrt. Die
stetigkeitskorrigierte χ²-Variante wird mitberichtet, entscheidet aber nicht.

### 1.3 Wilson-Intervall

Für Niveauangaben, nicht für Differenzen. Bei kleinen Beständen und Quoten nahe
0 oder 1 verlässt das Wald-Intervall das Einheitsintervall; Wilson nicht.

### 1.4 Nicht-Unterlegenheit für den Erhalt

„Maximal 2 Prozentpunkte Verlust" ist **keine** zweiseitige
Unterschiedshypothese. Getestet wird einseitig

```
H0: Δ ≤ −m     gegen     H1: Δ > −m
```

Nicht-Unterlegenheit gilt als gezeigt, wenn die einseitige untere
Intervallgrenze über `−m` liegt. Ein zweiseitiger Test würde bei kleinen
Beständen fast immer „kein Unterschied" sagen und damit jeden Erhaltungsverlust
durchwinken.

### 1.5 Multiplizität

Ziel **und** Transfer werden gleichzeitig behauptet. Ohne Korrektur ist die
Wahrscheinlichkeit, dass eines davon zufällig die Linie überschreitet,
merklich höher als das nominale α. Holm-Abwärtsverfahren über die
Verbesserungsfamilie; der Erhalt ist eine Nebenbedingung und gehört nicht in
diese Familie.

### 1.6 Teststärke

```
n_erforderlich = ((z_{1−α/2} + z_{1−β}) · sd_d / Δ)²
MDE(n)          = (z_{1−α/2} + z_{1−β}) · sd_d / √n
```

`sd_d` aus den beobachteten gepaarten Differenzen; solange keine Daten
vorliegen, aus der Diskordanzrate: `sd_d = √(π_d − Δ²)`.

Das ist die praktisch wichtigste Zahl des ganzen Aufbaus. `python run.py power
runs/<id>` beantwortet aus Arm A: welchen Effekt können diese Bestände
überhaupt zeigen, und was wäre nötig. Für die Beispielwerte des Plans
(60 verdeckte Zielaufgaben, drei Wiederholungen, realistische Streuung) liegt
der kleinste nachweisbare Effekt bei etwa 13 Prozentpunkten — die Schwelle des
Plans liegt bei 5. Diese Lücke ist keine Kleinigkeit; sie zu kennen, bevor GPU-
Stunden fließen, ist der Sinn der Übung. Die Schwelle zu senken, statt die
Bestände zu vergrößern, wäre Selbsttäuschung.

### 1.7 Bayes'sche Sicht

Dirichlet-Posterior über die 2×2-Tabelle (Verluste, Gewinne, Bindungen), daraus
`P(Δ > Schwelle)` per Monte Carlo. Beantwortet direkt die Frage, die ein Mensch
beim Behalten eines Adapters stellt. Steht **neben** dem frequentistischen Test,
nicht an seiner Stelle.

---

## 2. Die Entscheidungskaskade

Geordnet, erste zutreffende Regel gewinnt. Jede Regel liefert Begründungscodes.
Vollständig in `algorithms/decision.py`.

| # | Regel | Status | Code |
|---|---|---|---|
| 0 | Leckage oder Vorregistrierungsbruch | `REVISE_DATA` + ungültig | `DATA_LEAKAGE`, `PREREGISTRATION_MISMATCH` |
| 1 | Erhalt fällt über die Marge und Nicht-Unterlegenheit scheitert | `ROLLBACK` | `RETENTION_LOSS` |
| 1 | Zielkompetenz signifikant schlechter | `ROLLBACK` | `TARGET_REGRESSION` |
| 2 | MDE > gefordertes Δ und \|Δ\| < MDE | `INCONCLUSIVE` | `UNDERPOWERED` |
| 3 | Streuung oder Kippraten über der Grenze | `INCONCLUSIVE` | `UNSTABLE_MEASUREMENT` |
| 4 | Memorisierung oder Duplikatanteil über der Grenze | `REVISE_DATA` | `MEMORISATION`, `DATASET_REDUNDANCY` |
| 5 | Ziel **und** Transfer über Schwelle, signifikant nach Holm, Erhalt nicht unterlegen | `ACCEPT` | `TARGET_AND_TRANSFER_GAIN` |
| 6 | Richtung stimmt, Validierungsverlust fällt noch | `REPEAT` | `POSITIVE_TREND_UNDERDOSED` |
| 7 | Ursache = Daten / Training / Messung / Kapazität | `REVISE_DATA` / `REVISE_TRAINING` / `INCONCLUSIVE` | `CAUSE_*` |
| — | nichts trifft | `INCONCLUSIVE` | `NO_DOMINANT_CAUSE` |

Warum die Reihenfolge so ist:

* **Integrität vor allem.** Ein perfektes Ergebnis mit Leckage ist kein
  Ergebnis. Der Test dazu prüft genau das.
* **Verschlechterung vor Teststärke.** Ein Schaden, der sichtbar ist, muss
  gehandelt werden, auch wenn der Gewinn nicht messbar wäre.
* **Teststärke vor Akzeptanz.** Sonst wird eine glückliche Ziehung zum Befund.
* **Memorisierung vor Akzeptanz.** Sie fällt genau dann auf, wenn die Zahlen am
  besten aussehen.

`ACCEPT` verlangt zusätzlich Signifikanz nach Korrektur, nicht nur ein Δ über
der Schwelle. `assess()` ist eine reine Funktion und speichert eine Prüfsumme
ihrer Eingaben; dieselbe Eingabe ergibt immer dieselbe Entscheidung.

---

## 3. Ursachenzuordnung (§11 A–D)

Für jede der vier Klassen eine Liste **weicher Indikatoren**. Ein Indikator
bildet ein Signal über eine Logistik auf einer vorregistrierten Schwelle ab, so
dass ein Wert knapp jenseits der Linie wenig und ein Wert weit jenseits fast
vollständig beiträgt — keine Kanten.

```
Aktivierung = σ( ±(x − Schwelle) / Breite )
Punktzahl_c = Σ_i w_i · Aktivierung_i / Σ_i w_i        (nur beobachtete Signale)
Posterior   = softmax(Punktzahl / T),  T = 0,55
```

Die Normierung auf das *beobachtete* Gewicht ist wichtig: eine Ursache wird
nicht dafür bestraft, dass ein Backend ein Signal nicht liefern konnte.

Kernindikatoren:

| Klasse | Was sie verrät |
|---|---|
| **Daten** | Trainingsverlust fällt, Trainingsbeispiele werden deutlich besser gelöst, Transfer bleibt aus, Entwicklungsbestand steigt stärker als der verdeckte, Memorisierung hoch, Duplikatanteil hoch |
| **Training** | Trainingsverlust bewegt sich kaum, selbst die Trainingsbeispiele werden nicht besser, Gradientennormen instabil |
| **Messung** | Bestehensquote schwankt zwischen Läufen, viele Items kippen, MDE über der Zielschwelle, Lehrerurteil widerspricht der Ausführung, wenige Items tragen das Ergebnis |
| **Kapazität** | mehrere wirklich verschiedene Datenstrategien und Trainingskonfigurationen erschöpft, Teilfähigkeiten steigen, die Zielkombination nicht, aufeinanderfolgende Fehlschläge |

Zwei Eigenschaften mit Absicht:

* **Sie darf sich verweigern.** Liegen die beiden besten Ursachen unter
  `min_margin` (0,15) auseinander oder sind zu wenige Indikatoren aktiv, lautet
  die Antwort `undetermined`. Die Kaskade darf dann nicht handeln, sondern muss
  die Messung verbreitern.
* **Jede Behauptung bringt ihre Belege mit.** `evidence` listet die einzelnen
  Aktivierungen mit Beitrag — dieselbe Regel, die §7.1 den Lehrermodellen
  auferlegt, gilt für den Schätzer selbst.

`train_fit_delta` — wie viel besser der Schüler *seine eigenen
Trainingsbeispiele* danach löst — ist die informativste einzelne Größe für die
Unterscheidung Daten/Training. Sie wird gemessen, indem die Trainingsbeispiele
mit Selbsttest in bewertbare Aufgaben umgewandelt werden.

---

## 4. Anpassung: der nächste Schritt

Vier Schichten, jede mit ihrer Zuständigkeit.

### 4.1 Leiter (Runden 1–2)

Ein vorregistriertes, raumfüllendes Startdesign aus drei Sprossen. Ein
Surrogatmodell auf zwei Punkten ist schlechter als ein guter Prior; die Sprossen
spannen den Raum absichtlich weit.

### 4.2 Regelschicht mit Unterraumsperre

Die diagnostizierte Ursache schaltet frei, **welche Koordinaten sich bewegen
dürfen**:

| Entscheidung / Ursache | freigegeben | Begründung |
|---|---|---|
| `REPEAT` | Training | Datensatz behalten, Intervention verlängern |
| `ROLLBACK` | Training | erst die Dosis senken |
| Ursache Daten | Daten | Lernrate anzufassen beantwortet die Frage nicht |
| Ursache Training | Training | eine andere Mischung beantwortet die Frage nicht |
| Ursache Messung | *keine* | Konfiguration einfrieren, Wiederholungen erhöhen |
| Ursache Kapazität | Daten | Fähigkeit zerlegen, leichteres Zwischenziel |

Das ist die eigentliche Kopplung zwischen Diagnose und Suche, und sie hält den
Versuch interpretierbar: im Bericht steht, welche Koordinate sich bewegt hat und
warum.

### 4.3 Bayes'sche Optimierung mit Nebenbedingung (ab Runde 3)

* **Suchraum** (10 Dimensionen, auf den Einheitswürfel abgebildet):
  Datensatzgröße, drei Stick-Breaking-Anteile der Zusammensetzung,
  Schwierigkeitszentrum und -breite, log₁₀-Lernrate, Epochen, log₂-Rang,
  Alpha/Rang-Verhältnis.
* **Zielgröße**: `w_target · Δ Ziel + w_transfer · Δ Transfer` (Standard 0,5/0,5).
* **Nebenbedingung**: `Δ Erhalt ≥ −Marge`, modelliert von einem **zweiten** GP.
* **Kern**: Matérn 5/2, nicht quadratisch-exponentiell. Die Antwort eines
  Trainingslaufs auf seine Hyperparameter ist nicht unendlich glatt; ein
  RBF-Kern würde aus vier Punkten viel zu zuversichtlich extrapolieren.
* **Hyperparameter**: Gitterschätzung über die logarithmische marginale
  Likelihood. Bei n ≤ 50 kostet das nichts und ist prüfbar.
* **Akquisition**: `EI(x) · P(Erhalt(x) ≥ −Marge)`.
* **Kandidaten**: deterministische Halton-Folge innerhalb der Trust-Region,
  plus explizite Ein-Koordinaten-Schritte, damit der Bericht „genau die
  Lernrate wurde geändert" sagen kann.
* **Vertrauensprüfung**: Leave-one-out-RMSE. Erklärt das Surrogat weniger als
  einen festgelegten Anteil der beobachteten Spannweite, wird es nicht benutzt
  und die Regelschicht übernimmt. Ein Surrogat, das nichts weiß, darf nicht
  führen.

### 4.4 Trust-Region (TuRBO-Art)

Radius wächst nach zwei Erfolgen, halbiert sich nach zwei Fehlschlägen, und
startet neu statt auf null zu kollabieren. Verhindert, dass eine einzelne
glückliche Runde die Suche durch den Raum wirft.

### 4.5 Thompson-Sampling über Lehrstrategien

Die Strategie ist kategorial und gehört nicht in den GP.
Normal-Inverse-Gamma-Posterior pro Strategie:

```
σ² ~ InvGamma(a, b),   μ ~ N(m, σ²/κ)
```

Der Prior ist so gewählt, dass eine einzelne Beobachtung wirkt, ohne die Wahl
zu bestimmen — bei fünf Runden ist beides nötig.

### 4.6 Zielwahl über ein Fähigkeitsmodell

* **Rasch (1PL)**, gemeinsame Maximum-Likelihood mit Ridge-Strafe, Newton-
  Schritte. Kalibriert die Aufgabenbank **einmal**; danach wird pro Runde nur
  noch die Fähigkeit θ auf derselben Skala geschätzt. Ohne Verankerung bedeutet
  „+0,4 Logits" zwischen zwei Runden nichts.
* **2PL** erst ab fünf Respondenten. Vorher ist die Trennschärfe nicht
  identifizierbar, und sie zu schätzen erfindet Struktur. Der Code sagt das im
  Ergebnis (`notes`) statt es zu verschweigen.
* **Zone der nächsten Entwicklung**: der Schwierigkeitsbereich, in dem die
  Erfolgswahrscheinlichkeit zwischen `p_low` und `p_high` (0,25–0,55) liegt:

  ```
  b ∈ [ θ − logit(p_high),  θ − logit(p_low) ]
  ```

  Aufgaben, die der Schüler fast immer löst, lehren nichts; Aufgaben, die er nie
  löst, auch nicht. Das Mittel dieses Bandes ist die Zielschwierigkeit der
  nächsten Runde und überschreibt die Suche auf dieser Achse.

### 4.7 Fehlercluster-Priorisierung

Merkmalsvektor pro Fehlschlag: kategorisierte Fehlerklasse, entwichener
Ausnahmetyp, Muster der gebrochenen Tests, Differenz der AST-Knotenprofile
zwischen Schülerantwort und Referenz. Agglomerative Clusterung mit
Average-Linkage auf Kosinusdistanz — agglomerativ und nicht k-Means, weil die
Anzahl der Fehlermodi genau das ist, was man vorher nicht weiß.

```
Priorität = wilson_oben(Fehlerrate) · Schwere · (1 − Abdeckung)
            · (1 − Sättigung) · Aktualität
```

`wilson_oben` statt der rohen Rate: ein Cluster, der zweimal von drei Versuchen
auftrat, ist keine Gewissheit. `Abdeckung` und `Sättigung` kommen aus der
Historie, damit die Schleife nicht wiederholt, was schon gelehrt wurde und nicht
mehr anspricht.

---

## 5. Datenqualität

### 5.1 Fingerabdrücke

* **Oberfläche**: Token-Shingles (k = 5), MinHash (64 Permutationen), SimHash.
  Fängt Umformulierung und Kopie-mit-Änderung.
* **Struktur**: AST mit *lokal gebundenen* Namen auf Positionsplätze
  kanonisiert, Literale geleert. Fängt „gleiches Programm, andere Namen".

  Wichtig: nur gebundene Namen werden umbenannt. `int(x)` und `len(x)` sind
  verschiedene Programme; würden auch geladene Namen umbenannt, kollabierten sie
  auf denselben Fingerabdruck und ein Viertel eines vielfältigen Datensatzes
  sähe wie Duplikate aus.
* Alles über blake2b mit explizitem Salz, damit Signaturen prozess- und
  versionsstabil sind — `hash()` ist es nicht.

### 5.2 Near-Duplicate-Erkennung

Gebänderte LSH über MinHash-Signaturen, dazu exakte und AST-Gleichheit, und
Union-Find zum Zusammenführen. Kosten etwa linear statt quadratisch.

Berichtete Größen:

```
größter_Cluster_Anteil
Duplikatanteil
mittlere paarweise Ähnlichkeit
effektive Stichprobengröße = n − (Clustermitglieder − Clusteranzahl)
```

**Die effektive Größe ist die Zahl, die in den Bericht gehört.** 48 Beispiele in
6 Clustern lehren keine 48 Dinge.

### 5.3 Kontamination

Vier Detektoren gegen die geschützten Bestände: exakt, AST, MinHash/Shingle-
Ähnlichkeit, **asymmetrische Containment-Prüfung**. Letztere fängt das kurze
Trainingsbeispiel, das wörtlich in einer langen Testaufgabe steckt — dort bleibt
der Jaccard-Index klein und würde es durchwinken.

Zwei Schweregrade:

* **verdeckter Bestand: blockierend.** Ein wörtliches Duplikat oder ein
  systemischer Überlappungsanteil über der Grenze macht die Runde ungültig.
  Ein einzelnes strukturgleiches Beispiel wird entfernt und protokolliert —
  ein Lehrer, der den Bestand nie gesehen hat, kann trotzdem auf die kanonische
  Lösung kommen.
* **Entwicklungsbestand: beratend.** Die Lehrer dürfen dessen Ergebnisse sehen;
  eine Überlappung kostet diesen Bestand seine Unabhängigkeit, berührt aber die
  verdeckte Messung nicht.

### 5.4 Auswahl unter Quoten

Zielfunktion als Summe dreier monoton submodularer Terme:

```
F(S) = w_r · Σ_v max_{s∈S} sim(v,s)          Repräsentativität (Facility Location)
     + w_d · Σ_l gewicht(l) · √count_l        Schwierigkeitsabdeckung
     + w_c · Σ_k √count_k                     Clusterabdeckung
     + w_q · Qualität − λ · Redundanz
```

Greedy-Maximierung einer monotonen submodularen Funktion unter einem
Partitionsmatroid (die Quoten pro Beispieltyp) ist eine ½-Approximation. Der
praktische Wert liegt weniger in der Garantie als in der Nachvollziehbarkeit:
jeder Zug protokolliert seinen Grenzzuwachs.

`max_min_diversify` (Farthest-Point-Traversal) steht daneben für den Fall, dass
das Ziel ausdrücklich „keine zwei ähnlichen Beispiele" ist statt „den Raum
abdecken".

### 5.5 Curriculum-Reihenfolge

Deterministisch: Blöcke aufsteigender Schwierigkeit, Beispieltypen innerhalb
jedes Blocks verschränkt, eine gespreizte Wiederholung der schwersten Stufe am
Ende. Verschränkte Übung ist der Effekt, der auch bei 40 Beispielen noch etwas
bringt.

---

## 6. Schutz vor Selbsttäuschung

### 6.1 Memorisierungsscore

Pro Antwort die maximale n-Gramm-Containment (n = 8) gegen alle Trainingsziele
plus AST-Identität. Gemeldet werden Mittelwert, Kopierrate und struktureller
Kopieranteil. Der nützlichste Wächter, weil er genau dann auslöst, wenn die
Zahlen am besten aussehen.

### 6.2 Lehrer-Kalibrierung

Lehrerurteile gegen die tatsächliche Ausführung: Cohens κ, balancierte
Genauigkeit, Brier-Score wenn Konfidenzen vorliegen. Daraus ein Gewicht
`max(0, κ)`. Unter `min_kappa` werden die Urteile dieses Lehrers nicht als
Evidenz verwendet — nur seine Vorschläge. §17 Regel 5 in ausführbarer Form.

### 6.3 Entscheidende Items

Kleinste Itemmenge, deren Entfernung den Effekt unter einen Anteil seines Werts
drückt. Ein Anteil über etwa einem Viertel heißt: die Runde hat drei Aufgaben
gemessen, keine Fähigkeit.

### 6.4 Reißleine gegen verdeckte Daten

`LeakGuard` ist keine Kennzahl, sondern eine Reißleine. Aus dem verdeckten
Bestand werden 8-Gramme aufgebaut und um alles bereinigt, was in den sichtbaren
Beständen ebenfalls vorkommt — ohne diese Subtraktion würde gemeinsamer
Standardtext („def normalise(value): try:") ständig auslösen, und die Reißleine
wäre binnen eines Tages abgeschaltet. So sterben Sicherheitsvorrichtungen.

Jeder Prompt an ein Lehrermodell läuft durch `assert_clean`. Ein Treffer wirft
`HiddenPoolLeak`, **bevor** die Anfrage den Prozess verlässt. §17 Regel 1 wird
damit eine mechanische Garantie statt einer Aussage über die Sorgfalt des
Prompt-Baus.

### 6.5 Vorregistrierung

Schwellen, Bestandsgrößen, Bestandsprüfsummen, Seeds und der Ausgangscheckpoint
werden vor Runde 1 einmal geschrieben und gehasht. Jede Runde rechnet nach; eine
Abweichung setzt `PREREGISTRATION_MISMATCH` und macht die Runde ungültig. Kein
Absturz — ein still scheiterndes Wächteramt ist schlimmer als ein laut
scheiterndes, aber ein Absturz verleitet dazu, die Datei zu löschen.

### 6.6 Hashkette der Artefakte

Jeder Artefaktschreibvorgang hängt eine Zeile an `manifest.jsonl` mit dem
SHA-256 des Artefakts **und** dem Hash des vorigen Eintrags. `verify`
rechnet die Kette und alle Prüfsummen nach. Eine nachträglich geänderte oder
gelöschte Runde erscheint als gebrochenes Glied, nicht als plausible Historie.

### 6.7 Behauptungsmatrix

Aus den Zahlen erzeugt, nicht geschrieben. Jede Behauptung erhält den Status,
den die Statistik trägt (`Supported for the tested configuration`,
`Not supported`, `Not claimed`) und eine zulässige Formulierung. Ohne
Wiederholung weigert sie sich, Stabilität zu behaupten. Eine handgeschriebene
Matrix driftet von den Zahlen weg; eine erzeugte kann es nicht.

---

## 7. Was hier nicht behauptet wird

* Die Gewichte der Ursachenzuordnung sind gesetzt, nicht gelernt. Sie sind
  vorregistriert und konfigurierbar; sie sind eine Hypothese über
  Fehlersymptome, keine kalibrierte Wahrscheinlichkeit.
* Die Bayes'sche Optimierung arbeitet bei fünf Runden nahe der Grenze des
  Sinnvollen. Deshalb die Vertrauensprüfung, die Trust-Region und der Rückfall
  auf Regeln.
* Das simulierte Trainings-Backend ist eine Testwelt für diese Algorithmen. Dass
  die Vorschlagslogik dort in die richtige Richtung läuft, sagt nichts darüber,
  wie ein echtes 0,5-B-Modell auf LoRA reagiert.
* Die MDE-Rechnung ist eine Normalapproximation. Sie ist grob und in der
  Richtung verlässlich; sie ist keine exakte Teststärke.
