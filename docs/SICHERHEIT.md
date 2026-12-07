# Sicherheit und Grenzen der Codeausführung

## Was die Sandbox tut

* eigener Prozess, keine Shell, `stdin` geschlossen, hartes Zeitlimit
* frisches temporäres Arbeitsverzeichnis pro Lauf, danach entfernt
* Umgebung bereinigt: alles mit `KEY`, `TOKEN`, `SECRET`, `PASSWORD`,
  `CREDENTIAL` oder `COOKIE` im Namen wird entfernt
* `CUDA_VISIBLE_DEVICES=-1`, damit ein zufälliger Import nicht den Speicher
  belegt, den der Trainingslauf braucht
* `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0`, `-I -S` (isoliert, ohne
  site-packages)
* POSIX-Ressourcengrenzen: Adressraum, CPU-Sekunden, Dateigröße,
  Prozessanzahl — wo die Plattform sie anbietet
* Ausgaben abgeschnitten, damit eine Endlosschleife mit `print` nicht die Platte
  füllt

Ein Test prüft, dass eine gesetzte `*_API_KEY`-Variable im Kindprozess nicht
sichtbar ist.

## Was die Sandbox nicht tut

Sie ist **kein Sicherheitssandkasten**. Der ausgeführte Code kommt von einem
Modell, das gebeten wurde, eine kleine Funktion zu reparieren — aber ein Modell
kann `shutil.rmtree` schreiben. Unter Windows fehlen die Ressourcengrenzen
ganz. Netzwerkzugriff wird nicht blockiert.

**Empfehlung:** Experimente in einem Container oder einer eigenen VM laufen
lassen. Der Aufwand ist einmalig und die Alternative ist, es genau einmal zu
bereuen.

## Was an Lehrermodelle gesendet wird

* Rundenkontext: Fehlercluster-Zusammenfassungen mit Anzahl, Schwere und
  entwichenen Ausnahmetypen, Fähigkeitsschätzung, Zielschwierigkeit, Quoten
* Für den Entwurf: keine Aufgabe aus einem geschützten Bestand
* Für die Kritik: die vorgeschlagenen Beispiele
* Jeder Prompt läuft vorher durch `LeakGuard.assert_clean`

Nicht gesendet werden: die verdeckten Aufgaben, ihre Lösungen, die einzelnen
Schülerantworten darauf, und die Referenzlösungen der Diagnoseaufgaben — ein
Lehrer, der die Referenz sieht, hört auf zu diagnostizieren und fängt an zu
kopieren.

## Netzwerk

Nur `127.0.0.1` für die lokalen Server, es sei denn, ein Mitglied ist bewusst
mit einer externen `base_url` konfiguriert. Der Provider führt kein Failover
aus: ein stillschweigend anderes Modell würde den Versuch entwerten.

## Daten auf der Platte

`runs/<id>/` enthält die vollständigen Prompts und Antworten. Wer Lehrermodelle
über eine externe Schnittstelle betreibt, sollte wissen, dass diese Artefakte
den Prompttext im Klartext enthalten.
