# Projektplan und Arbeitsanweisungen

Diese Datei hält fest, was wir geplant haben. Sie gilt für das Team und für KI-Assistenten, die im Repo arbeiten.

## Rahmen

- Projekt im Modul **Computer Vision in AI**, der Rahmen ist recht offen.
- Gewähltes Thema: **Object Detection**.
- Datensatz: [VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset), davon nur **VisDrone-DET** (kein Video, kein Tracking).
- Arbeitssprache: Deutsch (Schweizer Schreibweise, ohne ß). Code-Bezeichner dürfen Englisch sein.

## Use-Case

**Verkehrsmonitoring aus der Luft** mit Drohnenaufnahmen:

- Fahrzeuge zählen und klassifizieren
- Verkehrsdichte und Staus erkennen
- Fussgänger, Velos und Motorräder separat auswerten (die schwierigsten und für die Sicherheit relevantesten Klassen)

## Fragestellung

Wie gut eignen sich aktuelle Objektdetektoren für Verkehrsmonitoring aus der Drohnenperspektive, und was bringt Fine-Tuning auf VisDrone?

## Entscheidung: Fine-Tuning und Modellvergleich

- Nur Modelle vergleichen wäre schnell, aber oberflächlich (nur Zahlen).
- Nur Fine-Tuning hätte keinen Kontext.
- Beides zusammen ergibt eine klare Erzählung: Baseline, Fine-Tuning, Vergleich, Optimierung für kleine Objekte, Fehleranalyse.

**Warum VisDrone:** Die Objekte sind winzig, dicht gepackt, oft verdeckt und von oben aufgenommen. Auf COCO vortrainierte Modelle tun sich damit schwer. Es ist zudem ein anerkannter Benchmark, Ergebnisse lassen sich also mit der Literatur vergleichen.

## Datensatz

10 Klassen: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.

| Split | Bilder |
|---|---|
| train | 6471 |
| val | 548 |
| test-dev | 1610 |

Ultralytics lädt ihn über `VisDrone.yaml` automatisch herunter. Datensätze und Gewichte werden nicht committet.

## Plan

1. **Daten ansehen (EDA):** Objektgrössen, Klassenverteilung, Beispielbilder.
2. **Baseline:** COCO-vortrainierte Modelle ohne Training auf VisDrone testen (Domain-Gap). Braucht ein Klassen-Mapping von COCO auf VisDrone.
3. **Fine-Tuning** auf VisDrone-DET.
4. **Modellvergleich:** kleines und grösseres YOLO sowie RT-DETR. Messen: mAP50, mAP50-95, Speed, Modellgrösse.
5. **Kleine Objekte verbessern:** höhere Auflösung (1280 statt 640), SAHI (Slicing Aided Hyper Inference), Augmentation.
6. **Fehleranalyse:** mAP pro Klasse, Fehler bei kleinen, verdeckten und dichten Objekten, mit Beispielbildern.
7. **Bericht und Präsentation.**

## Experimente

| Modell | imgsz | Config |
|---|---|---|
| YOLO11s (COCO, zero-shot) | 640 | fehlt noch |
| YOLO11s | 640 | `configs/yolo11s_640.yaml` |
| YOLO11s | 1280 | `configs/yolo11s_1280.yaml` |
| YOLO11m | 1280 | fehlt noch |
| RT-DETR-L | 640 | `configs/rtdetr_l_640.yaml` |
| Bestes Modell + SAHI | offen | Eval-Skript fehlt noch |

Ergebnisse kommen in die Tabelle in der `README.md`.

## Stand

- Repo-Gerüst steht: `configs/`, `src/`, `notebooks/`, `results/`, `docs/`.
- Die Skripte sind nur auf Syntax geprüft und **noch nie ausgeführt**.

## Offene Punkte

- [ ] Klassen-Mapping und Skript für die Zero-Shot-Baseline
- [ ] SAHI-Evaluation mit mAP (`src/predict_sahi.py` visualisiert bisher nur ein Einzelbild)
- [ ] Config für YOLO11m bei 1280
- [ ] Skripte erstmals mit GPU testen
- [ ] Zeitplan und Aufgabenverteilung
- [ ] Teamnamen in der README eintragen

## Hinweise

- Hohe Auflösung braucht viel GPU-Speicher. Bei wenig VRAM: kleinere Batch-Grösse, kleineres Modell oder Google Colab.
- Für faire Vergleiche gleiche Splits, gleichen Seed und gleiche Auswertung verwenden und Abweichungen notieren.

## Erwogene Alternativen

- **Verkehrssicherheit für Fussgänger, Velos, Motorräder:** teilweise in den Use-Case übernommen.
- **Crowd- und Event-Monitoring:** verworfen, schwächere Datenlage.
- **Edge-Deployment auf der Drohne:** nicht Hauptfokus. Speed und Modellgrösse messen wir trotzdem.
