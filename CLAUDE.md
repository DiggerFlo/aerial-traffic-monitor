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
| YOLO11s (COCO, zero-shot) | 640 | `src/evaluate_common.py` (kein Training) |
| YOLO11s | 640 | `configs/yolo11s_640.yaml` |
| YOLO11s | 1280 | `configs/yolo11s_1280.yaml` |
| YOLO11m | 1280 | fehlt noch |
| RT-DETR-L | 640 | `configs/rtdetr_l_640.yaml` |
| Bestes Modell + SAHI | 1280 | `src/evaluate_sahi.py` (kein Training) |

Ergebnisse kommen in die Tabelle in der `README.md`.

## Stand

- Repo-Gerüst steht: `configs/`, `src/`, `notebooks/`, `results/`, `docs/`.
- `train.py`, `evaluate.py` und `predict_sahi.py` liefen im Testlauf mit YOLO11s (1 Epoche, RTX 3090) durch.
- YOLO11s ist bei 640 und 1280 trainiert (beide mit Early Stopping), Ergebnisse stehen in der README.
- RT-DETR-L ist bei 640 trainiert (Early Stopping nach Epoche 93, bestes Modell aus Epoche 63, einmal unterbrochen und bei Epoche 55 fortgesetzt). Die Val-mAP schwankte beim Training stark.

## Offene Punkte

- [x] Klassen-Mapping und Skript für die Zero-Shot-Baseline
- [ ] `evaluate_common.py` unterstützt nur YOLO, für RT-DETR noch erweitern
- [x] SAHI-Evaluation mit mAP (`src/evaluate_sahi.py`)
- [ ] Config für YOLO11m bei 1280
- [x] Skripte erstmals mit GPU testen
- [ ] Zeitplan und Aufgabenverteilung
- [ ] Teamnamen in der README eintragen
- [x] Fehleranalyse (`src/error_analysis.py`, Ergebnisse in der README)

## Hinweise

- Commits: KI-Assistenten stehen nie als Author oder Co-Author drin. Jeder Commit endet mit `Co-Authored-By: WunderlinRaphael <262090358+WunderlinRaphael@users.noreply.github.com>`.
- Hohe Auflösung braucht viel GPU-Speicher. Bei wenig VRAM: kleinere Batch-Grösse, kleineres Modell oder Google Colab.
- Die Configs setzen `workers: 4`. Mit dem Standard (8) brach das Training unter Windows mit 32 GB RAM wegen Speichermangel ab. Bei 1280 braucht es `workers: 2`.
- Für faire Vergleiche gleiche Splits, gleichen Seed und gleiche Auswertung verwenden und Abweichungen notieren.
- Ausgewertet wird mit `max_det=902` (Maximum an Objekten pro Bild in train). RT-DETR-L liefert wegen seiner 300 Queries trotzdem höchstens 300 Erkennungen pro Bild.
- SAHI-Werte nur mit der Kontrolle ohne Slicing vergleichen, nicht mit `evaluate.py` (SAHI nutzt `model.predict`, ohne `multi_label`, das kostet rund 0.04 mAP50).
- Die Label-Konvertierung von Ultralytics verwirft die "ignored regions" von VisDrone. Unsere mAP-Werte sind deshalb nicht direkt mit der offiziellen VisDrone-Auswertung vergleichbar.

## Erwogene Alternativen

- **Verkehrssicherheit für Fussgänger, Velos, Motorräder:** teilweise in den Use-Case übernommen.
- **Crowd- und Event-Monitoring:** verworfen, schwächere Datenlage.
- **Edge-Deployment auf der Drohne:** nicht Hauptfokus. Speed und Modellgrösse messen wir trotzdem.
