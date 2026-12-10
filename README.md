# aerial-traffic-monitor

> Small object detection for aerial traffic monitoring: fine-tuning and comparing YOLO and RT-DETR on VisDrone.

Projekt im Modul **Computer Vision in AI**.

## Fragestellung

Wie gut eignen sich aktuelle Objektdetektoren für Verkehrsmonitoring aus der Drohnenperspektive, und was bringt Fine-Tuning auf VisDrone? Welche Massnahmen helfen bei sehr kleinen Objekten?

## Datensatz

[VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset): Drohnenaufnahmen mit 10 Klassen (pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor).
Ultralytics lädt den Datensatz beim ersten Training automatisch über `VisDrone.yaml` herunter.

| Split | Bilder |
|---|---|
| train | 6471 |
| val | 548 |
| test-dev | 1610 |

## Vorgehen

1. **Baseline**: COCO-vortrainierte Modelle ohne Fine-Tuning (Domain-Gap zeigen)
2. **Fine-Tuning** auf VisDrone-DET
3. **Modellvergleich**: YOLO (klein/gross) vs. RT-DETR (mAP, Speed, Modellgrösse)
4. **Kleine Objekte**: höhere Auflösung (1280), SAHI-Slicing, Augmentation
5. **Fehleranalyse**: mAP pro Klasse, typische Fehlerfälle, Beispielbilder

## Struktur

```
configs/     Experiment-Konfigurationen (YAML)
src/         Skripte: train.py, evaluate.py, evaluate_common.py, evaluate_sahi.py, predict_sahi.py
notebooks/   Exploration (EDA, Visualisierung)
results/     Metriken (CSV) und Plots
docs/        Notizen, Bericht
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

GPU-PyTorch ggf. separat nach [pytorch.org](https://pytorch.org/get-started/locally/) installieren.

## Benutzung

```bash
# Training (Config aus configs/)
python src/train.py --config configs/yolo11s_640.yaml

# Evaluation -> results/metrics.csv
python src/evaluate.py --weights runs/yolo11s_640/weights/best.pt --imgsz 640

# Vergleich mit COCO-Modellen (6 gemeinsame Klassen) -> results/metrics_common.csv
python src/evaluate_common.py --weights yolo11s.pt

# Auswertung mit SAHI-Slicing -> results/metrics_sahi.csv
python src/evaluate_sahi.py --weights runs/yolo11s_1280/weights/best.pt --imgsz 1280 --slice 640

# Inferenz mit SAHI-Slicing
python src/predict_sahi.py --weights runs/yolo11s_640/weights/best.pt --source path/to/image.jpg
```

## Experimente

| Modell | imgsz | mAP50 | mAP50-95 | ms/Bild | Notiz |
|---|---|---|---|---|---|
| YOLO11s (COCO, zero-shot) | 640 | 0.226 | 0.133 | 1.9 | Baseline, nur 6 gemeinsame Klassen (siehe unten) |
| YOLO11s | 640 | 0.395 | 0.229 | 2.5 | 19 MB, bestes Modell aus Epoche 69 |
| YOLO11s | 1280 | 0.545 | 0.336 | 5.4 | 19 MB, bestes Modell aus Epoche 48 |
| YOLO11m | 1280 | | | | |
| RT-DETR-L | 640 | | | | |
| Bestes Modell + SAHI | 1280 | 0.547 | 0.332 | 278 | nur mit der Kontrolle in der SAHI-Tabelle vergleichbar |

### Zero-Shot gegen Fine-Tuning (gemeinsame Klassen)

COCO und VisDrone haben verschiedene Klassen. `src/evaluate_common.py` bildet beide auf sechs gemeinsame Klassen ab: person (pedestrian, people), bicycle, car (car, van), truck, bus, motor. tricycle und awning-tricycle fallen weg. Diese Werte sind nicht mit den 10-Klassen-Werten oben vergleichbar.

| Modell | imgsz | mAP50 | mAP50-95 | person | bicycle | car | truck | bus | motor |
|---|---|---|---|---|---|---|---|---|---|
| YOLO11s (COCO, zero-shot) | 640 | 0.226 | 0.133 | 0.257 | 0.032 | 0.529 | 0.127 | 0.277 | 0.136 |
| YOLO11s (fine-tuned) | 640 | 0.468 | 0.273 | 0.469 | 0.145 | 0.819 | 0.359 | 0.543 | 0.470 |
| YOLO11s (fine-tuned) | 1280 | 0.627 | 0.389 | 0.672 | 0.348 | 0.903 | 0.492 | 0.697 | 0.648 |

Die Spalten pro Klasse zeigen AP50.

### SAHI (Slicing)

`src/evaluate_sahi.py` schneidet jedes Bild in Ausschnitte (20 % Überlappung), lässt das Modell auf jedem laufen und fügt die Boxen wieder zusammen. Die mAP wird mit demselben Ultralytics-Code berechnet wie sonst, alle 10 Klassen.

**Nur Zeilen dieser Tabelle untereinander vergleichen.** SAHI sagt mit `model.predict` vorher, die normale Auswertung nutzt `multi_label`. Deshalb liegt schon der Lauf ohne Slicing rund 0.04 mAP50 unter den Werten oben.

| Modell | imgsz | Slice | mAP50 | mAP50-95 | ms/Bild |
|---|---|---|---|---|---|
| YOLO11s 640 | 640 | ohne (Kontrolle) | 0.355 | 0.210 | 39 |
| YOLO11s 640 | 640 | 640 | 0.442 | 0.257 | 228 |
| YOLO11s 640 | 640 | 320 | 0.421 | 0.242 | 526 |
| YOLO11s 1280 | 1280 | ohne (Kontrolle) | 0.507 | 0.316 | 46 |
| YOLO11s 1280 | 1280 | 640 | 0.547 | 0.332 | 278 |

ms/Bild ist die gesamte Zeit pro Bild inklusive SAHI-Python-Code und nicht mit der Spalte oben vergleichbar.

## To-do

- [x] Datensatz laden, EDA (Objektgrössen, Klassenverteilung)
- [x] Baseline evaluieren
- [ ] Fine-Tuning-Läufe
- [x] SAHI-Auswertung
- [ ] Fehleranalyse
- [ ] Bericht / Präsentation

## Team

- (Namen eintragen)
