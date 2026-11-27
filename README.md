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
src/         Skripte: train.py, evaluate.py, predict_sahi.py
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

# Inferenz mit SAHI-Slicing
python src/predict_sahi.py --weights runs/yolo11s_640/weights/best.pt --source path/to/image.jpg
```

## Experimente

| Modell | imgsz | mAP50 | mAP50-95 | ms/Bild | Notiz |
|---|---|---|---|---|---|
| YOLO11s (COCO, zero-shot) | 640 | | | | Baseline, Klassen-Mapping nötig |
| YOLO11s | 640 | | | | |
| YOLO11s | 1280 | | | | |
| YOLO11m | 1280 | | | | |
| RT-DETR-L | 640 | | | | |
| Bestes Modell + SAHI | | | | | |

## To-do

- [ ] Datensatz laden, EDA (Objektgrössen, Klassenverteilung)
- [ ] Baseline evaluieren
- [ ] Fine-Tuning-Läufe
- [ ] SAHI-Auswertung
- [ ] Fehleranalyse
- [ ] Bericht / Präsentation

## Team

- (Namen eintragen)
