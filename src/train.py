"""Fine-Tuning eines Ultralytics-Modells (YOLO / RT-DETR) auf VisDrone.

Beispiel:
    python src/train.py --config configs/yolo11s_640.yaml
"""
import argparse

import yaml
from ultralytics import RTDETR, YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Pfad zur YAML-Config")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg.pop("model")
    model = RTDETR(model_name) if "rtdetr" in model_name.lower() else YOLO(model_name)
    model.train(project="runs", **cfg)


if __name__ == "__main__":
    main()
