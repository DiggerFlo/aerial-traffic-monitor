"""Evaluiert ein Modell auf VisDrone-val und hängt die Ergebnisse an results/metrics.csv an.

Beispiel:
    python src/evaluate.py --weights runs/yolo11s_640/weights/best.pt --imgsz 640
"""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import RTDETR, YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", default="VisDrone.yaml")
    parser.add_argument("--out", default="results/metrics.csv")
    # VisDrone hat bis zu 902 Objekte pro Bild, der Ultralytics-Standard (300) wäre zu tief
    parser.add_argument("--max-det", type=int, default=902)
    args = parser.parse_args()

    is_detr = "rtdetr" in args.weights.lower()
    model = RTDETR(args.weights) if is_detr else YOLO(args.weights)
    m = model.val(data=args.data, split="val", imgsz=args.imgsz, max_det=args.max_det)

    row = {
        "weights": args.weights,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "mAP50": m.box.map50,
        "mAP50-95": m.box.map,
        "ms_inference": m.speed["inference"],
    }
    # mAP50-95 pro Klasse
    for idx, cls_map in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index]):
        row[f"AP_{m.names[int(idx)]}"] = cls_map

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(df.T)


if __name__ == "__main__":
    main()
