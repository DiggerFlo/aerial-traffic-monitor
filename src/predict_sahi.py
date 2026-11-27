"""Inferenz mit SAHI-Slicing (bessere Erkennung kleiner Objekte).

Beispiel:
    python src/predict_sahi.py --weights runs/yolo11s_640/weights/best.pt --source bild.jpg
"""
import argparse

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="Bildpfad")
    parser.add_argument("--slice", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="results/sahi")
    args = parser.parse_args()

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.weights,
        confidence_threshold=args.conf,
        device=args.device,
    )
    result = get_sliced_prediction(
        args.source,
        model,
        slice_height=args.slice,
        slice_width=args.slice,
        overlap_height_ratio=args.overlap,
        overlap_width_ratio=args.overlap,
    )
    result.export_visuals(export_dir=args.out)
    print(f"{len(result.object_prediction_list)} Objekte erkannt, Visualisierung in {args.out}")


if __name__ == "__main__":
    main()
