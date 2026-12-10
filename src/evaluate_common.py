"""Evaluiert COCO- und VisDrone-Modelle auf VisDrone-val in einem gemeinsamen Klassenraum.

COCO-Modelle kennen VisDrone-Klassen wie "van" oder "tricycle" nicht. Für einen fairen
Vergleich (Zero-Shot gegen Fine-Tuning) werden Ground Truth und Vorhersagen auf sechs
gemeinsame Klassen abgebildet.

Beispiel:
    python src/evaluate_common.py --weights yolo11s.pt
    python src/evaluate_common.py --weights runs/yolo11s_640/weights/best.pt
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

COMMON = ["person", "bicycle", "car", "truck", "bus", "motor"]

# VisDrone-Klasse -> gemeinsame Klasse. tricycle und awning-tricycle haben kein
# Gegenstück in COCO und werden weggelassen.
FROM_VISDRONE = {
    "pedestrian": "person",
    "people": "person",
    "bicycle": "bicycle",
    "car": "car",
    "van": "car",
    "truck": "truck",
    "bus": "bus",
    "motor": "motor",
}
FROM_COCO = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motor",
}


def lookup(names, mapping):
    """Tensor: Klassen-ID im Quellraum -> ID im gemeinsamen Raum, -1 = weglassen."""
    table = torch.full((len(names),), -1, dtype=torch.long)
    for idx, name in names.items():
        if name in mapping:
            table[idx] = COMMON.index(mapping[name])
    return table


class CommonClassValidator(DetectionValidator):
    """Wie die Standard-Validierung, aber mit Abbildung auf die gemeinsamen Klassen."""

    def init_metrics(self, model):
        super().init_metrics(model)
        source = FROM_COCO if "motorcycle" in model.names.values() else FROM_VISDRONE
        self.pred_lut = lookup(model.names, source).to(self.device)
        self.gt_lut = lookup(self.data["names"], FROM_VISDRONE).to(self.device)

        names = dict(enumerate(COMMON))
        self.names = self.metrics.names = self.confusion_matrix.names = names
        self.nc = self.confusion_matrix.nc = len(COMMON)
        self.confusion_matrix.matrix = self.confusion_matrix.matrix[: self.nc + 1, : self.nc + 1]

    def postprocess(self, preds):
        # NMS nur über relevante Klassen, damit andere keine max_det-Plätze belegen
        self.args.classes = (self.pred_lut >= 0).nonzero().flatten().tolist()
        try:
            return super().postprocess(preds)
        finally:
            self.args.classes = None

    def _prepare_batch(self, si, batch):
        pbatch = super()._prepare_batch(si, batch)
        cls = self.gt_lut[pbatch["cls"].long()]
        keep = cls >= 0
        pbatch["cls"] = cls[keep].float()
        pbatch["bboxes"] = pbatch["bboxes"][keep]
        return pbatch

    def _prepare_pred(self, pred):
        cls = self.pred_lut[pred["cls"].long()]
        pred = {k: v[cls >= 0] for k, v in pred.items()}
        cls = cls[cls >= 0]
        # Zusammengelegte Klassen (z. B. car und van) können dasselbe Objekt doppelt melden
        keep = batched_nms(pred["bboxes"], pred["conf"], cls, self.args.iou)
        pred = {k: v[keep] for k, v in pred.items()}
        pred["cls"] = cls[keep].float()
        return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", default="VisDrone.yaml")
    parser.add_argument("--max-det", type=int, default=902)
    parser.add_argument("--out", default="results/metrics_common.csv")
    args = parser.parse_args()

    m = YOLO(args.weights).val(
        validator=CommonClassValidator,
        data=args.data,
        split="val",
        imgsz=args.imgsz,
        max_det=args.max_det,
        plots=False,
    )

    row = {
        "weights": args.weights,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "mAP50": m.box.map50,
        "mAP50-95": m.box.map,
        "ms_inference": m.speed["inference"],
    }
    for i, idx in enumerate(m.box.ap_class_index):
        row[f"AP50_{COMMON[int(idx)]}"] = m.box.ap50[i]
        row[f"AP_{COMMON[int(idx)]}"] = m.box.ap[i]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(df.T)


if __name__ == "__main__":
    main()
