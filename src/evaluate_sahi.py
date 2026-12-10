"""Evaluiert ein Modell mit SAHI-Slicing auf VisDrone-val (mAP wie in evaluate.py).

Die Metrik kommt aus dem Ultralytics-Validator, nur die Vorhersagen stammen von SAHI.
Dadurch sind die Zahlen direkt mit evaluate.py und evaluate_common.py vergleichbar.

Beispiele:
    python src/evaluate_sahi.py --weights runs/yolo11s_640/weights/best.pt --imgsz 640
    python src/evaluate_sahi.py --weights runs/yolo11s_1280/weights/best.pt --imgsz 1280 --slice 640
    python src/evaluate_sahi.py --weights yolo11s.pt --common     # 6 gemeinsame Klassen
    python src/evaluate_sahi.py --weights runs/yolo11s_640/weights/best.pt --slice 0   # Gegenprobe ohne Slicing
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

from evaluate_common import COMMON, CommonClassValidator


class SahiMixin:
    """Ersetzt die Modell-Vorhersagen des Validators durch SAHI-Vorhersagen."""

    sahi_model = None
    sahi_cfg = {}
    sahi_stats = {"seconds": 0.0, "images": 0}  # Klassenattribut: der Validator wird intern erzeugt

    def preprocess(self, batch):
        self._batch = super().preprocess(batch)
        return self._batch

    def postprocess(self, preds):
        cfg, batch, out = self.sahi_cfg, self._batch, []
        for si, im_file in enumerate(batch["im_file"]):
            t0 = time.perf_counter()
            if cfg["slice"] > 0:
                result = get_sliced_prediction(
                    im_file,
                    self.sahi_model,
                    slice_height=cfg["slice"],
                    slice_width=cfg["slice"],
                    overlap_height_ratio=cfg["overlap"],
                    overlap_width_ratio=cfg["overlap"],
                    postprocess_type=cfg["postprocess"],
                    postprocess_match_metric=cfg["metric"],
                    postprocess_match_threshold=cfg["match_threshold"],
                    auto_slice_resolution=False,
                    verbose=0,
                )
            else:
                result = get_prediction(im_file, self.sahi_model, verbose=0)
            self.sahi_stats["seconds"] += time.perf_counter() - t0
            self.sahi_stats["images"] += 1

            objs = sorted(result.object_prediction_list, key=lambda o: -o.score.value)[: self.args.max_det]
            boxes = torch.tensor([o.bbox.to_xyxy() for o in objs], dtype=torch.float32).reshape(-1, 4)
            # Originalbild -> Eingabebild des Validators (Letterbox), wie in ops.scale_boxes, nur umgekehrt
            (gain_y, gain_x), (pad_x, pad_y) = batch["ratio_pad"][si]
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * gain_x + pad_x
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * gain_y + pad_y
            out.append(
                {
                    "bboxes": boxes.to(self.device),
                    "conf": torch.tensor([o.score.value for o in objs], dtype=torch.float32, device=self.device),
                    "cls": torch.tensor([o.category.id for o in objs], dtype=torch.float32, device=self.device),
                    "extra": torch.zeros(len(objs), 0, device=self.device),
                }
            )
        return out


class SahiValidator(SahiMixin, DetectionValidator):
    pass


class SahiCommonValidator(SahiMixin, CommonClassValidator):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640, help="Eingabegrösse des Modells pro Slice")
    parser.add_argument("--slice", type=int, default=640, help="Slice-Grösse in Pixeln, 0 = kein Slicing")
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--postprocess", default="GREEDYNMM", help="NMS, NMM, GREEDYNMM oder LSNMS")
    parser.add_argument("--metric", default="IOS", help="IOU oder IOS")
    parser.add_argument("--match-threshold", type=float, default=0.5)
    parser.add_argument("--common", action="store_true", help="6 gemeinsame Klassen wie evaluate_common.py")
    parser.add_argument("--data", default="VisDrone.yaml")
    parser.add_argument("--max-det", type=int, default=902)
    parser.add_argument("--iou", type=float, default=0.7, help="NMS-Schwelle pro Slice, wie in der Validierung")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="results/metrics_sahi.csv")
    args = parser.parse_args()

    validator = SahiCommonValidator if args.common else SahiValidator
    validator.sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.weights,
        confidence_threshold=0.001,
        device=args.device,
        image_size=args.imgsz,
    )
    # SAHI ruft model.predict() mit den Standardwerten auf (max_det=300, iou=0.45). Die Validierung nutzt
    # max_det=902 und iou=0.7, damit die Zahlen vergleichbar bleiben.
    validator.sahi_model.model.overrides.update(max_det=args.max_det, iou=args.iou)
    validator.sahi_cfg = {
        "slice": args.slice,
        "overlap": args.overlap,
        "postprocess": args.postprocess,
        "metric": args.metric,
        "match_threshold": args.match_threshold,
    }

    m = YOLO(args.weights).val(
        validator=validator,
        data=args.data,
        split="val",
        imgsz=args.imgsz,
        max_det=args.max_det,
        iou=args.iou,
        plots=False,
    )

    names = dict(enumerate(COMMON)) if args.common else m.names
    row = {
        "weights": args.weights,
        "imgsz": args.imgsz,
        "slice": args.slice,
        "overlap": args.overlap,
        "postprocess": f"{args.postprocess}/{args.metric}/{args.match_threshold}",
        "klassen": len(names),
        "mAP50": m.box.map50,
        "mAP50-95": m.box.map,
        "ms_pro_bild": 1000 * SahiMixin.sahi_stats["seconds"] / max(SahiMixin.sahi_stats["images"], 1),
    }
    for i, idx in enumerate(m.box.ap_class_index):
        row[f"AP50_{names[int(idx)]}"] = m.box.ap50[i]
        row[f"AP_{names[int(idx)]}"] = m.box.ap[i]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(df.T)


if __name__ == "__main__":
    main()
