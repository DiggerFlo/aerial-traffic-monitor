"""Fehleranalyse auf VisDrone-val: Wo übersehen die Modelle Objekte und was erkennen sie falsch?

Liest die originalen Annotationen aus dem VisDrone-Zip, weil nur dort die Verdeckung steht.
Vorhersagen in "ignored regions" zählen nicht als Fehlalarm.

Beispiel:
    python src/error_analysis.py
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import RTDETR, YOLO
from ultralytics.utils import SETTINGS

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
MODELS = {
    "YOLO11s 640": ("runs/yolo11s_640/weights/best.pt", 640),
    "YOLO11s 1280": ("runs/yolo11s_1280/weights/best.pt", 1280),
    "RT-DETR-L 640": ("runs/rtdetr_l_640/weights/best.pt", 640),
}
COLORS = ["#257de0", "#f47230", "#00b894"]
BEST = "YOLO11s 1280"
IOU_MATCH = 0.5

# Grösse = Wurzel der Boxfläche in Pixeln des Originalbilds
SIZE_BINS = [(0, 16, "< 16 px"), (16, 32, "16–32 px"), (32, 96, "32–96 px"), (96, 1e9, "> 96 px")]
OCC_BINS = [(0, 1, "keine"), (1, 2, "teilweise\n(bis 50 %)"), (2, 3, "stark\n(über 50 %)")]
DENSITY_BINS = [(0, 26, "1–25"), (26, 51, "26–50"), (51, 101, "51–100"), (101, 1e9, "> 100")]


def load_annotations(zip_path):
    """Pro Bild: Objekte (Boxen xyxy, Klasse, Verdeckung) und ignorierte Bereiche."""
    data = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if "/annotations/" not in name or not name.endswith(".txt"):
                continue
            rows = [line.split(",")[:8] for line in z.read(name).decode().split()]
            a = np.array(rows, dtype=float).reshape(-1, 8)
            a = a[(a[:, 2] > 0) & (a[:, 3] > 0)]
            boxes = a[:, :4].copy()
            boxes[:, 2:] += boxes[:, :2]
            valid = (a[:, 4] == 1) & (a[:, 5] >= 1) & (a[:, 5] <= 10)
            data[Path(name).stem] = {
                "boxes": boxes[valid],
                "cls": a[valid, 5].astype(int) - 1,
                "occ": a[valid, 7].astype(int),
                "ignore": boxes[~valid],
            }
    return data


def iou_matrix(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def predict(weights, imgsz, images):
    model = (RTDETR if "rtdetr" in weights else YOLO)(str(ROOT / weights))
    preds = {}
    for path in images:
        r = model.predict(str(path), imgsz=imgsz, conf=0.05, iou=0.7, max_det=902, verbose=False)[0]
        b = r.boxes
        order = np.argsort(-b.conf.cpu().numpy(), kind="stable")
        preds[path.stem] = {
            "boxes": b.xyxy.cpu().numpy()[order],
            "conf": b.conf.cpu().numpy()[order],
            "cls": b.cls.cpu().numpy().astype(int)[order],
        }
    return preds


def greedy_match(iou, pred_idx, gt_free, allowed):
    """Ordnet Vorhersagen (nach Konfidenz sortiert) je dem besten freien Objekt zu."""
    matches = {}
    for p in pred_idx:
        cand = np.where(gt_free & allowed[p] & (iou[p] >= IOU_MATCH))[0]
        if len(cand):
            g = cand[np.argmax(iou[p, cand])]
            matches[p] = g
            gt_free[g] = False
    return matches


def in_ignored(boxes, ignore):
    if not len(ignore) or not len(boxes):
        return np.zeros(len(boxes), bool)
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    return ((c[:, None] >= ignore[None, :, :2]) & (c[:, None] <= ignore[None, :, 2:])).all(2).any(1)


def best_threshold(preds, gt):
    """Konfidenzschwelle mit dem höchsten F1, damit die Modelle fair verglichen werden."""
    confs, hits, counted, n_gt = [], [], [], 0
    for key, g in gt.items():
        p = preds[key]
        iou = iou_matrix(p["boxes"], g["boxes"])
        m = greedy_match(iou, range(len(p["conf"])), np.ones(len(g["cls"]), bool), p["cls"][:, None] == g["cls"][None, :])
        hit = np.zeros(len(p["conf"]), bool)
        hit[list(m)] = True
        confs.append(p["conf"])
        hits.append(hit)
        counted.append(hit | ~in_ignored(p["boxes"], g["ignore"]))
        n_gt += len(g["cls"])
    confs, hits, counted = map(np.concatenate, (confs, hits, counted))
    thresholds = np.arange(0.05, 0.8, 0.01)
    f1 = [2 * hits[confs >= t].sum() / (counted[confs >= t].sum() + n_gt) for t in thresholds]
    return float(thresholds[int(np.argmax(f1))])


def analyse(preds, gt, thr):
    """Liefert eine Zeile pro Objekt (gefunden / falsche Klasse / übersehen) und die Fehlalarme."""
    objects, false_pos, per_image = [], [], {}
    for key, g in gt.items():
        p = preds[key]
        keep = p["conf"] >= thr
        boxes, cls = p["boxes"][keep], p["cls"][keep]
        iou = iou_matrix(boxes, g["boxes"])
        free = np.ones(len(g["cls"]), bool)
        same = cls[:, None] == g["cls"][None, :]
        correct = greedy_match(iou, range(len(boxes)), free, same)
        rest = [i for i in range(len(boxes)) if i not in correct]
        wrong = greedy_match(iou, rest, free, np.ones_like(same))

        outcome = np.array(["übersehen"] * len(g["cls"]), dtype=object)
        predicted = np.full(len(g["cls"]), -1)
        for label, matches in (("gefunden", correct), ("falsche Klasse", wrong)):
            for i, j in matches.items():
                outcome[j] = label
                predicted[j] = cls[i]

        size = np.sqrt((g["boxes"][:, 2:] - g["boxes"][:, :2]).prod(1))
        for j in range(len(g["cls"])):
            objects.append((key, g["cls"][j], g["occ"][j], size[j], len(g["cls"]), outcome[j], predicted[j]))

        ignored = in_ignored(boxes, g["ignore"])
        fp_boxes = []
        for i in range(len(boxes)):
            if i in correct or i in wrong or ignored[i]:
                continue
            overlap = iou[i].max() if iou.shape[1] else 0.0
            kind = "doppelt" if overlap >= IOU_MATCH else "Box ungenau" if overlap >= 0.1 else "Hintergrund"
            false_pos.append((key, cls[i], kind))
            fp_boxes.append(boxes[i])
        per_image[key] = {"outcome": outcome, "fp": fp_boxes}
    objects = pd.DataFrame(objects, columns=["image", "cls", "occ", "size", "density", "outcome", "predicted"])
    false_pos = pd.DataFrame(false_pos, columns=["image", "cls", "kind"])
    return objects, false_pos, per_image


def recall_by(objects, column, bins):
    out = []
    for lo, hi, label in bins:
        sel = objects[(objects[column] >= lo) & (objects[column] < hi)]
        out.append((label, (sel.outcome == "gefunden").mean(), len(sel)))
    return out


def plot_recall(results, out):
    panels = [("size", SIZE_BINS, "Objektgrösse"), ("occ", OCC_BINS, "Verdeckung"),
              ("density", DENSITY_BINS, "Objekte im Bild")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    width = 0.27
    for ax, (column, bins, title) in zip(axes, panels):
        for i, (name, res) in enumerate(results.items()):
            values = recall_by(res["objects"], column, bins)
            x = np.arange(len(values)) + (i - 1) * width
            ax.bar(x, [v[1] for v in values], width - 0.02, color=COLORS[i], label=name)
            if name == BEST:
                for xi, v in zip(x, values):
                    ax.text(xi, v[1] + 0.015, f"{v[1]:.0%}", ha="center", fontsize=8)
        counts = recall_by(next(iter(results.values()))["objects"], column, bins)
        ax.set_xticks(range(len(counts)), [f"{c[0]}\nn={c[2]}" for c in counts], fontsize=8)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Anteil gefundener Objekte (Recall)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(objects, out):
    """Was passiert mit den Objekten jeder Klasse? Zeilen ergeben 100 %."""
    matrix = np.zeros((10, 11))
    for c, pred in zip(objects.cls, objects.predicted):
        matrix[c, pred if pred >= 0 else 10] += 1
    matrix /= matrix.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(11), NAMES + ["übersehen"], rotation=45, ha="right")
    ax.set_yticks(range(10), NAMES)
    ax.set_xlabel("Vorhersage")
    ax.set_ylabel("Wahre Klasse")
    for i in range(10):
        for j in range(11):
            if matrix[i, j] >= 0.01:
                ax.text(j, i, f"{matrix[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if matrix[i, j] > 0.5 else "black")
    ax.axvline(9.5, color="black", linewidth=1)
    ax.set_title(f"{BEST}: Verbleib der Objekte je Klasse (in %)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_examples(res, gt, image_dir, out):
    """Drei Bilder: sehr dicht, viele winzige Objekte, viele stark verdeckte Objekte."""
    o = res["objects"]
    stats = o.assign(tiny=o["size"] < 16, heavy=o.occ == 2).groupby("image")[["tiny", "heavy"]].sum()
    stats["total"] = o.groupby("image").size()
    chosen = []
    for column, title in (("total", "Dichte Szene"), ("tiny", "Viele winzige Objekte"), ("heavy", "Starke Verdeckung")):
        key = next(k for k in stats.sort_values(column, ascending=False, kind="stable").index
                   if k not in [c[0] for c in chosen])
        chosen.append((key, title))

    fig, axes = plt.subplots(3, 1, figsize=(10, 19))
    for ax, (key, title) in zip(axes, chosen):
        img = cv2.imread(str(image_dir / f"{key}.jpg"))
        info = res["per_image"][key]
        t = max(1, round(img.shape[1] / 900))
        # BGR: grün = gefunden, orange = falsche Klasse, rot = übersehen, violett = Fehlalarm
        colors = {"gefunden": (60, 200, 0), "falsche Klasse": (0, 165, 255), "übersehen": (0, 0, 230)}
        for box, outcome in zip(gt[key]["boxes"].astype(int), info["outcome"]):
            cv2.rectangle(img, tuple(box[:2]), tuple(box[2:]), colors[outcome], t)
        for box in info["fp"]:
            box = box.astype(int)
            cv2.rectangle(img, tuple(box[:2]), tuple(box[2:]), (220, 0, 200), t)
        found = (info["outcome"] == "gefunden").sum()
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}: {found} von {len(info['outcome'])} Objekten gefunden, {len(info['fp'])} Fehlalarme")
        ax.axis("off")
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in
               (("#00c83c", "gefunden"), ("#ffa500", "falsche Klasse"), ("#e60000", "übersehen"), ("#c800dc", "Fehlalarm"))]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(Path(SETTINGS["datasets_dir"]) / "VisDrone"))
    parser.add_argument("--out", default=str(ROOT / "results"))
    args = parser.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.out)
    image_dir = data_dir / "images" / "val"
    gt = load_annotations(data_dir / "VisDrone2019-DET-val.zip")
    images = [image_dir / f"{k}.jpg" for k in sorted(gt)]

    results, rows = {}, []
    for name, (weights, imgsz) in MODELS.items():
        preds = predict(weights, imgsz, images)
        thr = best_threshold(preds, gt)
        objects, false_pos, per_image = analyse(preds, gt, thr)
        results[name] = {"objects": objects, "false_pos": false_pos, "per_image": per_image}
        found = (objects.outcome == "gefunden").sum()
        n_pred = found + (objects.outcome == "falsche Klasse").sum() + len(false_pos)
        row = {"modell": name, "schwelle": round(thr, 2), "objekte": len(objects),
               "recall": found / len(objects), "precision": found / n_pred}
        for label in ("falsche Klasse", "übersehen"):
            row[label] = (objects.outcome == label).mean()
        for kind in ("Hintergrund", "Box ungenau", "doppelt"):
            row[f"fehlalarm {kind}"] = int((false_pos.kind == kind).sum())
        for column, bins in (("size", SIZE_BINS), ("occ", OCC_BINS), ("density", DENSITY_BINS)):
            for label, value, _ in recall_by(objects, column, bins):
                row[f"recall {column} {label}".replace("\n", " ")] = value
        for i, cls in enumerate(NAMES):
            row[f"recall {cls}"] = (objects[objects.cls == i].outcome == "gefunden").mean()
        rows.append(row)

    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(out / "fehleranalyse.csv", index=False)
    print(table.set_index("modell").T.to_string())
    plot_recall(results, out / "fehler_recall.png")
    plot_confusion(results[BEST]["objects"], out / "fehler_verwechslungen.png")
    plot_examples(results[BEST], gt, image_dir, out / "fehler_beispiele.png")


if __name__ == "__main__":
    main()
