"""IoU-threshold localization rate (Tables 6 and 9).

For each class and IoU threshold (0.1 ... 0.7), the share of ground-truth boxes matched by
at least one prediction of the same class (confidence >= 0.5). False positives are ignored,
so this complements, and does not replace, mAP.

  python scripts/analysis/localization_rate.py --weights best.pt --images data/vindr_yolo/images/val \
      --labels data/vindr_yolo/labels/val
  # NIH: restrict to the six shared classes
  python scripts/analysis/localization_rate.py --weights best.pt --images data/nih_yolo/images/test \
      --labels data/nih_yolo/labels/test --classes 1 3 6 8 10 12
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cxr.attention  # noqa: E402,F401
from ultralytics import YOLO  # noqa: E402

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def box_iou(a, b):
    """IoU between one box a (4,) and boxes b (N, 4), xyxy."""
    ix1, iy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix2, iy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--classes", type=int, nargs="*", help="class ids to evaluate (default: all)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--out", default="results/localization_rate.csv")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names
    classes = args.classes or list(names)
    best = {c: [] for c in classes}  # best IoU of each GT box with a same-class prediction

    for res in model.predict(source=args.images, imgsz=640, conf=args.conf, classes=classes,
                             stream=True, verbose=False):
        lf = Path(args.labels) / (Path(res.path).stem + ".txt")
        if not lf.exists():
            continue
        h, w = res.orig_shape
        pb, pc = res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)
        for line in lf.read_text().splitlines():
            p = line.split()
            if len(p) != 5 or int(p[0]) not in best:
                continue
            c = int(p[0])
            cx, cy, bw, bh = map(float, p[1:])
            gt = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            same = pb[pc == c]
            best[c].append(box_iou(gt, same).max() if len(same) else 0.0)

    rows = []
    for c in classes:
        if best[c]:
            v = np.array(best[c])
            rows.append({"class": names[c], **{f"IoU>{t}": (v >= t).mean() for t in THRESHOLDS}})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"class": "Average", **df.drop(columns="class").mean().to_dict()}
    df = df.round(3)
    print(df.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
