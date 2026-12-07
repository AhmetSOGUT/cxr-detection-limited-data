"""Side-by-side ground truth / prediction panels for validation images with errors (Figure 8).

Predictions are tagged as false positive (no overlapping box), wrong class (overlap with a
box of another class) or matched; missed ground-truth boxes are marked [MISSED].

  python scripts/analysis/failure_cases.py --weights best.pt --images data/vindr_yolo/images/val \
      --labels data/vindr_yolo/labels/val --out results/failure_cases
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cxr.attention  # noqa: E402,F401
from cxr.constants import CLASS_NAMES  # noqa: E402
from ultralytics import YOLO  # noqa: E402

COLORS = [(255, 100, 100), (100, 255, 180), (255, 200, 50), (50, 200, 255), (200, 100, 255), (100, 255, 100),
          (255, 150, 50), (50, 150, 255), (255, 50, 200), (150, 255, 50), (50, 255, 255), (255, 255, 50),
          (200, 50, 255), (100, 200, 150)]
RED, ORANGE = (0, 0, 220), (0, 140, 255)


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def draw(img, box, color, text, alpha=0.15):
    x1, y1, x2, y2 = map(int, box)
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    ty = max(y1 - 4, th + 4)
    cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
    cv2.putText(img, text, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def titled(img, text):
    bar = np.full((32, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="results/failure_cases")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("-n", type=int, default=12, help="number of panels")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    random.seed(args.seed)
    random.shuffle(paths)

    saved = 0
    for path in paths:
        if saved >= args.n:
            break
        lf = Path(args.labels) / (path.stem + ".txt")
        img = cv2.imread(str(path))
        if img is None or not lf.exists():
            continue
        H, W = img.shape[:2]
        gts = []
        for line in lf.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                gts.append((c, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
        r = model(str(path), conf=args.conf, verbose=False)[0]
        preds = [(int(b.cls), b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes]

        def tag(pc, pb):
            best = max(gts, key=lambda g: iou(pb, g[1]), default=None)
            if best is None or iou(pb, best[1]) < args.iou:
                return "FP"
            return "TP" if best[0] == pc else "WRONG CLS"

        missed = [i for i, (gc, gb) in enumerate(gts)
                  if not any(pc == gc and iou(pb, gb) >= args.iou for pc, pb, _ in preds)]
        tags = [tag(pc, pb) for pc, pb, _ in preds]
        n_fp, n_wc = tags.count("FP"), tags.count("WRONG CLS")
        if not (n_fp or n_wc or missed):
            continue

        gt_img, pr_img = img.copy(), img.copy()
        for i, (gc, gb) in enumerate(gts):
            draw(gt_img, gb, COLORS[gc], CLASS_NAMES[gc] + (" [MISSED]" if i in missed else ""))
        for (pc, pb, conf), t in zip(preds, tags):
            color = RED if t == "FP" else ORANGE if t == "WRONG CLS" else COLORS[pc]
            draw(pr_img, pb, color, f"{CLASS_NAMES[pc]}{'' if t == 'TP' else f' [{t}]'} {conf:.2f}")
        panel = np.hstack([titled(gt_img, "Ground truth"), np.full((H + 32, 4, 3), 80, np.uint8),
                           titled(pr_img, f"Prediction | FP: {n_fp}  wrong class: {n_wc}  missed: {len(missed)}")])
        saved += 1
        cv2.imwrite(str(out / f"failure_{saved:02d}_{path.stem}.png"), panel)
    print(f"{saved} panels written to {out}")


if __name__ == "__main__":
    main()
