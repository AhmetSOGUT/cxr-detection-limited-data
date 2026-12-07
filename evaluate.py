"""Standard detection metrics for a trained model (Section 3.9).

P, R and F1 at the class-averaged F1-optimal confidence, AP50, AP75, mAP50 and mAP50-95
(confidence 0.001, NMS IoU 0.7), overall and per class. Results go to <out>/metrics.csv.

  python evaluate.py --weights runs/optimized_s42/stage3/weights/best.pt --data configs/vindr.yaml
  python evaluate.py --weights best.pt --data data/vindr_yolo_holdout.yaml --split test
  python evaluate.py --weights best.pt --data data/nih_yolo/data.yaml        # NIH cross-dataset
"""

import argparse
from pathlib import Path

import pandas as pd

import cxr.attention  # noqa: F401  (needed to load CBAM / SimAM checkpoints)
from ultralytics import YOLO


def evaluate(weights, data, split="val", conf=0.001, iou=0.7, imgsz=640, batch=16, device=None):
    res = YOLO(weights).val(data=data, split=split, imgsz=imgsz, batch=batch, conf=conf, iou=iou,
                            device=device, plots=False, verbose=False, workers=0)
    b = res.box
    f1 = lambda p, r: 2 * p * r / (p + r + 1e-9)  # noqa: E731
    rows = [dict(cls="all", P=b.mp, R=b.mr, F1=f1(b.mp, b.mr), AP50=b.map50, AP75=b.map75, mAP50_95=b.map)]
    for i, c in enumerate(b.ap_class_index):
        p, r, ap50, ap = b.class_result(i)
        rows.append(dict(cls=res.names[int(c)], P=p, R=r, F1=f1(p, r), AP50=ap50, AP75=b.all_ap[i, 5], mAP50_95=ap))
    return pd.DataFrame(rows).round(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/eval")
    args = ap.parse_args()

    df = evaluate(args.weights, args.data, args.split, args.conf, args.iou, device=args.device)
    print(df.to_string(index=False))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
