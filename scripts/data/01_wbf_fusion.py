"""Fuse the boxes of the three radiologists per image with Weighted Boxes Fusion (Section 3.4).

All readers get weight 1.0; boxes of the same class with IoU > 0.35 are averaged into one box,
boxes without a same-class partner are kept, and boxes of different classes are never merged.

  python scripts/data/01_wbf_fusion.py --csv vindr/annotations/train.csv --out data/train_wbf.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from ensemble_boxes import weighted_boxes_fusion
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cxr.constants import WBF_IOU_THR, WBF_SKIP_BOX_THR  # noqa: E402

SCALE = 10000.0  # WBF expects coordinates in [0, 1]; VinDr images are < 10,000 px


def fuse(df: pd.DataFrame, iou_thr: float = WBF_IOU_THR) -> pd.DataFrame:
    df = df[df["class_name"] != "No finding"].dropna(subset=["x_min"])
    names = df.drop_duplicates("class_id").set_index("class_id")["class_name"]
    rows = []
    for image_id, g in tqdm(df.groupby("image_id"), desc="WBF"):
        boxes = (g[["x_min", "y_min", "x_max", "y_max"]].values / SCALE).tolist()
        labels = g["class_id"].astype(int).tolist()
        fb, _, fl = weighted_boxes_fusion([boxes], [[1.0] * len(labels)], [labels],
                                          weights=None, iou_thr=iou_thr, skip_box_thr=WBF_SKIP_BOX_THR)
        for b, c in zip(fb * SCALE, fl.astype(int)):
            rows.append(dict(image_id=image_id, class_id=c, class_name=names[c], rad_id="wbf",
                             x_min=b[0], y_min=b[1], x_max=b[2], y_max=b[3]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="raw VinDr-CXR train.csv (one row per reader box)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou-thr", type=float, default=WBF_IOU_THR)
    args = ap.parse_args()

    raw = pd.read_csv(args.csv)
    fused = fuse(raw, args.iou_thr)
    n_raw = int((raw["class_name"] != "No finding").sum())
    print(f"boxes before WBF: {n_raw}  after WBF: {len(fused)}  ({len(fused) / n_raw - 1:+.1%})")
    print(fused["class_name"].value_counts().to_string())
    fused.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
