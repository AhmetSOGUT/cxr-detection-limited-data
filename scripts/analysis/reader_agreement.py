"""Inter-reader agreement of the VinDr-CXR annotations (Section 4.11, Table 15).

1. Support of each fused box: number of distinct radiologists who drew a same-class box
   overlapping it with IoU >= 0.35.
2. Pairwise agreement: for every ordered pair of readers of an image, whether a box of
   reader A is matched by a same-class box of reader B (IoU >= 0.35), and the best IoU.

  python scripts/analysis/reader_agreement.py --csv vindr/annotations/train.csv
"""

import argparse
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from ensemble_boxes import weighted_boxes_fusion

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cxr.constants import WBF_IOU_THR, WBF_SKIP_BOX_THR  # noqa: E402

XYXY = ["x_min", "y_min", "x_max", "y_max"]


def iou(a, b):
    ix1, iy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix2, iy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def fused_support(df):
    rows = []
    for image_id, g in df.groupby("image_id"):
        boxes, labels, rads = g[XYXY].values.astype(float), g["class_id"].values.astype(int), g["rad_id"].values
        fb, _, fl = weighted_boxes_fusion([(boxes / 1e4).tolist()], [[1.0] * len(labels)], [labels.tolist()],
                                          iou_thr=WBF_IOU_THR, skip_box_thr=WBF_SKIP_BOX_THR)
        for b, c in zip(fb * 1e4, fl.astype(int)):
            m = labels == c
            rows.append(dict(class_id=c, support=len(set(rads[m][iou(b, boxes[m]) >= WBF_IOU_THR]))))
    return pd.DataFrame(rows)


def pairwise(df):
    rows = []
    for _, g in df.groupby("image_id"):
        for a_id, b_id in permutations(g["rad_id"].unique(), 2):
            ga, gb = g[g.rad_id == a_id], g[g.rad_id == b_id]
            for a in ga.itertuples():
                same = gb[gb.class_id == a.class_id]
                best = iou(np.array([a.x_min, a.y_min, a.x_max, a.y_max]), same[XYXY].values.astype(float)).max() \
                    if len(same) else 0.0
                rows.append(dict(class_id=a.class_id, best_iou=best))
    r = pd.DataFrame(rows)
    r["matched"] = r.best_iou >= WBF_IOU_THR
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="raw VinDr-CXR train.csv with rad_id")
    ap.add_argument("--out", default="results/reader_agreement.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df["class_name"] != "No finding"].dropna(subset=["x_min"])
    names = df.drop_duplicates("class_id").set_index("class_id")["class_name"]

    sup = fused_support(df)
    sup["class_name"] = sup.class_id.map(names)
    print(f"fused boxes: {len(sup)}")
    print("share by number of supporting readers:\n", sup.support.value_counts(normalize=True).sort_index().round(3))
    table = pd.crosstab(sup.class_name, sup.support, normalize="index").round(3)

    pw = pairwise(df)
    pw["class_name"] = pw.class_id.map(names)
    print(f"pairwise matched rate: {pw.matched.mean():.3f}, mean IoU of matched boxes: "
          f"{pw[pw.matched].best_iou.mean():.3f}")
    table["pairwise_matched_rate"] = pw.groupby("class_name").matched.mean().round(3)
    print(table.to_string())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out)


if __name__ == "__main__":
    main()
