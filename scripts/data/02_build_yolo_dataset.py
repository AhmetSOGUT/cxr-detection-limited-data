"""Build the YOLO dataset (images + labels) from the fused (or raw) box CSV (Section 3.2).

Images are shuffled at image level with seed 42 and split 80/10/10. The default 90/10
protocol of the paper merges the 10% test part into training (3,955 train / 439 val);
pass --holdout to keep it as a separate test split (3,515 / 439 / 440, Section 4.10).

  # WBF labels, 90/10 (main experiments)
  python scripts/data/02_build_yolo_dataset.py --csv data/train_wbf.csv --images data/images_jpg --out data/vindr_yolo
  # raw multi-reader labels, same split ("before WBF" row of the ablation)
  python scripts/data/02_build_yolo_dataset.py --csv vindr/annotations/train.csv --images data/images_jpg \
      --out data/vindr_yolo_raw
"""

import argparse
import os
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def split_ids(ids, seed=42, train=0.8, val=0.1):
    ids = sorted(ids)
    random.seed(seed)
    random.shuffle(ids)
    n_train, n_val = int(len(ids) * train), int(len(ids) * val)
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def yolo_lines(rows: pd.DataFrame, w: int, h: int):
    lines = []
    for r in rows.itertuples():
        cx = min(max((r.x_min + r.x_max) / 2 / w, 0.0), 1.0)
        cy = min(max((r.y_min + r.y_max) / 2 / h, 0.0), 1.0)
        bw = min(max((r.x_max - r.x_min) / w, 0.0), 1.0)
        bh = min(max((r.y_max - r.y_min) / h, 0.0), 1.0)
        lines.append(f"{int(r.class_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def place(src: Path, dst: Path, link: bool):
    if dst.exists():
        return
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="box CSV (WBF-fused or raw VinDr train.csv)")
    ap.add_argument("--images", required=True, help="folder with <image_id>.jpg/.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", action="store_true", help="keep an 80/10/10 split with a test set")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--link", action="store_true", help="hard-link images instead of copying")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df["class_name"] != "No finding"].dropna(subset=["x_min"])
    paths = {p.stem: p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXTS}
    ids = set(df["image_id"]) & set(paths)
    print(f"box-annotated images found: {len(ids)}")

    train, val, test = split_ids(ids, args.seed)
    splits = {"train": train, "val": val, "test": test} if args.holdout else {"train": train + test, "val": val}
    groups = dict(tuple(df.groupby("image_id")))

    out = Path(args.out)
    for split, split_ids_ in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image_id in tqdm(split_ids_, desc=split):
            src = paths[image_id]
            place(src, out / "images" / split / src.name, args.link)
            with Image.open(src) as im:
                w, h = im.size
            (out / "labels" / split / f"{image_id}.txt").write_text("\n".join(yolo_lines(groups[image_id], w, h)))
        print(f"{split}: {len(split_ids_)} images")


if __name__ == "__main__":
    main()
