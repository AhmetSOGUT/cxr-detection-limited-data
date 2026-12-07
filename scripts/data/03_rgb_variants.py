"""Create the multi-channel input variants of Section 3.5 from a grayscale YOLO dataset.

  aggressive : ch1 unsharp mask (sigma 2.0, 1.5*I - 0.5*blur), ch2 gamma 1.5, ch3 CLAHE (clip 2.0, 8x8)
  hybrid     : ch1 original grayscale, ch2 mild CLAHE (clip 1.5, 8x8), ch3 mild gamma 1.2

Channels are written in OpenCV (BGR) order, labels are copied unchanged and the image
geometry is not modified.

  python scripts/data/03_rgb_variants.py --src data/vindr_yolo --out data/vindr_yolo_hybrid --variant hybrid
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def clahe(img, clip):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(img)


def gamma(img, g):
    table = (((np.arange(256) / 255.0) ** (1.0 / g)) * 255).astype("uint8")
    return cv2.LUT(img, table)


def unsharp(img, sigma=2.0):
    return cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), sigma), -0.5, 0)


def make(img, variant):
    if variant == "aggressive":
        return cv2.merge([unsharp(img), gamma(img, 1.5), clahe(img, 2.0)])
    if variant == "hybrid":
        return cv2.merge([img, clahe(img, 1.5), gamma(img, 1.2)])
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True, choices=["aggressive", "hybrid"])
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    for img_dir in sorted((src / "images").iterdir()):
        split = img_dir.name
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "labels" / split, out / "labels" / split, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.cache"))
        for p in tqdm(sorted(img_dir.iterdir()), desc=split):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                cv2.imwrite(str(out / "images" / split / p.name), make(img, args.variant))


if __name__ == "__main__":
    main()
