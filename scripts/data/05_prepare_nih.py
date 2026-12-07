"""Prepare the NIH ChestX-ray14 box subset (880 images) as an external YOLO test set (Section 3.8).

NIH labels are mapped to the VinDr-CXR label space; Mass and Nodule are merged into
Nodule/Mass and Pneumonia is dropped. Only the six shared classes are written; images
without any of them are kept as background images. Class indices follow the 14-class
VinDr model, so the trained model can be evaluated directly.

  python scripts/data/05_prepare_nih.py --nih-root /data/NIH-ChestXRay --out data/nih_yolo
  python evaluate.py --weights best.pt --data data/nih_yolo/data.yaml --out results/nih
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cxr.constants import CLASS_NAMES  # noqa: E402

NIH_TO_VINDR = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Effusion": "Pleural effusion",
    "Infiltrate": "Infiltration",   # spelled "Infiltrate" in BBox_List_2017.csv
    "Infiltration": "Infiltration",
    "Mass": "Nodule/Mass",
    "Nodule": "Nodule/Mass",
    "Pneumothorax": "Pneumothorax",
    # "Pneumonia" has no counterpart in the VinDr-CXR detection labels and is excluded.
}
NAME_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}


def find_images(root: Path):
    return {p.name: p for p in root.rglob("*.png")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nih-root", required=True, help="folder with BBox_List_2017.csv and images_*/ folders")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root, out = Path(args.nih_root), Path(args.out)
    df = pd.read_csv(root / "BBox_List_2017.csv")
    df = df.iloc[:, :6]
    df.columns = ["image", "label", "x", "y", "w", "h"]
    images = find_images(root)

    img_out, lbl_out = out / "images" / "test", out / "labels" / "test"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    counts, n_img, n_bg = {}, 0, 0
    for name, g in tqdm(df.groupby("image"), desc="NIH"):
        if name not in images:
            continue
        dst = img_out / name
        if not dst.exists():
            shutil.copy2(images[name], dst)
        with Image.open(dst) as im:
            W, H = im.size
        lines = []
        for r in g.itertuples():
            mapped = NIH_TO_VINDR.get(str(r.label).strip())
            if mapped is None:
                continue
            cx, cy = min(max((r.x + r.w / 2) / W, 0), 1), min(max((r.y + r.h / 2) / H, 0), 1)
            lines.append(f"{NAME_TO_ID[mapped]} {cx:.6f} {cy:.6f} {min(r.w / W, 1):.6f} {min(r.h / H, 1):.6f}")
            counts[mapped] = counts.get(mapped, 0) + 1
        (lbl_out / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        n_bg += not lines

    yaml_lines = [f"path: {out.resolve().as_posix()}", "train: images/test", "val: images/test",
                  "test: images/test", f"nc: {len(CLASS_NAMES)}", "names:"]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    print(f"images: {n_img} (background: {n_bg}) | boxes per class: {counts} | total: {sum(counts.values())}")


if __name__ == "__main__":
    main()
