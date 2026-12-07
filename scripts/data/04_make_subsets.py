"""Nested, class-stratified training subsets for the data-size study (Section 3.7 / 4.9).

25% ⊂ 50% ⊂ 75% ⊂ 100% of the training images, drawn with multilabel iterative
stratification on image-level class labels (seed 42) and then corrected greedily so
that the share of boxes kept per class stays close to the target ratio.
Writes subsets/train_{100,75,50,25}.txt (one absolute image path per line).

  python scripts/data/04_make_subsets.py --dataset data/vindr_yolo
"""

import argparse
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

IMG_EXTS = (".jpg", ".jpeg", ".png")


def make_subsets(img_dir: Path, lbl_dir: Path, out_dir: Path, nc: int = 14, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    n = len(imgs)
    present = np.zeros((n, nc), dtype=int)   # image-level labels
    counts = np.zeros((n, nc), dtype=int)    # boxes per class
    for i, f in enumerate(imgs):
        lf = lbl_dir / (Path(f).stem + ".txt")
        if lf.exists():
            for line in lf.read_text().splitlines():
                p = line.split()
                if len(p) == 5:
                    present[i, int(p[0])] = 1
                    counts[i, int(p[0])] += 1
    full = np.maximum(counts.sum(0), 1)
    rng = np.random.RandomState(seed)

    def deviation(sums, frac):
        return (((sums / full) - frac) ** 2).sum(-1)

    def keep(idx, n_target):
        frac = n_target / n
        sp = MultilabelStratifiedShuffleSplit(n_splits=1, train_size=n_target,
                                              test_size=len(idx) - n_target, random_state=seed)
        a, _ = next(sp.split(np.zeros(len(idx)), present[idx]))
        sel, rest = list(idx[a]), list(np.setdiff1d(idx, idx[a]))
        sums = counts[sel].sum(0)
        while len(sel) > n_target:  # drop the image whose removal hurts the box ratio least
            cand = rng.permutation(len(sel))
            j = cand[int(np.argmin(deviation(sums - counts[np.array(sel)[cand]], frac)))]
            sums = sums - counts[sel[j]]
            rest.append(sel.pop(j))
        while len(sel) < n_target:  # add the image that helps the box ratio most
            cand = rng.permutation(len(rest))
            j = cand[int(np.argmin(deviation(sums + counts[np.array(rest)[cand]], frac)))]
            sums = sums + counts[rest[j]]
            sel.append(rest.pop(j))
        return np.sort(np.array(sel))

    n75, n50, n25 = (int(round(n * f)) for f in (0.75, 0.50, 0.25))
    subsets = {100: np.arange(n)}
    subsets[75] = keep(subsets[100], n75)
    subsets[50] = keep(subsets[75], n50)
    subsets[25] = keep(subsets[50], n25)
    assert set(subsets[25]) <= set(subsets[50]) <= set(subsets[75]), "subsets are not nested"

    for pct, idx in subsets.items():
        (out_dir / f"train_{pct}.txt").write_text("\n".join(str((img_dir / imgs[i]).resolve()) for i in idx) + "\n")
        share = counts[idx].sum(0) / full
        print(f"{pct:3d}%: {len(idx)} images | box share per class {share.min():.3f}-{share.max():.3f} "
              f"| min images per class {present[idx].sum(0).min()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="YOLO dataset root (images/train, labels/train)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    root = Path(args.dataset)
    make_subsets(root / "images" / "train", root / "labels" / "train", root / "subsets", seed=args.seed)


if __name__ == "__main__":
    main()
