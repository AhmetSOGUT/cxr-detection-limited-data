import shutil
from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm

# =========================
# PATH
# =========================
NIH_ROOT = Path(r"D:\NIH-ChestXRay")
CSV_PATH = NIH_ROOT / "BBox_List_2017.csv"

OUT_ROOT = NIH_ROOT / "nih_cross_allbbox"
IMG_OUT  = OUT_ROOT / "images" / "test"   # hepsini "test" gibi kullanacağız
LBL_OUT  = OUT_ROOT / "labels" / "test"
IMG_OUT.mkdir(parents=True, exist_ok=True)
LBL_OUT.mkdir(parents=True, exist_ok=True)

# =========================
# SENİN MODEL SINIF SIRAN
# =========================
CLASS_NAMES = [
  "Aortic enlargement",
  "Atelectasis",
  "Calcification",
  "Cardiomegaly",
  "Consolidation",
  "ILD",
  "Infiltration",
  "Lung Opacity",
  "Nodule/Mass",
  "Other lesion",
  "Pleural effusion",
  "Pleural thickening",
  "Pneumothorax",
  "Pulmonary fibrosis"
]
name2id = {n:i for i,n in enumerate(CLASS_NAMES)}

# =========================
# NIH -> MODEL EŞLEME
# =========================
NIH_TO_MODEL = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Effusion": "Pleural effusion",

    # KRİTİK DÜZELTME:
    "Infiltrate": "Infiltration",

    "Pneumothorax": "Pneumothorax",
    "Mass": "Nodule/Mass",
    "Nodule": "Nodule/Mass",
}
EXCLUDE = {"Pneumonia"}  # makale gibi


# =========================
# NIH images_001..images_012 içinde görsel bulucu (ALT KLASÖR DESTEKLİ)
# =========================
image_dirs = sorted([p for p in NIH_ROOT.iterdir() if p.is_dir() and p.name.startswith("images_")])

def find_image(fname: str):
    # 1) Direkt images_00X/fname
    for d in image_dirs:
        p = d / fname
        if p.exists():
            return p

        # 2) images_00X/images/fname  (sende olan yapı)
        p2 = d / "images" / fname
        if p2.exists():
            return p2

    # 3) En garanti: images_00X içinde recursive ara (yavaş ama kesin)
    for d in image_dirs:
        hits = list(d.rglob(fname))
        if hits:
            return hits[0]

    return None

# =========================
# CSV oku + kolonları normalize et
# =========================
df = pd.read_csv(CSV_PATH)

rename_map = {}
for c in df.columns:
    lc = c.strip().lower()
    if lc == "image index": rename_map[c] = "image"
    elif lc == "finding label": rename_map[c] = "label"
    elif lc.startswith("bbox"): rename_map[c] = "x"
    elif lc == "y": rename_map[c] = "y"
    elif lc == "w": rename_map[c] = "w"
    elif lc == "h" or lc.startswith("h"): rename_map[c] = "h"

df = df.rename(columns=rename_map)

need = {"image","label","x","y","w","h"}
if not need.issubset(df.columns):
    raise ValueError(f"CSV kolonları beklenenden farklı. Mevcut: {df.columns.tolist()}")

# Sadece bbox’u olan görüntüler (zaten CSV böyle)
all_imgs = df["image"].dropna().unique().tolist()
print("BBox’lu toplam görüntü:", len(all_imgs))

grouped = df.groupby("image")

copied = 0
written = 0

for img_name in tqdm(all_imgs):
    src = find_image(img_name)
    if src is None:
        continue

    dst_img = IMG_OUT / img_name
    if not dst_img.exists():
        shutil.copy2(src, dst_img)
        copied += 1

    with Image.open(dst_img) as im:
        W, H = im.size

    out_txt = LBL_OUT / (Path(img_name).stem + ".txt")
    lines = []

    rows = grouped.get_group(img_name)

    for _, r in rows.iterrows():
        lab = str(r["label"]).strip()
        if lab in EXCLUDE:
            continue
        if lab not in NIH_TO_MODEL:
            continue

        mapped = NIH_TO_MODEL[lab]
        if mapped not in name2id:
            continue

        x, y, w, h = float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])

        xc = (x + w/2) / W
        yc = (y + h/2) / H
        wn = w / W
        hn = h / H

        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        wn = min(max(wn, 0.0), 1.0)
        hn = min(max(hn, 0.0), 1.0)

        cls_id = name2id[mapped]
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

    out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    written += 1

print("Kopyalanan resim:", copied)
print("Yazılan label:", written)
print("Çıktı:", OUT_ROOT)
