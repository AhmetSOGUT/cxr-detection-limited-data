import shutil
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# =========================
# PATH
# =========================
NIH_ROOT = Path(r"D:\NIH-ChestXRay")
CSV_PATH = NIH_ROOT / "BBox_List_2017.csv"

OUT_ROOT = NIH_ROOT / "nih_paperstyle_90_10"
IMG_TRAIN = OUT_ROOT / "images" / "train"
IMG_VAL   = OUT_ROOT / "images" / "val"
LBL_TRAIN = OUT_ROOT / "labels" / "train"
LBL_VAL   = OUT_ROOT / "labels" / "val"
for p in [IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL]:
    p.mkdir(parents=True, exist_ok=True)

# =========================
# MODEL SINIF SIRAN (SENİN)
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
# NIH -> MODEL EŞLEME (paper-style common set)
# NIH CSV'nde "Infiltrate" var!
# =========================
NIH_TO_MODEL = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Effusion": "Pleural effusion",
    "Infiltrate": "Infiltration",
    "Pneumothorax": "Pneumothorax",
    "Mass": "Nodule/Mass",
    "Nodule": "Nodule/Mass",
}
EXCLUDE = {"Pneumonia"}  # paper gibi

# sadece bu class id'lerde değerlendireceğiz
EVAL_CLASSES = [1, 3, 6, 8, 10, 12]  # Atelectasis, Cardiomegaly, Infiltration, Nodule/Mass, Pleural effusion, Pneumothorax

# =========================
# NIH images_* altında görsel index (alt klasör dahil)
# =========================
image_dirs = sorted([p for p in NIH_ROOT.iterdir() if p.is_dir() and p.name.startswith("images_")])
img_index = {}
for d in image_dirs:
    for p in d.rglob("*"):
        if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            img_index[p.name] = p

def find_image(fname: str):
    return img_index.get(fname, None)

# =========================
# CSV oku + kolon normalize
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
    raise ValueError(f"CSV kolonları beklenenden farklı: {df.columns.tolist()}")

# label temizliği
df["label"] = df["label"].astype(str).str.strip()

# exclude pneumonia + sadece map'lenebilenler
df = df[~df["label"].isin(EXCLUDE)].copy()
df = df[df["label"].isin(NIH_TO_MODEL.keys())].copy()

# =========================
# Görüntü başına label üret, boş kalanları DROP et (background'ı datasetten çıkar)
# =========================
grouped = df.groupby("image")

valid_images = []
yolo_lines_per_image = {}

for img_name, rows in grouped:
    src = find_image(img_name)
    if src is None:
        continue

    # görüntü boyutu
    with Image.open(src) as im:
        W, H = im.size

    lines = []
    for _, r in rows.iterrows():
        mapped = NIH_TO_MODEL[r["label"]]
        cls_id = name2id[mapped]

        x, y, w, h = float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])
        xc = (x + w/2) / W
        yc = (y + h/2) / H
        wn = w / W
        hn = h / H

        # clamp
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        wn = min(max(wn, 0.0), 1.0)
        hn = min(max(hn, 0.0), 1.0)

        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

    # EN KRİTİK: boş label yok -> sadece bbox'u kalanları alıyoruz
    if lines:
        valid_images.append(img_name)
        yolo_lines_per_image[img_name] = "\n".join(lines) + "\n"

print("Paper-style (bbox kalan) görüntü sayısı:", len(valid_images))

# =========================
# 90/10 split (seed sabit)
# =========================
train_imgs, val_imgs = train_test_split(valid_images, test_size=0.10, random_state=42, shuffle=True)
print("Train:", len(train_imgs), "Val:", len(val_imgs))

# =========================
# Kopyala + label yaz
# =========================
def copy_and_write(img_list, img_dst, lbl_dst):
    copied = 0
    for img_name in tqdm(img_list):
        src = find_image(img_name)
        if src is None:
            continue
        shutil.copy2(src, img_dst / img_name)
        (lbl_dst / (Path(img_name).stem + ".txt")).write_text(yolo_lines_per_image[img_name], encoding="utf-8")
        copied += 1
    return copied

c1 = copy_and_write(train_imgs, IMG_TRAIN, LBL_TRAIN)
c2 = copy_and_write(val_imgs, IMG_VAL, LBL_VAL)

print("Kopyalanan train:", c1, "val:", c2)
print("OUT:", OUT_ROOT)
print("EVAL_CLASSES:", EVAL_CLASSES)
