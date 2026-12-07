import os
import random
from pathlib import Path

import pandas as pd
from PIL import Image
import shutil

# ================== AYARLAR ==================
SEED = 42
random.seed(SEED)

# Ana dataset klasörün 
DATASET_ROOT = Path(r"C:\Users\Ahmet\Desktop\BMT-360\work\filtered_images_wbf") 

# CSV dosyanın yolu
CSV_PATH = Path(r"C:\Users\Ahmet\Desktop\BMT-360\work\train_wbf_optimized.csv")    

# Train / Val / Test oranları
train_ratio = 0.9
val_ratio   = 0.1   
# ============================================


# 1) CSV'yi oku
if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV bulunamadı: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)
print("CSV satır sayısı:", len(df))
print(df.head())

# 2) Klasördeki görüntüleri bul
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

if not DATASET_ROOT.exists():
    raise FileNotFoundError(f"Dataset klasörü bulunamadı: {DATASET_ROOT}")

all_imgs = [p for p in DATASET_ROOT.iterdir() if p.suffix.lower() in IMG_EXTS]
print("Klasördeki toplam görüntü:", len(all_imgs))

if len(all_imgs) == 0:
    raise RuntimeError("DATASET_ROOT içinde hiç resim bulunamadı, yolu/zip'i kontrol et.")

# image_id -> path eşlemesi (image_id = dosya adı (uzantısız) varsayımı)
id_to_path = {}
for img_path in all_imgs:
    image_id = img_path.stem  # 'abc123.jpg' -> 'abc123'
    id_to_path[image_id] = img_path

# CSV'deki image_id kolonu: adı farklıysa BURAYI değiştir
if "image_id" not in df.columns:
    raise KeyError("CSV içinde 'image_id' kolonu bulunamadı. Kolon ismini kontrol et.")

if "class_id" not in df.columns:
    raise KeyError("CSV içinde 'class_id' kolonu bulunamadı. Kolon ismini kontrol et.")

required_cols = {"x_min", "y_min", "x_max", "y_max"}
missing = required_cols - set(df.columns)
if missing:
    raise KeyError(f"CSV içinde eksik kolon var: {missing}")

# Sadece hem CSV'de hem klasörde olan image_id'ler
valid_image_ids = sorted(set(df["image_id"]).intersection(id_to_path.keys()))
print("Hem CSV'de hem klasörde bulunan görüntü sayısı:", len(valid_image_ids))

if len(valid_image_ids) == 0:
    raise RuntimeError("CSV'deki image_id'ler ile klasördeki dosyalar eşleşmiyor!")

# 3) Train / Val / Test split (image bazlı)
random.shuffle(valid_image_ids)

n = len(valid_image_ids)
n_train = int(n * train_ratio)
n_val   = int(n * val_ratio)
n_test  = n - n_train - n_val

train_ids = valid_image_ids[:n_train]
val_ids   = valid_image_ids[n_train:n_train + n_val]
test_ids  = valid_image_ids[n_train + n_val:]

print(f"Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

# 4) Hedef klasörleri oluştur
for split in ["train", "val", "test"]:
    (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATASET_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)


def create_yolo_label(img_path: Path, rows: pd.DataFrame, out_label_path: Path):
    """
    Bir görüntü için CSV satırlarından YOLO txt label dosyası üretir.
    rows: o görüntüye ait satırlar
    """
    # Görüntü boyutu
    with Image.open(img_path) as im:
        w, h = im.size

    lines = []
    for _, r in rows.iterrows():
        x_min, y_min, x_max, y_max = r["x_min"], r["y_min"], r["x_max"], r["y_max"]
        cls = int(r["class_id"])  # 0-14 arasında olduğunu varsayıyoruz

        # YOLO formatına çevir
        x_center = ((x_min + x_max) / 2.0) / w
        y_center = ((y_min + y_max) / 2.0) / h
        bw = (x_max - x_min) / w
        bh = (y_max - y_min) / h

        lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

    # Dosyayı yaz
    with open(out_label_path, "w") as f:
        f.write("\n".join(lines))


def move_and_label(image_ids, split_name):
    for img_id in image_ids:
        src_img_path = id_to_path[img_id]

        # nereye kopyalanacak?
        dst_img_path = DATASET_ROOT / "images" / split_name / src_img_path.name
        dst_lbl_path = DATASET_ROOT / "labels" / split_name / f"{img_id}.txt"

        # Imgeyi kopyala (taşımak istersen move da kullanabilirsin)
        shutil.copy2(src_img_path, dst_img_path)

        # O imgeye ait CSV satırları
        rows = df[df["image_id"] == img_id]

        if len(rows) == 0:
            # CSV'de anotasyon yoksa boş label dosyası oluştur
            open(dst_lbl_path, "w").close()
        else:
            create_yolo_label(src_img_path, rows, dst_lbl_path)


# 5) Tüm splitler için görüntü & label oluştur
move_and_label(train_ids, "train")
move_and_label(val_ids, "val")
move_and_label(test_ids, "test")

print("📦 Tüm splitler için görüntü ve label dosyaları hazırlandı.")

# 6) data.yaml oluştur
yaml_content = f"""
path: {DATASET_ROOT}
train: images/train
val: images/val
test: images/test
nc: 15
names:
  0: Aortic enlargement
  1: Atelectasis
  2: Calcification
  3: Cardiomegaly
  4: Consolidation
  5: ILD
  6: Infiltration
  7: Lung Opacity
  8: Nodule/Mass
  9: Other lesion
  10: Pleural effusion
  11: Pleural thickening
  12: Pneumothorax
  13: Pulmonary fibrosis
  14: No finding
"""

yaml_path = DATASET_ROOT / "data.yaml"
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(f"✅ data.yaml oluşturuldu: {yaml_path}")
print("✅ Dataset YOLO formatında ve eğitime hazır.")
