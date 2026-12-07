import os
import cv2
import numpy as np
import shutil
from tqdm import tqdm

# ========= AYARLAR =========
# Eski dataset kök klasörü (seninkine göre güncelle)
BASE_VINDR_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr"

# Yeni RGB dataset'in kaydedileceği klasör
OUTPUT_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\rgb_vindr"

# Sadece 3 kanala kopya mı, yoksa hafif hibrit mi?
USE_HYBRID = True  # önce False ile dene; istersen True yaparsın

# İşlenecek alt klasörler
SPLITS = ["train", "val", "test"]

# ========= HAFİF PREPROCESS FONKSİYONLARI =========

def apply_clahe(img):
    """CLAHE - Kontrastı hafif artır (çok agresif değil)"""
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    return clahe.apply(img)

def apply_gamma(img, gamma=1.2):
    """Gamma Correction - Hafif parlaklık / kontrast ayarı"""
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

# ========= ANA İŞLEM =========

def main():
    # Eğer klasör varsa silip baştan oluşturmak istersen:
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    # Yeni klasör yapısını oluştur
    for split in SPLITS:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

    for split in SPLITS:
        src_img_dir = os.path.join(BASE_VINDR_DIR, "images", split)
        src_lbl_dir = os.path.join(BASE_VINDR_DIR, "labels", split)

        dst_img_dir = os.path.join(OUTPUT_DIR, "images", split)
        dst_lbl_dir = os.path.join(OUTPUT_DIR, "labels", split)

        # ====== LABEL DOSYALARINI AYNEN KOPYALA ======
        if os.path.exists(src_lbl_dir):
            for fname in os.listdir(src_lbl_dir):
                src_label_path = os.path.join(src_lbl_dir, fname)
                dst_label_path = os.path.join(dst_lbl_dir, fname)
                if os.path.isfile(src_label_path):
                    shutil.copy2(src_label_path, dst_label_path)

        # ====== GÖRSELLERİ İŞLE ======
        if not os.path.exists(src_img_dir):
            continue

        print(f"\n[{split}] klasörü işleniyor...")
        image_files = [f for f in os.listdir(src_img_dir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg"))]

        for fname in tqdm(image_files):
            src_img_path = os.path.join(src_img_dir, fname)
            dst_img_path = os.path.join(dst_img_dir, fname)

            # Grayscale olarak oku (orijinal boyut korunuyor)
            img_gray = cv2.imread(src_img_path, cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                continue

            if USE_HYBRID:
                # Hafif hibrit: B=raw, G=CLAHE, R=Gamma
                ch_raw   = img_gray
                ch_clahe = apply_clahe(img_gray)
                ch_gamma = apply_gamma(img_gray, gamma=1.2)
                merged = cv2.merge([ch_raw, ch_clahe, ch_gamma])
            else:
                # Sadece RGB kopya: grayscale'i 3 kanala kopyala
                merged = cv2.merge([img_gray, img_gray, img_gray])

            # Boyut değiştirmeden kaydet
            cv2.imwrite(dst_img_path, merged)

    print("\n✅ İşlem tamamlandı!")
    print("Yeni RGB dataset burada:")
    print(os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
