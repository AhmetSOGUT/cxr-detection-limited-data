import os
import cv2
import numpy as np
import pandas as pd
import shutil
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# --- AYARLAR (LOKAL DOSYA YOLLARINI BURAYA GİR) ---
# WBF ile temizlenmiş CSV dosyanın tam yolu
CSV_PATH = r'train_wbf_optimized.csv' 

# İndirip ayıkladığın resim klasörünün yolu
SOURCE_IMG_DIR = r'filtered_images_wbf' 

# Çıktıların kaydedileceği klasör (Otomatik oluşturulur)
OUTPUT_DIR = r'dataset_yolov8_hybrid_rgb'

# Hedef Resim Boyutu (YOLOv8 standardı)
IMG_SIZE = 640 

# Veri Bölme Oranları
VAL_SIZE = 0.1   # %10 Validation
TEST_SIZE = 0.1  # %10 Test
# Geriye kalan %80 Train olacak

# --- GÖRÜNTÜ İŞLEME FONKSİYONLARI ---

def apply_clahe(img):
    """Kanal 1 (Kırmızı): CLAHE - Doku ve Kontrast"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(img)

def apply_gamma(img, gamma=1.5):
    """Kanal 2 (Yeşil): Gamma Correction - Yoğunluk ve Yumuşak Doku"""
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

def apply_sharpen(img):
    """Kanal 3 (Mavi): Unsharp Masking - Kenar Keskinliği (Küçük Nodüller için)"""
    gaussian = cv2.GaussianBlur(img, (0, 0), 2.0)
    unsharp = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)
    return unsharp

# --- ANA İŞLEM ---

def main():
    # Klasör yapısını temizle ve oluştur
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

    print("Veri yükleniyor...")
    df = pd.read_csv(CSV_PATH)
    
    # Sadece klasörde mevcut olan resimleri işle (Hata almamak için)
    existing_images = [f.split('.')[0] for f in os.listdir(SOURCE_IMG_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))]
    df = df[df['image_id'].isin(existing_images)]
    
    unique_ids = df['image_id'].unique()
    print(f"İşlenecek toplam resim sayısı: {len(unique_ids)}")

    # Veriyi Bölme (Train / Val / Test)
    train_ids, test_val_ids = train_test_split(unique_ids, test_size=(VAL_SIZE + TEST_SIZE), random_state=42)
    val_ids, test_ids = train_test_split(test_val_ids, test_size=(TEST_SIZE / (VAL_SIZE + TEST_SIZE)), random_state=42)

    # ID Haritası
    split_map = {}
    for i in train_ids: split_map[i] = 'train'
    for i in val_ids: split_map[i] = 'val'
    for i in test_ids: split_map[i] = 'test'

    print("Hibrit RGB Görüntüler Oluşturuluyor...")
    
    for img_id in tqdm(unique_ids):
        # 1. Resmi Bul ve Oku
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png']:
            path = os.path.join(SOURCE_IMG_DIR, f"{img_id}{ext}")
            if os.path.exists(path):
                img_path = path
                break
        
        if img_path is None: continue

        # Grayscale Oku
        img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img_gray is None: continue

        h_org, w_org = img_gray.shape

        # 2. ÜÇ FARKLI FİLTREYİ UYGULA (Stratejimiz)
        ch_clahe = apply_clahe(img_gray)    # Doku
        ch_gamma = apply_gamma(img_gray)    # Yoğunluk
        ch_sharpen = apply_sharpen(img_gray) # Kenar

        # 3. Kanalları Birleştir (OpenCV BGR formatında kaydeder)
        # B: Sharpen, G: Gamma, R: CLAHE
        merged_img = cv2.merge([ch_sharpen, ch_gamma, ch_clahe])

        # 4. Resize (640x640) - Eğitim Hızı İçin
        resized_img = cv2.resize(merged_img, (IMG_SIZE, IMG_SIZE))

        # 5. Resmi Kaydet
        split = split_map[img_id]
        save_img_path = os.path.join(OUTPUT_DIR, 'images', split, f"{img_id}.jpg")
        cv2.imwrite(save_img_path, resized_img)

        # 6. Etiketleri (.txt) Oluştur
        img_df = df[df['image_id'] == img_id]
        label_path = os.path.join(OUTPUT_DIR, 'labels', split, f"{img_id}.txt")
        
        with open(label_path, 'w') as f:
            for _, row in img_df.iterrows():
                # Koordinatları al
                x_min, y_min = row['x_min'], row['y_min']
                x_max, y_max = row['x_max'], row['y_max']
                class_id = int(row['class_id'])

                # YOLO Formatına Dönüştür (Normalize Et)
                center_x = (x_min + x_max) / 2.0
                center_y = (y_min + y_max) / 2.0
                width = x_max - x_min
                height = y_max - y_min

                # Orijinal boyutlara bölerek 0-1 arasına çek
                norm_cx = center_x / w_org
                norm_cy = center_y / h_org
                norm_w = width / w_org
                norm_h = height / h_org

                # Sınırları sabitle (0-1 dışına çıkmasın)
                norm_cx = max(0, min(1, norm_cx))
                norm_cy = max(0, min(1, norm_cy))
                norm_w = max(0, min(1, norm_w))
                norm_h = max(0, min(1, norm_h))

                f.write(f"{class_id} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}\n")

    print(f"\n✅ İşlem Tamamlandı!")
    print(f"Dataset şurada hazır: {os.path.abspath(OUTPUT_DIR)}")
    print("Sıradaki Adım: Bu klasörü zipleyip Drive'a yüklemek.")

if __name__ == "__main__":
    main()