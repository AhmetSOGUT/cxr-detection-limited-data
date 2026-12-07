import os
import cv2
import numpy as np
import pandas as pd

# 1. Klasör Yolları (Kendi bilgisayarına göre güncelle)
images_dir = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr\images\train"
# Senin paylaştığın CSV dosyaları
train_csv = 'train.csv' 
wbf_csv = 'train_wbf_optimized.csv'

# 2. Verileri Yükle ve Hazırla
df_orig = pd.read_csv(train_csv)
df_wbf = pd.read_csv(wbf_csv)

# "No finding" (Anomali yok) olan satırları ele (Kutu çizilemez)
df_orig = df_orig.dropna(subset=['x_min'])
df_wbf = df_wbf.dropna(subset=['x_min'])

# WBF uygulanmış görüntülerin listesini al
image_ids = df_wbf['image_id'].unique()

def draw_boxes_from_df(img, df_subset, color, label_prefix=""):
    for _, row in df_subset.iterrows():
        # Koordinatları tam sayıya çevir
        x1, y1, x2, y2 = int(row['x_min']), int(row['y_min']), int(row['x_max']), int(row['y_max'])
        label = str(row['class_name'])
        
        # Kutuyu çiz (Kalınlık 8: Orijinal boyutta net görünür)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 8)
        # Metni yaz
        cv2.putText(img, f"{label_prefix}{label}", (x1, y1 - 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, color, 6)
    return img

# 3. Görselleştirme Döngüsü
scale_factor = 0.3 # EKRANA SIĞMAZSA 0.1 YAPABİLİRSİN

print(f"Toplam {len(image_ids)} görüntülü analiz ediliyor...")

for img_id in image_ids:
    # Görüntü yolunu kontrol et (.jpg veya .png olabilir)
    img_path = os.path.join(images_dir, f"{img_id}.jpg")
    if not os.path.exists(img_path):
        img_path = os.path.join(images_dir, f"{img_id}.png")
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"Hata: {img_id} bulunamadı.")
        continue
    
    # Orijinal ve WBF kopyaları
    img_orig = img.copy()
    img_wbf = img.copy()
    
    # İlgili görüntüye ait kutuları filtrele
    boxes_orig = df_orig[df_orig['image_id'] == img_id]
    boxes_wbf = df_wbf[df_wbf['image_id'] == img_id]
    
    # Kutuları Çiz (Kırmızı: Orijinal, Yeşil: WBF)
    img_orig = draw_boxes_from_df(img_orig, boxes_orig, (0, 0, 255))
    img_wbf = draw_boxes_from_df(img_wbf, boxes_wbf, (0, 255, 0))
    
    # Yan yana birleştir
    combined = np.hstack((img_orig, img_wbf))
    
    # Küçült (Ekrana sığdırma)
    new_w = int(combined.shape[1] * scale_factor)
    new_h = int(combined.shape[0] * scale_factor)
    resized = cv2.resize(combined, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Üst Bilgi Yazısı
    cv2.putText(resized, "", 
                (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    
    cv2.imshow('WBF Karsilastirma (Gecmek icin tus, cikis icin ESC)', resized)
    
    key = cv2.waitKey(0)
    if key == 27: # ESC tuşu
        break

cv2.destroyAllWindows()