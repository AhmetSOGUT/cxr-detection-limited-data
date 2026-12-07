import os
import cv2
import numpy as np

# ========= AYARLAR =========
# Buradaki yolları kendi bilgisayarına göre güncelle
IMAGE_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr\images\train"
LABEL_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr\labels\train"

# VinDr-CXR Sınıf Listesi
class_names = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", 
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass", 
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis"
]

# Görsel Küçültme Oranı (Ekrana sığması için 0.2 = %20 boyut)
SCALE_FACTOR = 0.3

# ========= HAFİF HİBRİT FONKSİYONLARI (hafif_rgb.py'den) =========

def apply_clahe(img):
    """Hafif Kontrast (ClipLimit=1.5)"""
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))
    return clahe.apply(img)

def apply_gamma(img, gamma=1.2):
    """Hafif Aydınlatma (Gamma=1.2)"""
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

def draw_yolo(img, label_path, color):
    if not os.path.exists(label_path):
        return img
    h, w, _ = img.shape
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5: continue
            
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            
            x1 = int((cx - bw/2) * w)
            y1 = int((cy - bh/2) * h)
            x2 = int((cx + bw/2) * w)
            y2 = int((cy + bh/2) * h)
            
            # Kutu ve Etiket Çizimi
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 8)
            name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            cv2.putText(img, name, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 3.0, color, 6)
    return img

# ========= ANA DÖNGÜ =========

image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for fname in image_files:
    img_path = os.path.join(IMAGE_DIR, fname)
    label_path = os.path.join(LABEL_DIR, fname.rsplit('.', 1)[0] + ".txt")
    
    img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None: continue
    
    # --- SOL TARAF: Orijinal (Beyaz Kutular) ---
    left_side = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    left_side = draw_yolo(left_side, label_path, color=(255, 255, 255))
    
    # --- SAĞ TARAF: Hafif Hibrit (Yeşil Kutular) ---
    # B: Orijinal, G: CLAHE 1.5, R: Gamma 1.2
    ch_raw = img_gray
    ch_clahe = apply_clahe(img_gray)
    ch_gamma = apply_gamma(img_gray, 1.2)
    right_side = cv2.merge([ch_raw, ch_clahe, ch_gamma])
    right_side = draw_yolo(right_side, label_path, color=(0, 255, 0))
    
    # --- BİRLEŞTİRME VE GÖSTERME ---
    combined = np.hstack((left_side, right_side))
    
    # Ekrana sığdırma
    new_w = int(combined.shape[1] * SCALE_FACTOR)
    new_h = int(combined.shape[0] * SCALE_FACTOR)
    resized = cv2.resize(combined, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Başlık Bilgisi
    cv2.putText(resized, "", 
                (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    
    cv2.imshow("Karsilastirma (Sonraki: 'q', Cikis: ESC)", resized)
    
    key = cv2.waitKey(0)
    if key == 27: break
    elif key == ord('q'): continue

cv2.destroyAllWindows()