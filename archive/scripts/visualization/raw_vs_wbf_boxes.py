import pandas as pd
import cv2
import os
import numpy as np
import random
from tqdm import tqdm

# --- AYARLAR ---
# Resimlerin bulunduğu klasör (Yerel diskindeki klasör)
IMAGE_FOLDER = 'filtered_images_wbf' 
# Orijinal CSV dosyası (3 radyologun ham verisi)
OLD_CSV_PATH = 'train.csv' 
# Temizlenmiş CSV dosyası (WBF uygulanmış veri)
NEW_CSV_PATH = 'train_wbf_optimized.csv' 

# Sınıf ID'leri ve Renkleri Eşleştirme (Görselleştirme için)
CLASS_COLORS = {
    0: (0, 0, 255),    # Kırmızı (Aortic enlargement)
    1: (0, 255, 0),    # Yeşil (Atelectasis)
    3: (255, 0, 0),    # Mavi (Cardiomegaly)
    8: (0, 255, 255),  # Sarı (Nodule/Mass)
    # Diğer sınıfları ihtiyacına göre ekleyebilirsin
}

def load_data(csv_path):
    """CSV dosyasını yükler ve kullanıma hazır hale getirir."""
    df = pd.read_csv(csv_path)
    # Sadece kutu içeren satırları filtrele (No finding'i çıkar)
    if 'x_min' in df.columns:
        df = df.dropna(subset=['x_min'])
    return df

def draw_boxes(image, boxes_df, color_map, source_label):
    """Verilen DataFrame'deki kutuları resme çizer ve okunurluğu artırır."""
    if boxes_df.empty:
        cv2.putText(image, f"{source_label} (NO BOXES)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return image
        
    for index, row in boxes_df.iterrows():
        x1, y1 = int(row['x_min']), int(row['y_min'])
        x2, y2 = int(row['x_max']), int(row['y_max'])
        class_id = row['class_id']
        class_name = row['class_name']
        
        color = color_map.get(class_id, (255, 255, 255)) # Bilinmeyenler için beyaz
        
        # Etiket metnini hazırla (Tam isim kullanılacak)
        label_text = f"{class_name} ({source_label})" 
        
        # --- OKUNAKLILIK ARTTIRMA BAŞLANGIÇ ---
        
        # Metin boyutunu hesapla
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7 # Yazı boyutunu biraz küçülttük ki sığsın
        font_thickness = 3 # Kalınlığı artırdık
        
        (text_width, text_height), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        
        # Metin konumunu belirle (Kutudan biraz yukarıda ve solda)
        text_x = x1 # Metni kutunun başlangıcına hizala
        text_y = y1 - 10 # Kutunun 10 piksel üstüne
        
        # Arka plan için dikdörtgenin koordinatları
        # (Metin + daha büyük bir marjin ekleyelim)
        rect_padding = 5 # Ekstra boşluk
        rect_x1 = text_x - rect_padding
        rect_y1 = text_y - text_height - rect_padding
        rect_x2 = text_x + text_width + rect_padding
        rect_y2 = text_y + baseline + rect_padding # Baseline'ı da dahil et
        
        # Sınır kontrolü yapalım (negatif koordinatları düzelt)
        rect_x1 = max(0, rect_x1)
        rect_y1 = max(0, rect_y1)
        
        # 1. Siyah Arka Planı Çiz
        cv2.rectangle(image, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), cv2.FILLED) 
        
        # 2. Kutuyu Çiz (Kalıntı 3 olsun)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3) 
        
        # 3. Metni Çiz (Arka planın üstüne)
        cv2.putText(image, label_text, (text_x, text_y), font, font_scale, color, font_thickness, cv2.LINE_AA) 
        
        # --- OKUNAKLILIK ARTTIRMA SONU ---
        
    return image

def main():
    # 1. Veriyi Yükle
    try:
        old_df = load_data(OLD_CSV_PATH)
        new_df = load_data(NEW_CSV_PATH)
    except FileNotFoundError as e:
        print(f"HATA: Dosya bulunamadı: {e}")
        print("Lütfen OLD_CSV_PATH ve NEW_CSV_PATH ayarlarını kontrol et.")
        return

    # 2. Resim ID'lerini Eşitle (Hem eski hem de yeni veride olanları al)
    old_ids = set(old_df['image_id'].unique())
    new_ids = set(new_df['image_id'].unique())
    
    # Her iki veri setinde de kutusu olan resim ID'leri
    common_ids = list(old_ids.intersection(new_ids))

    if not common_ids:
        print("HATA: Ortak kutulu resim ID'si bulunamadı!")
        print("CSV'lerin doğru yüklendiğinden ve 'image_id' sütunlarının eşleştiğinden emin ol.")
        return

    print(f"Toplam karşılaştırma yapılacak {len(common_ids)} resim bulundu.")
    
    # 3. Ana Döngü
    cv2.namedWindow("Box Comparison (Q/ESC for Next/Exit)", cv2.WINDOW_NORMAL)
    
    # Resim ID'lerini rastgele karıştır
    random.shuffle(common_ids) 
    
    for img_id in tqdm(common_ids, desc="Resimler Karşılaştırılıyor"):
        img_file_path = None
        
        # Resim dosyasını bul (uzantı kontrolü)
        for ext in ['.jpg', '.jpeg', '.png']:
            path = os.path.join(IMAGE_FOLDER, f"{img_id}{ext}")
            if os.path.exists(path):
                img_file_path = path
                break
        
        if img_file_path is None:
            # Resim dosyası bulunamazsa atla
            continue

        # Resmi yükle
        img_org = cv2.imread(img_file_path)
        if img_org is None:
            continue
            
        # 4. Görüntüleri Hazırla
        # Kopyalarını al ki üzerine çizim yapabilelim
        img_old = img_org.copy()
        img_new = img_org.copy()
        
        # Karşılaştırma başlıklarını ekle
        cv2.putText(img_old, "Original/Raw Data (3 Radiologists)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img_new, "WBF Cleaned Data (Single Box)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3, cv2.LINE_AA)
        
        # 5. Kutuları Çiz
        # Eski Veri (3 radyo logdan gelen tüm kutular)
        old_boxes = old_df[old_df['image_id'] == img_id]
        img_old_drawn = draw_boxes(img_old, old_boxes, CLASS_COLORS, "RAW")
        
        # Yeni Veri (WBF ile birleştirilmiş kutular)
        new_boxes = new_df[new_df['image_id'] == img_id]
        img_new_drawn = draw_boxes(img_new, new_boxes, CLASS_COLORS, "WBF")
        
        # 6. Yan Yana Birleştir ve Göster
        # Görüntü boyutlarını eşitlemek için resize yap (farklı boyutlar sorun çıkarabilir)
        max_h = max(img_old_drawn.shape[0], img_new_drawn.shape[0])
        max_w = max(img_old_drawn.shape[1], img_new_drawn.shape[1])

        # Yan yana birleştirme (concatenation)
        combined_img = np.concatenate((img_old_drawn, img_new_drawn), axis=1)

        cv2.imshow("Box Comparison (Q/ESC for Next/Exit)", combined_img)
        
        # 7. Tuş Kontrolü
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q'): # 'q' tuşuna basınca rastgele yeni resme geç
            continue
        elif key == 27: # ESC tuşuna basınca programı kapat
            break

    cv2.destroyAllWindows()
    print("\nKarşılaştırma tamamlandı.")

if __name__ == "__main__":
    main()