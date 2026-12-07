import pandas as pd
from ensemble_boxes import weighted_boxes_fusion
from tqdm import tqdm

# --- GÜNCELLENMİŞ AYARLAR ---
IOU_THRESHOLD = 0.35  # 0.5'ten 0.35'e çektik (Daha agresif birleştirme)
SKIP_BOX_THR = 0.0001
INPUT_CSV = 'train.csv'
OUTPUT_CSV = 'train_wbf_optimized.csv'   # repamksolfınjas 200 aıosjf

# Veriyi Yükle
df = pd.read_csv(INPUT_CSV)

# --- KRİTİK ADIM: Sınıf Birleştirme (Mapping) ---
# Nodule (ID: ?) ve Mass (ID: ?) sınıflarını kontrol edip birleştirelim.
# Genelde Nodule/Mass ayrımı zordur, bunları "Nodule-Mass" olarak tek sınıf yapıyoruz.
# Önce hangi class ID'lerin ne olduğuna bakalım:
class_map = df[['class_name', 'class_id']].drop_duplicates().set_index('class_name')['class_id'].to_dict()
print("Mevcut Sınıflar:", class_map)

# Eğer 'Nodule/Mass' zaten tek sınıfsa sorun yok. Ama ayrıysalar birleştirmeliyiz.
# VinDr verisetinde genelde 'Nodule/Mass' diye geçer ama 'Mass' ve 'Nodule' diye ayrılabiliyor.
# Eğer Kaggle versiyonunda bunlar zaten 'Nodule/Mass' ise (ki çıktıda öyle görünüyordu),
# o zaman sorun farklı sınıfların çakışmasıdır (Örn: Pneumonia vs Consolidation).

# STRATEJİ:
# Radyologlar arası fikir ayrılığını çözmek için IoU düşürmek en etkili yoldur.
# Ayrıca kutu koordinatlarını normalize edelim.

df_findings = df[df['class_name'] != 'No finding'].copy()

results = []
image_ids = df_findings['image_id'].unique()

print(f"Toplam {len(image_ids)} görüntü işleniyor (IoU: {IOU_THRESHOLD})...")

for img_id in tqdm(image_ids):
    records = df_findings[df_findings['image_id'] == img_id]
    
    boxes = records[['x_min', 'y_min', 'x_max', 'y_max']].values.tolist()
    labels = records['class_id'].values.tolist()
    scores = [1.0] * len(labels)
    
    # WBF Hazırlığı
    max_value = 10000.0
    boxes_list = [[ [c / max_value for c in box] for box in boxes ]]
    scores_list = [scores]
    labels_list = [labels]
    
    # WBF Çalıştır
    boxes_out, scores_out, labels_out = weighted_boxes_fusion(
        boxes_list, 
        scores_list, 
        labels_list, 
        weights=None, 
        iou_thr=IOU_THRESHOLD, 
        skip_box_thr=SKIP_BOX_THR
    )
    
    for box, label, score in zip(boxes_out, labels_out, scores_out):
        results.append({
            'image_id': img_id,
            'class_id': int(label),
            'class_name': records[records['class_id'] == int(label)]['class_name'].iloc[0],
            'rad_id': 'wbf',
            'x_min': box[0] * max_value,
            'y_min': box[1] * max_value,
            'x_max': box[2] * max_value,
            'y_max': box[3] * max_value
        })

df_wbf = pd.DataFrame(results)
print(f"WBF öncesi: {len(df_findings)}")
print(f"WBF sonrası: {len(df_wbf)}")
df_wbf.to_csv(OUTPUT_CSV, index=False)