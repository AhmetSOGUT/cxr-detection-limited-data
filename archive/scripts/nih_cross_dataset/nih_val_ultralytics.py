from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"C:\Users\Ahmet\Desktop\BMT-360\best.pt")

    results = model.val(
        data=r"D:\NIH-ChestXRay\nih_cross_allbbox\nih_cross_allbbox.yaml",
        split="val",
        imgsz=640,
        iou=0.5,
        conf=0.001,
        classes=[1, 3, 4, 6, 8, 10, 11, 12, 13],
        plots=True,
        workers=0
    )

    print("\n" + "="*80)
    print("Table 7. Cross-dataset detection performance on NIH ChestX-ray (BBox subset)")
    print("="*80)
    
    # Tablo Başlığı
    print(f"{'Class':<20} | {'Precision':<10} | {'Recall':<10} | {'mAP50':<10} | {'mAP50-95':<10}")
    print("-"*70)
    
    # Genel (All) Performans Satırı
    print(f"{'All':<20} | {results.box.mp:<10.3f} | {results.box.mr:<10.3f} | {results.box.map50:<10.3f} | {results.box.map:<10.3f}")
    print("-"*70)
    
    # Sınıf bazlı detaylar (Sadece valide edilen sınıflar için)
    # results.box.ap_class_index bize değerlendirilen sınıfların indekslerini verir
    for i, class_idx in enumerate(results.box.ap_class_index):
        class_name = results.names[class_idx]
        
        # Sınıf bazlı metrikleri çekiyoruz
        p = results.box.p[i]       # Sınıfın hassasiyeti
        r = results.box.r[i]       # Sınıfın duyarlılığı
        ap50 = results.box.ap50[i] # Sınıfın mAP50 değeri
        ap = results.box.ap[i]     # Sınıfın mAP50-95 değeri
        
        print(f"{class_name:<20} | {p:<10.3f} | {r:<10.3f} | {ap50:<10.3f} | {ap:<10.3f}")
        
    print("="*80)