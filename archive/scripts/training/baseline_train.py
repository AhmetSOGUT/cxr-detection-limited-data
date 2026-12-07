from ultralytics import YOLO

# ------------------------------------------------------------
# 1) DÜZ YOLOv8m EĞİTİMİ
# ------------------------------------------------------------
print("\n" + "="*60)
print("1) YOLOv8m (orijinal) EĞİTİMİ BAŞLIYOR")
print("="*60)

# COCO pretrain'den başlayıp VinDR'e fine-tune
model_base = YOLO('yolov8m.pt')   # internet yoksa .pt yolunu Drive'dan ver

results_yolov8m = model_base.train(
        # Dataset
    data='/content/yolo_work/dataset/base_vindr/data.yaml',
        epochs=150,
        batch=16,
        imgsz=640,
        device=device,
        workers=8,

        seed=42,
        deterministic=True,

        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        patience=20,
        dropout=0.2,

        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=0.0,
        mixup=0.0,
        auto_augment='randaugment',
        erasing=0.4,
        close_mosaic=10,

        amp=True,           # ← açık olmalı
        # pretrained=False  ← bu satırı sil, default True kalsın

        val=True,
        save=True,
        project='/content/drive/MyDrive/Bitirme/VinDR',
        name='baseline_v2',
        exist_ok=True,
        verbose=True,
        plots=True,
        cache=False,
)

print("\n" + "="*60)
print("YOLOv8m EĞİTİMİ TAMAMLANDI!")
print("="*60)