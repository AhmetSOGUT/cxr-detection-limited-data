from ultralytics import YOLO

# Modeli oluştur
model = YOLO('yolov8-cbam.yaml')

# Model yapısını kontrol et
model.info()

data = "C:/Users/Ahmet/Desktop/BMT-360/work/base_vindr/data.yaml"

# Eğitime başla
model.train(
    data=data,  # senin veri seti config'in
    epochs=150,
    imgsz=640,
    batch=16,
    device='cpu',
    name='yolov8m-cbam'
)