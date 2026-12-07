import os
import random
import cv2
import matplotlib.pyplot as plt

# ---- Ayarlar ----
DATASET_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\rgb_vindr"
IMG_DIR = os.path.join(DATASET_DIR, "images", "train")
LBL_DIR = os.path.join(DATASET_DIR, "labels", "train")

NUM_SAMPLES = 1  # kaç örnek göstermek istiyorsun


# ---- Yardımcı fonksiyon: YOLO bbox'u çiz ----
def draw_yolo_boxes(img, label_path):
    h, w, _ = img.shape

    if not os.path.exists(label_path):
        return img   # label yoksa resim aynen döner

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        
        class_id, cx, cy, bw, bh = parts
        cx = float(cx) * w
        cy = float(cy) * h
        bw = float(bw) * w
        bh = float(bh) * h

        x1 = int(cx - bw/2)
        y1 = int(cy - bh/2)
        x2 = int(cx + bw/2)
        y2 = int(cy + bh/2)

        # BBox çiz
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"cls {class_id}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    return img


# ---- Rastgele 5 görsel seç ----
all_images = [f for f in os.listdir(IMG_DIR) if f.endswith((".jpg", ".png"))]
sample_images = random.sample(all_images, NUM_SAMPLES)

print("Seçilen görseller:", sample_images)

# ---- Görselleri göster ----
plt.figure(figsize=(15, 10))

for i, img_name in enumerate(sample_images):
    img_path = os.path.join(IMG_DIR, img_name)
    lbl_path = os.path.join(LBL_DIR, img_name.replace(".jpg", ".txt"))

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_with_boxes = draw_yolo_boxes(img.copy(), lbl_path)

    plt.subplot(2, 3, i+1)
    plt.imshow(img_with_boxes)
    plt.title(img_name)
    plt.axis("off")

plt.tight_layout()
plt.show()
