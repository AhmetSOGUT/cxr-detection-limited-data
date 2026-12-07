import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import os
import glob
from pathlib import Path
import yaml
import json
from PIL import Image

# Sayfa ayarları
st.set_page_config(
    page_title="YOLO Model Değerlendirme",
    page_icon="🎯",
    layout="wide"
)

# CSS - Koyu mod uyumlu
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    h1 {
        color: #667eea;
        text-align: center;
    }
    .metric-box {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        text-align: center;
        margin: 10px 0;
    }
    .metric-value {
        font-size: 2.5em;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        font-size: 0.9em;
        color: #6c757d;
        text-transform: uppercase;
    }
    .image-grid {
        border: 2px solid #ddd;
        border-radius: 8px;
        padding: 5px;
        transition: all 0.3s;
    }
    .image-grid:hover {
        border-color: #667eea;
        transform: scale(1.02);
    }
    
    /* Expander stilleri - Koyu mod düzeltmesi */
    div[data-testid="stExpander"] {
        background-color: rgba(255, 255, 255, 0.95) !important;
        border: 1px solid #dee2e6 !important;
        border-radius: 8px !important;
        margin-bottom: 15px !important;
        padding: 5px !important;
    }
    
    div[data-testid="stExpander"] details {
        background-color: transparent !important;
    }
    
    div[data-testid="stExpander"] summary {
        background-color: #f8f9fa !important;
        border-radius: 5px !important;
        padding: 12px 15px !important;
        font-weight: 600 !important;
        color: #212529 !important;
        cursor: pointer !important;
    }
    
    div[data-testid="stExpander"] summary:hover {
        background-color: #e9ecef !important;
    }
    
    /* Expander içeriği */
    div[data-testid="stExpander"] div[role="region"] {
        background-color: white !important;
        padding: 15px !important;
        border-radius: 0 0 5px 5px !important;
        color: #212529 !important;
    }
    
    /* Expander içindeki tüm metinler */
    div[data-testid="stExpander"] p,
    div[data-testid="stExpander"] li,
    div[data-testid="stExpander"] span,
    div[data-testid="stExpander"] div {
        color: #212529 !important;
    }
    
    /* Expander içindeki başlıklar */
    div[data-testid="stExpander"] h1,
    div[data-testid="stExpander"] h2,
    div[data-testid="stExpander"] h3,
    div[data-testid="stExpander"] h4 {
        color: #667eea !important;
    }
    
    /* Markdown içeriği */
    div[data-testid="stExpander"] .stMarkdown {
        color: #212529 !important;
    }
</style>
""", unsafe_allow_html=True)

# Başlık
st.title("🎯 YOLO Model Değerlendirme")

# GÖMÜLÜ YOLLAR
MODEL_PATH = r"C:\Users\Ahmet\Desktop\eğitim sonuçları\New_Best_0.375\weights\best.pt"
DATASET_PATH = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr"
RESULTS_PATH = r"C:\Users\Ahmet\Desktop\sonuclar"

# Sonuçlar klasörünü oluştur
os.makedirs(RESULTS_PATH, exist_ok=True)

# Session state
if 'model' not in st.session_state:
    st.session_state.model = None
    st.session_state.class_names = []
    st.session_state.current_result = None
    st.session_state.selected_image_path = None
    st.session_state.selected_image_name = None
    st.session_state.page = 0
    st.session_state.show_images = False
    st.session_state.page_counter = 0

# ======================== FONKSİYONLAR ========================

def load_yolo_labels(label_path):
    """YOLO label dosyasını oku"""
    boxes = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append({
                        'class_id': int(parts[0]),
                        'x_center': float(parts[1]),
                        'y_center': float(parts[2]),
                        'width': float(parts[3]),
                        'height': float(parts[4])
                    })
    return boxes

def yolo_to_xyxy(box, img_width, img_height):
    """YOLO -> xyxy formatına çevir"""
    x_center = box['x_center'] * img_width
    y_center = box['y_center'] * img_height
    w = box['width'] * img_width
    h = box['height'] * img_height
    
    x1 = int(x_center - w/2)
    y1 = int(y_center - h/2)
    x2 = int(x_center + w/2)
    y2 = int(y_center + h/2)
    
    return x1, y1, x2, y2

def calculate_iou(box1, box2):
    """IoU hesapla"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def calculate_metrics(gt_boxes, pred_boxes, img_width, img_height, iou_threshold=0.5):
    """TP, FP, FN hesapla ve metrikler üret"""
    gt_xyxy = []
    for box in gt_boxes:
        x1, y1, x2, y2 = yolo_to_xyxy(box, img_width, img_height)
        gt_xyxy.append({
            'bbox': (x1, y1, x2, y2),
            'class_id': box['class_id'],
            'matched': False
        })
    
    pred_xyxy = []
    for box in pred_boxes:
        pred_xyxy.append({
            'bbox': tuple(map(int, box['bbox'])),
            'class_id': box['class_id'],
            'confidence': box['confidence'],
            'matched': False
        })
    
    tp = 0
    fp = 0
    fn = 0
    
    matches = []
    
    for pred in pred_xyxy:
        best_iou = 0
        best_gt_idx = -1
        
        for idx, gt in enumerate(gt_xyxy):
            if gt['matched']:
                continue
            
            if pred['class_id'] == gt['class_id']:
                iou = calculate_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx
        
        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            gt_xyxy[best_gt_idx]['matched'] = True
            pred['matched'] = True
            matches.append({
                'pred_idx': pred_xyxy.index(pred),
                'gt_idx': best_gt_idx,
                'iou': best_iou,
                'class_id': pred['class_id']
            })
        else:
            fp += 1
    
    fn = sum(1 for gt in gt_xyxy if not gt['matched'])
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'matches': matches,
        'gt_details': gt_xyxy,
        'pred_details': pred_xyxy
    }

def draw_boxes(image, boxes, class_names, color, is_prediction=False):
    """Kutuları çiz"""
    img_copy = image.copy()
    
    for box in boxes:
        if is_prediction:
            x1, y1, x2, y2 = map(int, box['bbox'])
            class_id = int(box['class_id'])
            conf = box['confidence']
        else:
            x1, y1, x2, y2 = yolo_to_xyxy(box, image.shape[1], image.shape[0])
            class_id = box['class_id']
            conf = None
        
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 3)
        
        class_name = class_names[class_id] if class_id < len(class_names) else f"Class {class_id}"
        label = f"{class_name} {conf:.2f}" if conf else class_name
        
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_copy, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), color, -1)
        cv2.putText(img_copy, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return img_copy

# ======================== MODEL YÜKLEME ========================

if st.session_state.model is None:
    if os.path.exists(MODEL_PATH):
        with st.spinner("🔥 Model yükleniyor..."):
            try:
                st.session_state.model = YOLO(MODEL_PATH)
                if hasattr(st.session_state.model, 'names'):
                    st.session_state.class_names = list(st.session_state.model.names.values())
                st.success(f"✅ Model yüklendi: {MODEL_PATH}")
            except Exception as e:
                st.error(f"❌ Model yüklenemedi: {str(e)}")
    else:
        st.error(f"❌ Model bulunamadı: {MODEL_PATH}")
        st.stop()

# ======================== ANA SEKMELER ========================

tab1, tab2, tab3 = st.tabs(["🏠 Ana Sayfa", "📊 Model Metrikleri", "➕ Sonuç Ekle"])

# ======================== ANA SAYFA ========================
with tab1:
    st.markdown("### Tek Görsel Üzerinde Detaylı Analiz")
    
    # Görsel listesi
    val_images_path = os.path.join(DATASET_PATH, "images", "val")
    if not os.path.exists(val_images_path):
        st.error(f"❌ Validation images klasörü bulunamadı: {val_images_path}")
        st.stop()

    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(glob.glob(os.path.join(val_images_path, ext)))

    if not image_files:
        st.error(f"❌ {val_images_path} içinde görsel bulunamadı!")
        st.stop()

    # GÖRSEL SEÇİMİ
    st.markdown("---")
    st.header("🔍 Görsel Seçimi ve Analiz")

    # Görselleri göster/gizle butonu
    if st.button("📂 Görselleri Göster/Gizle", use_container_width=True, key="toggle_images"):
        st.session_state.show_images = not st.session_state.show_images
        st.rerun()

    # Sayfalama ayarları
    images_per_page = 30
    total_pages = (len(image_files) - 1) // images_per_page + 1

    st.write(f"📊 Toplam **{len(image_files)}** görsel mevcut | **{total_pages}** sayfa")

    # Görseller gösteriliyorsa
    if st.session_state.show_images:
        # Sayfa kontrolü
        col_prev, col_page, col_next = st.columns([1, 2, 1])

        with col_prev:
            if st.button("⬅️ Önceki", disabled=st.session_state.page == 0, use_container_width=True, key="prev_btn"):
                st.session_state.page -= 1
                st.session_state.page_counter += 1
                st.rerun()

        with col_page:
            new_page = st.number_input(
                f"Sayfa ({st.session_state.page + 1} / {total_pages}):", 
                min_value=1, 
                max_value=total_pages, 
                value=st.session_state.page + 1,
                step=1,
                key=f"page_input_{st.session_state.page_counter}",
                label_visibility="visible"
            )
            if new_page - 1 != st.session_state.page:
                st.session_state.page = new_page - 1
                st.session_state.page_counter += 1
                st.rerun()

        with col_next:
            if st.button("Sonraki ➡️", disabled=st.session_state.page >= total_pages - 1, use_container_width=True, key="next_btn"):
                st.session_state.page += 1
                st.session_state.page_counter += 1
                st.rerun()

        # Mevcut sayfadaki görseller
        start_idx = st.session_state.page * images_per_page
        end_idx = min(start_idx + images_per_page, len(image_files))
        current_page_images = image_files[start_idx:end_idx]

        # Grid düzeni
        cols_per_row = 5

        for i in range(0, len(current_page_images), cols_per_row):
            cols = st.columns(cols_per_row)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(current_page_images):
                    with col:
                        img_path = current_page_images[idx]
                        img_name = os.path.basename(img_path)
                        global_idx = start_idx + idx
                        
                        img_preview = cv2.imread(img_path)
                        if img_preview is not None:
                            h, w = img_preview.shape[:2]
                            scale = 150 / max(h, w)
                            img_preview = cv2.resize(img_preview, (int(w*scale), int(h*scale)))
                            img_preview = cv2.cvtColor(img_preview, cv2.COLOR_BGR2RGB)
                            
                            st.image(img_preview, use_container_width=True)
                            
                            button_label = "✅ Seçili" if st.session_state.selected_image_path == img_path else "Seç"
                            button_type = "primary" if st.session_state.selected_image_path == img_path else "secondary"
                            
                            if st.button(button_label, key=f"btn_{global_idx}_{st.session_state.page_counter}", use_container_width=True, type=button_type):
                                st.session_state.selected_image_path = img_path
                                st.session_state.selected_image_name = img_name
                                st.rerun()

    # Seçili görseli göster
    st.markdown("---")
    if st.session_state.selected_image_path:
        st.success(f"✅ Seçili Görsel: **{st.session_state.selected_image_name}**")
    else:
        st.info("👆 Yukarıdaki butona tıklayıp bir görsel seçin")

    # Ayarlar
    st.subheader("⚙️ Tespit Ayarları")
    col1, col2 = st.columns(2)

    with col1:
        confidence_threshold = st.slider(
            "🎯 Güven Eşiği (Confidence Threshold):",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help="Model tahminlerinde minimum güven skoru."
        )

    with col2:
        iou_threshold = st.slider(
            "📏 IoU Eşiği (Matching Threshold):",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="Ground Truth ile tahmin arasındaki minimum örtüşme oranı."
        )

    # Analiz butonu
    analyze_disabled = st.session_state.selected_image_path is None

    if st.button("🚀 Seçili Görseli Analiz Et", type="primary", disabled=analyze_disabled):
        selected_path = st.session_state.selected_image_path
        
        with st.spinner("🔄 Görsel analiz ediliyor..."):
            img = cv2.imread(selected_path)
            if img is None:
                st.error("❌ Görsel okunamadı!")
                st.stop()
            
            img_name = os.path.splitext(st.session_state.selected_image_name)[0]
            label_path = os.path.join(DATASET_PATH, "labels", "val", f"{img_name}.txt")
            gt_boxes = load_yolo_labels(label_path)
            
            results = st.session_state.model.predict(selected_path, conf=confidence_threshold, verbose=False)
            
            pred_boxes = []
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    pred_boxes.append({
                        'bbox': boxes.xyxy[i].cpu().numpy().tolist(),
                        'class_id': int(boxes.cls[i].cpu().numpy()),
                        'confidence': float(boxes.conf[i].cpu().numpy())
                    })
            
            metrics = calculate_metrics(
                gt_boxes, 
                pred_boxes, 
                img.shape[1], 
                img.shape[0],
                iou_threshold=iou_threshold
            )
            
            gt_image = draw_boxes(img, gt_boxes, st.session_state.class_names, (0, 255, 0), False)
            pred_image = draw_boxes(img, pred_boxes, st.session_state.class_names, (0, 0, 255), True)
            
            st.session_state.current_result = {
                'gt_image': cv2.cvtColor(gt_image, cv2.COLOR_BGR2RGB),
                'pred_image': cv2.cvtColor(pred_image, cv2.COLOR_BGR2RGB),
                'gt_boxes': gt_boxes,
                'pred_boxes': pred_boxes,
                'metrics': metrics,
                'filename': st.session_state.selected_image_name,
                'img_shape': img.shape,
                'confidence_threshold': confidence_threshold,
                'iou_threshold': iou_threshold
            }
        
        st.success("✅ Analiz tamamlandı!")

    # Sonuçları göster
    if st.session_state.current_result is not None:
        result = st.session_state.current_result
        
        st.markdown("---")
        st.header("📊 Analiz Sonuçları")
        st.info(f"📁 **Dosya:** {result['filename']}")
        
        # Metrikler
        st.subheader("📈 Performans Metrikleri")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{result['metrics']['tp']}</div>
                <div class="metric-label">True Positive</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{result['metrics']['fp']}</div>
                <div class="metric-label">False Positive</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{result['metrics']['fn']}</div>
                <div class="metric-label">False Negative</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{result['metrics']['precision']:.3f}</div>
                <div class="metric-label">Precision</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col5:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{result['metrics']['recall']:.3f}</div>
                <div class="metric-label">Recall</div>
            </div>
            """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{result['metrics']['f1_score']:.3f}</div>
                <div class="metric-label">F1-Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            total_detections = len(result['pred_boxes'])
            total_gt = len(result['gt_boxes'])
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{total_detections} / {total_gt}</div>
                <div class="metric-label">Tahmin / Gerçek</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Görsel karşılaştırma
        st.markdown("---")
        st.subheader("🖼️ Görsel Karşılaştırma")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🎯 Ground Truth (Gerçek Etiketler)**")
            st.image(result['gt_image'], use_container_width=True)
            st.caption(f"✅ {len(result['gt_boxes'])} kutu")
        
        with col2:
            st.markdown("**🤖 Model Tahminleri**")
            st.image(result['pred_image'], use_container_width=True)
            st.caption(f"🔍 {len(result['pred_boxes'])} kutu (Conf ≥ {result['confidence_threshold']})")
        
        # DEBUG BİLGİLERİ
        with st.expander("🔬 Detaylı Debug Bilgilerini Göster", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📌 Ground Truth Kutuları:**")
                if result['gt_boxes']:
                    for i, box in enumerate(result['gt_boxes']):
                        class_name = st.session_state.class_names[box['class_id']] if box['class_id'] < len(st.session_state.class_names) else f"Class {box['class_id']}"
                        x1, y1, x2, y2 = yolo_to_xyxy(box, result['img_shape'][1], result['img_shape'][0])
                        
                        st.write(f"**GT {i+1}:**")
                        st.write(f"- Class: **{class_name}** (ID: {box['class_id']})")
                        st.write(f"- YOLO: [{box['x_center']:.3f}, {box['y_center']:.3f}, {box['width']:.3f}, {box['height']:.3f}]")
                        st.write(f"- Pixel: [{x1}, {y1}, {x2}, {y2}]")
                        st.write("---")
                else:
                    st.write("❌ Ground truth kutu yok")
            
            with col2:
                st.markdown("**🤖 Model Tahminleri:**")
                if result['pred_boxes']:
                    for i, box in enumerate(result['pred_boxes']):
                        class_name = st.session_state.class_names[box['class_id']] if box['class_id'] < len(st.session_state.class_names) else f"Class {box['class_id']}"
                        
                        st.write(f"**Pred {i+1}:**")
                        st.write(f"- Class: **{class_name}** (ID: {box['class_id']})")
                        st.write(f"- Confidence: **{box['confidence']:.4f}**")
                        st.write(f"- Pixel: {[int(x) for x in box['bbox']]}")
                        
                        if result['gt_boxes']:
                            st.write(f"- **IoU ile GT'ler:**")
                            for j, gt in enumerate(result['gt_boxes']):
                                gt_xyxy = yolo_to_xyxy(gt, result['img_shape'][1], result['img_shape'][0])
                                pred_xyxy = tuple(map(int, box['bbox']))
                                iou = calculate_iou(pred_xyxy, gt_xyxy)
                                
                                if iou >= result['iou_threshold'] and box['class_id'] == gt['class_id']:
                                    st.success(f"  GT {j+1}: {iou:.3f} ✅ (Eşleşti!)")
                                elif iou > 0:
                                    st.warning(f"  GT {j+1}: {iou:.3f} (Class Match: {gt['class_id'] == box['class_id']})")
                                else:
                                    st.write(f"  GT {j+1}: {iou:.3f}")
                        
                        st.write("---")
                else:
                    st.write("❌ Model hiçbir tespit yapmadı")
        
        # Eşleşme detayları
        if result['metrics']['matches']:
            st.markdown("---")
            st.subheader("🔗 Eşleşen Tespitler (True Positives)")
            
            for match in result['metrics']['matches']:
                class_name = st.session_state.class_names[match['class_id']] if match['class_id'] < len(st.session_state.class_names) else f"Class {match['class_id']}"
                st.success(f"✅ **{class_name}** - Pred {match['pred_idx']+1} ↔️ GT {match['gt_idx']+1} | IoU: **{match['iou']:.3f}**")
        
        # Detaylı kutu bilgileri
        with st.expander("📋 Tüm Kutular Detaylı Liste", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Ground Truth Kutuları:**")
                if result['gt_boxes']:
                    for i, box in enumerate(result['gt_boxes']):
                        class_name = st.session_state.class_names[box['class_id']]
                        matched = result['metrics']['gt_details'][i]['matched']
                        status = "✅ Eşleşti (TP'ye katkı)" if matched else "❌ Eşleşmedi (FN)"
                        st.write(f"{i+1}. {class_name} - {status}")
                else:
                    st.write("Kutu yok")
            
            with col2:
                st.markdown("**Model Tahminleri:**")
                if result['pred_boxes']:
                    for i, box in enumerate(result['pred_boxes']):
                        class_name = st.session_state.class_names[box['class_id']]
                        conf = box['confidence']
                        matched = result['metrics']['pred_details'][i]['matched']
                        status = "✅ Doğru (TP)" if matched else "❌ Yanlış (FP)"
                        st.write(f"{i+1}. {class_name} ({conf:.2%}) - {status}")
                else:
                    st.write("Kutu yok")
        
        # Açıklama
        with st.expander("❓ Metrik Açıklamaları", expanded=False):
            st.markdown(f"""
            ### Temel Metrikler:
            - **True Positive (TP):** Model doğru tespit yaptı (IoU ≥ {result['iou_threshold']:.2f} ve doğru sınıf)
            - **False Positive (FP):** Model yanlış tespit yaptı (IoU < {result['iou_threshold']:.2f} veya yanlış sınıf)
            - **False Negative (FN):** Model gerçekte olan bir kutuyu tespit edemedi
            
            ### Performans Metrikleri:
            - **Precision:** TP / (TP + FP) = {result['metrics']['precision']:.3f}
              - Tahminlerin ne kadarı doğru? (Yüksek = az yanlış alarm)
            - **Recall:** TP / (TP + FN) = {result['metrics']['recall']:.3f}
              - Gerçek kutuların ne kadarını bulduk? (Yüksek = az kaçırma)
            - **F1-Score:** 2 × (Precision × Recall) / (Precision + Recall) = {result['metrics']['f1_score']:.3f}
              - Precision ve Recall'un harmonik ortalaması (dengeli ölçüm)
            
            ### IoU (Intersection over Union):
            - İki kutunun örtüşme oranı (0-1 arası)
            - IoU ≥ {result['iou_threshold']:.2f} → Eşleşme kabul edilir
            - IoU < {result['iou_threshold']:.2f} → Eşleşme reddedilir
            
            ### Mevcut Sonuçlar:
            - TP = {result['metrics']['tp']}: Doğru tespit edilen kutu sayısı
            - FP = {result['metrics']['fp']}: Yanlış tespit edilen kutu sayısı  
            - FN = {result['metrics']['fn']}: Kaçırılan gerçek kutu sayısı
            """)

# ======================== MODEL METRİKLERİ ========================
with tab2:
    st.markdown("### Model Test Sonuçları ve Performans Grafikleri")
    
    # Sonuçlar klasöründeki görselleri listele
    result_images = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        result_images.extend(glob.glob(os.path.join(RESULTS_PATH, ext)))
    
    if result_images:
        # Grid düzeni ile görselleri göster (2 sütun)
        cols_per_row = 2
        
        for i in range(0, len(result_images), cols_per_row):
            cols = st.columns(cols_per_row)
            
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(result_images):
                    with col:
                        img_path = result_images[idx]
                        img_name = os.path.basename(img_path)
                        
                        # Görseli göster
                        img = Image.open(img_path)
                        st.image(img, caption=img_name, use_container_width=True)
                        
                        # Silme butonu
                        if st.button(f"🗑️ Sil", key=f"delete_{img_name}"):
                            os.remove(img_path)
                            st.rerun()
                        
                        st.markdown("---")
    else:
        st.info("📭 Henüz yüklenmiş metrik görseli yok. 'Sonuç Ekle' sekmesinden görsel ekleyebilirsiniz.")

# ======================== SONUÇ EKLE ========================
with tab3:
    st.markdown("### Yeni Test Sonucu Ekle")
    st.info("💡 Confusion matrix, eğitim grafikleri, performans metrikleri gibi görselleri buradan yükleyebilirsiniz.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Görsel yükleme
        uploaded_file = st.file_uploader(
            "🖼️ Görsel Yükle",
            type=['png', 'jpg', 'jpeg', 'bmp'],
            help="Confusion matrix, sonuç grafikleri vb. görselleri yükleyin"
        )
        
        if uploaded_file is not None:
            # Görseli önizle
            image = Image.open(uploaded_file)
            st.image(image, caption="Önizleme", use_container_width=True)
    
    with col2:
        # Dosya adı
        if uploaded_file is not None:
            default_name = uploaded_file.name
        else:
            default_name = "result_image.png"
        
        file_name = st.text_input(
            "📁 Dosya Adı",
            value=default_name,
            help="Kaydedilecek dosya adı (uzantı ile birlikte)"
        )
        
        st.markdown("---")
        
        # Kaydet butonu
        if st.button("💾 Kaydet", type="primary", disabled=uploaded_file is None, use_container_width=True):
            # Görseli kaydet
            save_path = os.path.join(RESULTS_PATH, file_name)
            image.save(save_path)
            
            st.success(f"✅ Görsel başarıyla kaydedildi!")
            st.balloons()
            st.rerun()