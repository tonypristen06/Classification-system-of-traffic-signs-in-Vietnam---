import os
import json
import joblib
import cv2
import numpy as np
import torch
import torch.nn as nn
import gradio as gr
from skimage.feature import hog
from ultralytics import YOLO

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & MÔ HÌNH
# ==============================================================================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
# Trỏ sang trọng số YOLOv8s 1 lớp ('traffic_sign') vừa huấn luyện xong
YOLO_WEIGHTS = os.path.join(PROJECT_DIR, "runs", "detect", "train_1class_yolov8s", "weights", "best.pt")

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
DL_MODEL_PATH = os.path.join(MODEL_DIR, "best_Enhanced_LeNet5.pth")
DL_STATS_PATH = os.path.join(MODEL_DIR, "dl_norm_stats.json")
ML_MODEL_PATH = os.path.join(MODEL_DIR, "best_svm_model.pkl")
ML_TRANS_PATH = os.path.join(MODEL_DIR, "feature_transformer.pkl")

CLASSES = ['P', 'W', 'R', 'I', 'S']
CLASS_NAMES_VN = {
    'P': 'Biển cấm (Prohibitory)',
    'W': 'Biển nguy hiểm (Warning)',
    'R': 'Biển hiệu lệnh (Mandatory)',
    'I': 'Biển chỉ dẫn (Indication)',
    'S': 'Biển phụ (Supplementary)'
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class EnhancedLeNet5(nn.Module):
    def __init__(self, num_classes=5, dropout_rate=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 60, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(60),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(60, 60, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(60),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(60, 30, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(30, 30, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(dropout_rate)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(30 * 16 * 16, 500, bias=False),
            nn.BatchNorm1d(500),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(500, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.block2(self.block1(x)))

# Nạp mô hình định vị (YOLOv8s 1-class) và 2 mô hình phân loại (DL & ML)
detector = YOLO(YOLO_WEIGHTS)

with open(DL_STATS_PATH, "r", encoding="utf-8") as f:
    stats = json.load(f)
MEAN, STD = stats["mean"], stats["std"]
dl_model = EnhancedLeNet5(num_classes=len(CLASSES)).to(DEVICE)
dl_model.load_state_dict(torch.load(DL_MODEL_PATH, map_location=DEVICE, weights_only=True))
dl_model.eval()

ml_model = joblib.load(ML_MODEL_PATH)
transformer_bundle = joblib.load(ML_TRANS_PATH)

# ==============================================================================
# 2. HÀM TIỀN XỬ LÝ & PHÂN LOẠI ROI (ĐỒNG BỘ VECTOR 2.332 CHIỀU VỚI features.py)
# ==============================================================================
def extract_hog_feature(gray_img):
    """Đặc trưng hình dạng cục bộ HOG từ ảnh xám 64x64 -> 1.764 chiều (chuẩn hóa L2)"""
    gray_eq = cv2.equalizeHist(gray_img)
    feat = hog(
        gray_eq, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True
    ).astype(np.float32)
    return feat / (np.linalg.norm(feat) + 1e-6)

def extract_rich_color_features(hsv_img):
    """Đặc trưng màu sắc đa cấp: 3D HSV (512) + 1D Hue (36) + Spatial (18) = 566 chiều (chuẩn hóa L2)"""
    # a) 3D HSV Histogram
    hist_3d = cv2.calcHist([hsv_img], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist_3d, hist_3d)
    feat_3d = hist_3d.flatten()

    # b) 1D Hue Histogram lọc độ bão hòa S > 40, V > 40
    mask_vivid = cv2.inRange(hsv_img, (0, 40, 40), (180, 255, 255))
    hist_hue = cv2.calcHist([hsv_img], [0], mask_vivid, [36], [0, 180])
    cv2.normalize(hist_hue, hist_hue)
    feat_hue = hist_hue.flatten()

    # c) Màu sắc phân vùng không gian: Viền ngoài (12px) vs Lõi trung tâm (40x40)
    border_mask = np.ones((64, 64), dtype=np.uint8) * 255
    border_mask[12:52, 12:52] = 0
    center_mask = np.zeros((64, 64), dtype=np.uint8)
    center_mask[12:52, 12:52] = 255

    mean_all, std_all = cv2.meanStdDev(hsv_img)
    mean_brd, std_brd = cv2.meanStdDev(hsv_img, mask=border_mask)
    mean_ctr, std_ctr = cv2.meanStdDev(hsv_img, mask=center_mask)

    spatial_stats = np.concatenate([
        mean_all.flatten(), std_all.flatten(),
        mean_brd.flatten(), std_brd.flatten(),
        mean_ctr.flatten(), std_ctr.flatten()
    ]).astype(np.float32) / 255.0

    feat_color = np.concatenate([feat_3d, feat_hue * 2.0, spatial_stats * 1.5]).astype(np.float32)
    return feat_color / (np.linalg.norm(feat_color) + 1e-6)

def extract_ml_vector(roi_bgr, orig_w, orig_h):
    """Ghép nối HOG (1.764) + Rich Color (566 * color_weight) + Geometric (2) = 2.332 chiều"""
    resized = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    gray_img = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv_img = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    color_weight = transformer_bundle.get("color_weight", 2.5)
    feat_hog = extract_hog_feature(gray_img)
    feat_color = extract_rich_color_features(hsv_img) * color_weight
    feat_geo = np.array([orig_w / float(orig_h + 1e-6), np.log1p(orig_w * orig_h) / 15.0], dtype=np.float32)

    raw_vec = np.concatenate([feat_hog, feat_color, feat_geo]).astype(np.float32).reshape(1, -1)
    scaled = transformer_bundle["scaler"].transform(raw_vec)
    scaled[:, -2:] *= transformer_bundle["geo_weight"]
    if transformer_bundle["pca"] is not None:
        return transformer_bundle["pca"].transform(scaled)
    return scaled

def prepare_dl_tensor(roi_bgr):
    resized = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray).astype(np.float32) / 255.0
    normed = (enhanced - MEAN) / STD
    return torch.tensor(normed[np.newaxis, np.newaxis, :, :], dtype=torch.float32, device=DEVICE)

def predict_traffic_signs(image_rgb, classifier_choice, conf_threshold):
    if image_rgb is None:
        return None, []

    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h_img, w_img = img_bgr.shape[:2]

    # BƯỚC 1: Dùng YOLOv8s 1 lớp để lấy tọa độ Bounding Box (Localization)
    results = detector.predict(source=img_bgr, conf=conf_threshold, agnostic_nms=True, iou=0.45, verbose=False)[0]
    table_rows = []
    mode = "DL" if "Deep Learning" in classifier_choice else "ML"

    valid_idx = 0
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        orig_w, orig_h = x2 - x1, y2 - y1
        if orig_w < 8 or orig_h < 8:
            continue

        # Hậu xử lý 1: Lọc bỏ các khung bao dị biệt (quá khổng lồ > 45% ảnh hoặc quá dẹt)
        area_ratio = (orig_w * orig_h) / float(w_img * h_img)
        aspect_ratio = orig_w / float(orig_h + 1e-6)
        if area_ratio > 0.45 or aspect_ratio > 4.0 or aspect_ratio < 0.2:
            continue

        # Hậu xử lý 2: Mở rộng nhẹ 8% vùng cắt (Padding) để bảo toàn trọn vẹn đường viền biển báo
        pad_x = int(orig_w * 0.08)
        pad_y = int(orig_h * 0.08)
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(w_img, x2 + pad_x)
        py2 = min(h_img, y2 + pad_y)

        roi = img_bgr[py1:py2, px1:px2]
        valid_idx += 1

        # BƯỚC 2: Đưa vùng cắt ROI vào mô hình phân loại chính (DL hoặc ML)
        if mode == "DL":
            tensor_in = prepare_dl_tensor(roi)
            with torch.no_grad():
                probs = torch.softmax(dl_model(tensor_in), dim=1).cpu().numpy()[0]
        else:
            # Truyền kích thước gốc của BBox (orig_w, orig_h) để giữ chuẩn đặc trưng hình học
            vec_in = extract_ml_vector(roi, orig_w, orig_h)
            probs = ml_model.predict_proba(vec_in)[0]

        # Lấy Top 3 chỉ số lớp có xác suất cao nhất (sắp xếp giảm dần)
        top3_indices = np.argsort(probs)[::-1][:3]
        top3_formatted = [
            f"{CLASSES[i]} - {CLASS_NAMES_VN[CLASSES[i]]} ({probs[i]*100:.2f}%)"
            for i in top3_indices
        ]

        # Nhãn Top 1 để vẽ lên khung bao trên ảnh
        top1_cls = CLASSES[top3_indices[0]]
        top1_conf = float(probs[top3_indices[0]])
        det_conf = float(box.conf[0])

        color = (0, 220, 0)
        label_text = f"{top1_cls} ({top1_conf*100:.1f}%)"
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text_bg = max(th + 6, y1)
        cv2.rectangle(img_bgr, (x1, y_text_bg - th - 6), (x1 + tw + 4, y_text_bg), color, -1)
        cv2.putText(img_bgr, label_text, (x1 + 2, y_text_bg - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

        table_rows.append([
            valid_idx,
            f"({x1}, {y1}, {x2}, {y2}) [Det: {det_conf*100:.1f}%]",
            top3_formatted[0],
            top3_formatted[1],
            top3_formatted[2]
        ])

    out_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return out_rgb, table_rows

# ==============================================================================
# 3. XÂY DỰNG GIAO DIỆN WEB GRADIO
# ==============================================================================
sample_dir = os.path.join(PROJECT_DIR, "dataset", "test")
example_list = []
if os.path.exists(sample_dir):
    files = sorted([os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.endswith(".jpg")])[:4]
    example_list = [[f, "Deep Learning (Enhanced LeNet-5)", 0.45] for f in files]

with gr.Blocks(title="Hệ thống Nhận diện Biển báo Giao thông - CS231", theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🚦 Hệ thống Nhận diện Biển báo Giao thông Việt Nam (End-to-End)")
    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(type="numpy", label="Ảnh đầu vào (Kéo thả hoặc chọn ảnh)")
            classifier_radio = gr.Radio(
                choices=["Deep Learning (Enhanced LeNet-5)", "Machine Learning (Multimodal RBF SVM)"],
                value="Deep Learning (Enhanced LeNet-5)",
                label="Chọn mô hình phân loại (Classification)"
            )
            conf_slider = gr.Slider(minimum=0.1, maximum=0.9, value=0.45, step=0.05, label="Ngưỡng phát hiện vùng biển báo (YOLO Confidence)")
            run_btn = gr.Button("🚀 Chạy nhận diện", variant="primary")

        with gr.Column(scale=1):
            output_img = gr.Image(type="numpy", label="Ảnh kết quả")
            result_table = gr.Dataframe(
                headers=["#", "Tọa độ BBox & Độ tin cậy YOLO", "Top 1 (Cao nhất)", "Top 2", "Top 3"],
                label="Top 3 nhãn dự đoán có tỷ lệ cao nhất",
                interactive=False
            )

    run_btn.click(
        fn=predict_traffic_signs,
        inputs=[input_img, classifier_radio, conf_slider],
        outputs=[output_img, result_table]
    )

    if example_list:
        gr.Examples(
            examples=example_list,
            inputs=[input_img, classifier_radio, conf_slider],
            outputs=[output_img, result_table],
            fn=predict_traffic_signs,
            cache_examples=False,
            label="Ảnh mẫu có sẵn từ tập Test (Click để chạy thử ngay)"
        )

if __name__ == "__main__":
    demo.launch(inbrowser=True)