import os
import glob
import json
import joblib
import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.feature import hog
from ultralytics import YOLO

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ
# ==============================================================================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
YOLO_WEIGHTS = os.path.join(PROJECT_DIR, "runs", "detect", "train-3", "weights", "best.pt")

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
DL_MODEL_PATH = os.path.join(MODEL_DIR, "best_Enhanced_LeNet5.pth")
DL_STATS_PATH = os.path.join(MODEL_DIR, "dl_norm_stats.json")
ML_MODEL_PATH = os.path.join(MODEL_DIR, "best_svm_model.pkl")
ML_TRANS_PATH = os.path.join(MODEL_DIR, "feature_transformer.pkl")

# Chọn bộ phân loại Stage 2: "DL" (Enhanced LeNet-5) hoặc "ML" (Multimodal RBF SVM)
STAGE2_MODE = "DL"

# Thư mục ảnh đầu vào (tự động lấy 5 ảnh đầu tiên trong dataset/test để demo)
TEST_IMG_DIR = os.path.join(PROJECT_DIR, "dataset", "test")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs", "e2e_demo")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Thứ tự lớp chuẩn của Stage 2 (khớp với train_dl.py, train_ml.py & features.py)
CLASSES = ['P', 'W', 'R', 'I', 'S']
CLASS_NAMES_VN = {
    'P': 'Cam (Prohibitory)',
    'W': 'Nguy hiem (Warning)',
    'R': 'Hieu lenh (Mandatory)',
    'I': 'Chi dan (Indication)',
    'S': 'Bien phu (Supplementary)'
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. KIẾN TRÚC ENHANCED LENET-5 (KHỚP 100% VỚI train_dl.py)
# ==============================================================================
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


# ==============================================================================
# 3. HÀM TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG ROI (KHỚP 100% VỚI features.py)
# ==============================================================================
def cv_imread_unicode(file_path):
    return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)

def cv_imwrite_unicode(file_path, img):
    ext = os.path.splitext(file_path)[1]
    _, buf = cv2.imencode(ext, img)
    buf.tofile(file_path)

def extract_ml_vector(roi_bgr, orig_w, orig_h, transformer_bundle):
    resized = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    gray_img = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv_img = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    # 1. HOG (1.764 chiều)
    gray_eq = cv2.equalizeHist(gray_img)
    feat_hog = hog(
        gray_eq, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True
    )
    # 2. 3D HSV Histogram (512 chiều)
    hist = cv2.calcHist([hsv_img], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    feat_hsv = hist.flatten()
    # 3. Geometric gốc (2 chiều)
    feat_geo = np.array([orig_w / float(orig_h + 1e-6), np.log1p(orig_w * orig_h) / 15.0], dtype=np.float32)

    raw_vec = np.concatenate([feat_hog, feat_hsv, feat_geo]).astype(np.float32).reshape(1, -1)

    # Chuẩn hóa StandardScaler + nhân trọng số hình học + giảm chiều PCA
    scaled = transformer_bundle["scaler"].transform(raw_vec)
    scaled[:, -2:] *= transformer_bundle["geo_weight"]
    if transformer_bundle["pca"] is not None:
        return transformer_bundle["pca"].transform(scaled)
    return scaled

def prepare_dl_tensor(roi_bgr, mean, std):
    resized = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray).astype(np.float32) / 255.0
    normed = (enhanced - mean) / std
    return torch.tensor(normed[np.newaxis, np.newaxis, :, :], dtype=torch.float32, device=DEVICE)


# ==============================================================================
# 4. PIPELINE END-TO-END: YOLOv8 LOCALIZATION -> ROI CLASSIFICATION
# ==============================================================================
def run_end_to_end_demo(image_paths, mode="DL"):
    print("=" * 75)
    print(f"[END-TO-END DEMO] Stage 1: YOLOv8n | Stage 2: {mode}")
    print("=" * 75)

    detector = YOLO(YOLO_WEIGHTS)

    if mode == "DL":
        with open(DL_STATS_PATH, "r", encoding="utf-8") as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]
        dl_model = EnhancedLeNet5(num_classes=len(CLASSES)).to(DEVICE)
        dl_model.load_state_dict(torch.load(DL_MODEL_PATH, map_location=DEVICE, weights_only=True))
        dl_model.eval()
    else:
        ml_model = joblib.load(ML_MODEL_PATH)
        transformer_bundle = joblib.load(ML_TRANS_PATH)

    for img_path in image_paths:
        img = cv_imread_unicode(img_path)
        if img is None:
            continue

        h_img, w_img = img.shape[:2]
        results = detector.predict(source=img, conf=0.4, verbose=False)[0]
        print(f"\nẢnh: {os.path.basename(img_path)} -> Phát hiện {len(results.boxes)} biển báo:")

        for idx, box in enumerate(results.boxes, 1):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)

            yolo_cls = detector.names[int(box.cls[0])]
            yolo_conf = float(box.conf[0])

            roi = img[y1:y2, x1:x2]
            orig_w, orig_h = x2 - x1, y2 - y1
            if orig_w < 5 or orig_h < 5:
                continue

            # Suy luận Stage 2 trên ROI
            if mode == "DL":
                tensor_in = prepare_dl_tensor(roi, mean, std)
                with torch.no_grad():
                    probs = torch.softmax(dl_model(tensor_in), dim=1).cpu().numpy()[0]
            else:
                vec_in = extract_ml_vector(roi, orig_w, orig_h, transformer_bundle)
                probs = ml_model.predict_proba(vec_in)[0]

            s2_idx = int(np.argmax(probs))
            s2_cls = CLASSES[s2_idx]
            s2_conf = float(probs[s2_idx])

            # Vẽ khung xanh lá nếu 2 giai đoạn đồng thuận, màu cam nếu khác nhãn
            is_match = (yolo_cls == s2_cls)
            color = (0, 220, 0) if is_match else (0, 165, 255)

            label_text = f"YOLO:{yolo_cls}({yolo_conf:.2f}) | {mode}:{s2_cls}({s2_conf:.2f})"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            y_text_bg = max(th + 6, y1)
            cv2.rectangle(img, (x1, y_text_bg - th - 6), (x1 + tw + 4, y_text_bg), color, -1)
            cv2.putText(img, label_text, (x1 + 2, y_text_bg - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

            print(f"  #{idx} BBox=({x1},{y1},{x2},{y2}) | YOLO={yolo_cls} ({yolo_conf*100:.1f}%) "
                  f"| {mode}={s2_cls} [{CLASS_NAMES_VN[s2_cls]}] ({s2_conf*100:.1f}%)")

        out_file = os.path.join(OUTPUT_DIR, f"e2e_{mode}_{os.path.basename(img_path)}")
        cv_imwrite_unicode(out_file, img)

    print(f"\n[HOÀN TẤT] Đã lưu toàn bộ ảnh kết quả End-to-End tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    # Tự động lấy 5 ảnh đầu tiên trong thư mục dataset/test (nếu rỗng thì lấy từ raw_dataset)
    sample_images = sorted(glob.glob(os.path.join(TEST_IMG_DIR, "*.jpg")))[:5]
    if not sample_images:
        raw_dir = os.path.join(PROJECT_DIR, "dataset", "raw_dataset")
        sample_images = sorted(glob.glob(os.path.join(raw_dir, "*.jpg")))[:5]

    # Chạy demo với nhánh Deep Learning (Enhanced LeNet-5)
    run_end_to_end_demo(sample_images, mode="DL")
    # Chạy thêm demo với nhánh Machine Learning (Multimodal RBF SVM) để đối chiếu
    run_end_to_end_demo(sample_images, mode="ML")