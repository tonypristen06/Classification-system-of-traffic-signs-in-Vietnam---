import os
import json
import time
import joblib
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from skimage.feature import hog

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
DATA_DIR = os.path.join(PROJECT_DIR, "dataset")
ROI_DIR = os.path.join(DATA_DIR, "roi_dataset")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")

CLASSES = ['P', 'W', 'R', 'I', 'S']
CLASS_NAMES_VN = {
    'P': 'Biển Cấm (P)',
    'W': 'Biển Nguy hiểm (W)',
    'R': 'Biển Hiệu lệnh (R)',
    'I': 'Biển Chỉ dẫn (I)',
    'S': 'Biển Phụ (S)'
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= KIẾN TRÚC ENHANCED LENET-5 =================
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


class TrafficSignPredictor:
    """Bộ máy suy luận song song từ đầu đến cuối cho cả Multimodal RBF SVM và Enhanced LeNet-5"""
    def __init__(self):
        # 1. Nạp bộ biến đổi đặc trưng & mô hình ML (Multimodal RBF SVM)
        transformer_path = os.path.join(MODEL_DIR, "feature_transformer.pkl")
        svm_path = os.path.join(MODEL_DIR, "best_svm_model.pkl")
        if not os.path.exists(transformer_path) or not os.path.exists(svm_path):
            raise FileNotFoundError("Thiếu feature_transformer.pkl hoặc best_svm_model.pkl trong thư mục models/.")

        bundle = joblib.load(transformer_path)
        self.scaler = bundle["scaler"]
        self.pca = bundle["pca"]
        self.geo_weight = bundle.get("geo_weight", 3.0)
        self.svm_model = joblib.load(svm_path)

        # 2. Nạp thông số chuẩn hóa & trọng số mô hình DL (Enhanced LeNet-5)
        norm_path = os.path.join(MODEL_DIR, "dl_norm_stats.json")
        dl_weights_path = os.path.join(MODEL_DIR, "best_Enhanced_LeNet5.pth")
        if not os.path.exists(norm_path) or not os.path.exists(dl_weights_path):
            raise FileNotFoundError("Thiếu dl_norm_stats.json hoặc best_Enhanced_LeNet5.pth trong thư mục models/.")

        with open(norm_path, "r", encoding="utf-8") as f:
            norm_cfg = json.load(f)
        self.dl_mean = float(norm_cfg["mean"])
        self.dl_std = float(norm_cfg["std"])

        self.dl_model = EnhancedLeNet5(num_classes=len(CLASSES), dropout_rate=0.5).to(DEVICE)
        self.dl_model.load_state_dict(torch.load(dl_weights_path, map_location=DEVICE))
        self.dl_model.eval()

    def predict_single_image(self, image_path):
        """Nhận đường dẫn 1 ảnh vùng biển báo, chạy tiền xử lý on-the-fly và trả về Top-3 dự đoán của cả 2 mô hình"""
        img_bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Không thể đọc ảnh tại: {image_path}")

        orig_h, orig_w = img_bgr.shape[:2]
        resized_bgr = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)

        # ---------------- NHÁNH 1: MULTIMODAL RBF SVM (ML) ----------------
        t0_ml = time.time()
        lab = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe_ml = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        img_bgr_eq = cv2.cvtColor(cv2.merge((clahe_ml.apply(l), a, b)), cv2.COLOR_LAB2BGR)

        gray_eq = cv2.equalizeHist(cv2.cvtColor(img_bgr_eq, cv2.COLOR_BGR2GRAY))
        feat_hog = hog(
            gray_eq, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True
        )

        hsv_img = cv2.cvtColor(img_bgr_eq, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_img], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        feat_hsv = hist.flatten()

        aspect_ratio = orig_w / float(orig_h + 1e-6)
        log_area = np.log1p(orig_w * orig_h) / 15.0
        feat_geo = np.array([aspect_ratio, log_area], dtype=np.float32)

        raw_vec = np.concatenate([feat_hog, feat_hsv, feat_geo]).astype(np.float32).reshape(1, -1)
        scaled_vec = self.scaler.transform(raw_vec)
        scaled_vec[:, -2:] *= self.geo_weight
        pca_vec = self.pca.transform(scaled_vec)

        ml_probs = self.svm_model.predict_proba(pca_vec)[0]
        ml_time_ms = (time.time() - t0_ml) * 1000.0
        ml_top3_idx = np.argsort(ml_probs)[::-1][:3]
        ml_top3 = [(CLASSES[i], float(ml_probs[i]) * 100.0) for i in ml_top3_idx]

        # ---------------- NHÁNH 2: ENHANCED LENET-5 (DL) ----------------
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0_dl = time.time()

        gray_dl = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        clahe_dl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_clahe = clahe_dl.apply(gray_dl)

        normed = ((gray_clahe.astype(np.float32) / 255.0) - self.dl_mean) / (self.dl_std + 1e-6)
        tensor = torch.tensor(normed[np.newaxis, np.newaxis, :, :], dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            dl_probs = torch.softmax(self.dl_model(tensor), dim=1).cpu().numpy()[0]

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        dl_time_ms = (time.time() - t0_dl) * 1000.0
        dl_top3_idx = np.argsort(dl_probs)[::-1][:3]
        dl_top3 = [(CLASSES[i], float(dl_probs[i]) * 100.0) for i in dl_top3_idx]

        return {
            "img_rgb": cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB),
            "ml_pred": ml_top3[0][0],
            "ml_conf": ml_top3[0][1],
            "ml_top3": ml_top3,
            "ml_ms": ml_time_ms,
            "dl_pred": dl_top3[0][0],
            "dl_conf": dl_top3[0][1],
            "dl_top3": dl_top3,
            "dl_ms": dl_time_ms
        }


def run_demo_grid(samples_per_class=2):
    os.makedirs(OUT_DIR, exist_ok=True)
    predictor = TrafficSignPredictor()
    rng = np.random.default_rng(seed=2026)

    print("\n" + "=" * 95)
    print(f"[DEMO SUY LUẬN THỜI GIAN THỰC - TOP 3 CONFIDENCE] MULTIMODAL RBF SVM vs. ENHANCED LENET-5 ({DEVICE})")
    print("=" * 95)

    fig, axes = plt.subplots(len(CLASSES), samples_per_class, figsize=(11.5, 14.5))
    if samples_per_class == 1:
        axes = axes[:, np.newaxis]

    for row_idx, cls in enumerate(CLASSES):
        cls_dir = os.path.join(ROI_DIR, cls)
        if not os.path.exists(cls_dir):
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh mẫu: {cls_dir}")

        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        chosen_files = rng.choice(files, size=min(samples_per_class, len(files)), replace=False)

        for col_idx, fname in enumerate(chosen_files):
            fpath = os.path.join(cls_dir, fname)
            res = predictor.predict_single_image(fpath)

            ml_ok = "✓" if res["ml_pred"] == cls else "✗"
            dl_ok = "✓" if res["dl_pred"] == cls else "✗"

            ml_str = " | ".join([f"{c}:{p:.1f}%" for c, p in res["ml_top3"]])
            dl_str = " | ".join([f"{c}:{p:.1f}%" for c, p in res["dl_top3"]])

            print(
                f"Nhãn gốc [{cls}] | {fname}\n"
                f"   -> SVM Top-3    : {ml_str} [{ml_ok}] ({res['ml_ms']:5.2f}ms)\n"
                f"   -> LeNet-5 Top-3: {dl_str} [{dl_ok}] ({res['dl_ms']:5.2f}ms)"
            )

            ax = axes[row_idx, col_idx]
            ax.imshow(res["img_rgb"])
            ax.set_xticks([])
            ax.set_yticks([])

            title_color = "#1b7837" if (res["ml_pred"] == cls and res["dl_pred"] == cls) else "#d73027"
            ax.set_title(
                f"Thực tế: {CLASS_NAMES_VN[cls]}\n"
                f"SVM: {ml_str}\n"
                f"LeNet: {dl_str}",
                fontsize=8.3,
                color=title_color,
                fontweight="bold"
            )

    plt.tight_layout()
    demo_out = os.path.join(OUT_DIR, "5_inference_demo.png")
    plt.savefig(demo_out, dpi=300)
    plt.close()

    print("=" * 95)
    print(f"[OK] Đã xuất lưới ảnh minh họa suy luận Top-3 tại: {demo_out}")


if __name__ == "__main__":
    run_demo_grid(samples_per_class=2)