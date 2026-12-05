import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from skimage.feature import hog
from skimage import color
import torch
import torch.nn as nn

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
NORM_STATS_PATH = os.path.join(MODEL_DIR, "dl_norm_stats.json")

CLASSES = ['P', 'W', 'R', 'I', 'S']
CLASS_LABELS = ['P (Cấm)', 'W (Nguy hiểm)', 'R (Hiệu lệnh)', 'I (Chỉ dẫn)', 'S (Biển phụ)']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EnhancedLeNet5(nn.Module):
    def __init__(self, num_classes=5, dropout_rate=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(128 * 8 * 8, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def visualize_end_to_end_sample(sample_idx=0):
    # 1. Nạp dữ liệu mẫu từ tập Test
    X_rgb_test = np.load(os.path.join(FEAT_DIR, "X_rgb_test.npy"))
    X_ml_test = np.load(os.path.join(FEAT_DIR, "X_hog_hsv_test.npy"))
    y_test = np.load(os.path.join(FEAT_DIR, "y_test.npy"))

    img_rgb = X_rgb_test[sample_idx]          # (64, 64, 3) uint8
    feat_pca = X_ml_test[sample_idx:sample_idx+1]  # (1, 1068)
    true_label = CLASS_LABELS[y_test[sample_idx]]

    # 2. Bước Preprocessing trung gian để hiển thị
    img_gray = color.rgb2gray(img_rgb)
    _, hog_vis = hog(img_gray, orientations=9, pixels_per_cell=(8, 8),
                     cells_per_block=(2, 2), visualize=True)
    img_hsv = color.rgb2hsv(img_rgb)

    with open(NORM_STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    mean = np.array(stats["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.array(stats["std"], dtype=np.float32).reshape(1, 1, 3)
    img_zscore = (img_rgb.astype(np.float32) / 255.0 - mean) / std
    # Đưa về [0, 1] chỉ để hiển thị trực quan ảnh sau Z-score
    img_zscore_disp = (img_zscore - img_zscore.min()) / (img_zscore.max() - img_zscore.min() + 1e-8)

    # 3. Nhánh ML: RBF SVM dự đoán
    svm_clf = joblib.load(os.path.join(MODEL_DIR, "best_svm_model.pkl"))
    ml_probs = svm_clf.predict_proba(feat_pca)[0]
    ml_pred = CLASS_LABELS[int(np.argmax(ml_probs))]

    # 4. Nhánh DL: Enhanced LeNet-5 trích xuất Feature Maps & dự đoán
    ckpt = torch.load(os.path.join(MODEL_DIR, "best_Enhanced_LeNet5.pth"), map_location=DEVICE)
    dl_model = EnhancedLeNet5(num_classes=5, dropout_rate=0.2).to(DEVICE)
    dl_model.load_state_dict(ckpt["state_dict"])
    dl_model.eval()

    tensor_x = torch.tensor(np.transpose(img_zscore, (2, 0, 1))).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        fmap1 = dl_model.features[:3](tensor_x).squeeze(0).cpu().numpy()   # (32, 64, 64)
        fmap3 = dl_model.features[:11](tensor_x).squeeze(0).cpu().numpy()  # (128, 16, 16)
        logits = dl_model(tensor_x)
        dl_probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    dl_pred = CLASS_LABELS[int(np.argmax(dl_probs))]

    # 5. Vẽ sơ đồ tổng thể 3 hàng: [Đầu vào & Preprocessing] -> [Nhánh ML] -> [Nhánh DL]
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.3)
    fig.suptitle(f"LUỒNG XỬ LÝ 1 ẢNH MẪU QUA PREPROCESSING -> ML & DL (Nhãn gốc: {true_label})",
                 fontsize=14, fontweight="bold", y=0.98)

    # --- HÀNG 1: INPUT & PREPROCESSING ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img_rgb)
    ax0.set_title("1. Ảnh ROI đầu vào\n(Resize 64x64x3 RGB)", fontsize=10, fontweight="bold")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(img_gray, cmap="gray")
    ax1.set_title("2a. Tiền xử lý ML\n(Chuyển thang xám Grayscale)", fontsize=10)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(img_hsv[:, :, 0], cmap="hsv")
    ax2.set_title("2b. Tiền xử lý ML\n(Không gian màu HSV - Kênh Hue)", fontsize=10)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 3])
    ax3.imshow(img_zscore_disp)
    ax3.set_title("2c. Tiền xử lý DL\n(Chuẩn hóa Z-Score theo Train)", fontsize=10)
    ax3.axis("off")

    # --- HÀNG 2: NHÁNH MACHINE LEARNING ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(hog_vis, cmap="inferno")
    ax4.set_title("3a. Trích xuất HOG\n(Cấu trúc cạnh & hình khối)", fontsize=10)
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(feat_pca[0, :100], color="#1f77b4", lw=1.2)
    ax5.set_title("3b. Vector sau nén PCA\n(1.068 chiều - 100 chiều đầu)", fontsize=10)
    ax5.set_xlabel("Thành phần chính (PC)")
    ax5.grid(True, linestyle="--", alpha=0.4)

    ax6 = fig.add_subplot(gs[1, 2:])
    bars_ml = ax6.barh(CLASSES, ml_probs * 100, color="#4c72b0")
    ax6.set_xlim(0, 112)
    ax6.set_xlabel("Xác suất dự đoán (%)")
    ax6.set_title(f"3c. Đầu ra RBF SVM -> Dự đoán: {ml_pred} ({ml_probs.max()*100:.2f}%)",
                  fontsize=10.5, fontweight="bold", color="#1f4e78")
    for b in bars_ml:
        ax6.text(b.get_width() + 1.5, b.get_y() + b.get_height()/2,
                 f"{b.get_width():.1f}%", va="center", fontsize=9)

    # --- HÀNG 3: NHÁNH DEEP LEARNING ---
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.imshow(fmap1[0], cmap="viridis")
    ax7.set_title("4a. CNN Tầng nông (Conv1)\n(Bản đồ đặc trưng 64x64)", fontsize=10)
    ax7.axis("off")

    ax8 = fig.add_subplot(gs[2, 1])
    ax8.imshow(fmap3[0], cmap="plasma")
    ax8.set_title("4b. CNN Tầng sâu (Conv3)\n(Bản đồ đặc trưng 16x16)", fontsize=10)
    ax8.axis("off")

    ax9 = fig.add_subplot(gs[2, 2:])
    bars_dl = ax9.barh(CLASSES, dl_probs * 100, color="#55a868")
    ax9.set_xlim(0, 112)
    ax9.set_xlabel("Xác suất Softmax (%)")
    ax9.set_title(f"4c. Đầu ra Enhanced LeNet-5 -> Dự đoán: {dl_pred} ({dl_probs.max()*100:.2f}%)",
                  fontsize=10.5, fontweight="bold", color="#275e34")
    for b in bars_dl:
        ax9.text(b.get_width() + 1.5, b.get_y() + b.get_height()/2,
                 f"{b.get_width():.1f}%", va="center", fontsize=9)

    save_path = os.path.join(OUT_DIR, f"single_image_flow_sample_{sample_idx}.png")
    plt.savefig(save_path, dpi=220)
    plt.close()
    print(f"[OK] Đã xuất ảnh luồng xử lý chi tiết tại: {save_path}")


if __name__ == "__main__":
    # Xuất thử cho 2 mẫu đại diện (bạn có thể đổi index tùy ý từ 0 đến 2049)
    visualize_end_to_end_sample(sample_idx=0)
    visualize_end_to_end_sample(sample_idx=15)