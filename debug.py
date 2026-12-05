import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from scipy.special import softmax

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")

CLASSES = ['P', 'W', 'R', 'I', 'S']

def diagnose_misclassifications(max_samples=10):
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Nạp dữ liệu Test đã trích xuất đồng bộ từ features.py
    X_test_ml = np.load(os.path.join(FEAT_DIR, "X_hog_hsv_test.npy"))
    X_test_rgb = np.load(os.path.join(FEAT_DIR, "X_rgb_test.npy"))
    y_test = np.load(os.path.join(FEAT_DIR, "y_test.npy"))

    # Nạp mô hình SVM đã huấn luyện
    svm_path = os.path.join(MODEL_DIR, "best_svm_model.pkl")
    if not os.path.exists(svm_path):
        # Dự phòng nếu tên file lưu ở 3a_train_ml.py là multimodal_svm.pkl
        svm_path = os.path.join(MODEL_DIR, "multimodal_svm.pkl")
    svm_model = joblib.load(svm_path)

    # 2. Chạy dự đoán trên toàn bộ tập Test
    y_pred = svm_model.predict(X_test_ml)
    if hasattr(svm_model, "predict_proba") and getattr(svm_model, "probability", False):
        y_probs = svm_model.predict_proba(X_test_ml)
    else:
        scores = svm_model.decision_function(X_test_ml)
        y_probs = softmax(scores, axis=1)

    # 3. Lọc danh sách các ảnh bị đoán SAI
    error_indices = np.where(y_pred != y_test)[0]
    total = len(y_test)
    err_cnt = len(error_indices)
    print(f"Tổng số ảnh Test: {total} | Đoán đúng: {total - err_cnt} ({(1 - err_cnt/total)*100:.2f}%) | Đoán SAI: {err_cnt}")

    if err_cnt == 0:
        print("[OK] Mô hình đạt độ chính xác 100% trên tập Test, không có ca đoán sai nào!")
        return

    # Thống kê các cặp nhầm lẫn phổ biến nhất
    print("\n=== THỐNG KÊ CÁC CẶP NHẦM LẪN PHỔ BIẾN ===")
    pair_counts = {}
    for idx in error_indices:
        pair = f"Thật: {CLASSES[y_test[idx]]}  --->  Đoán nhầm: {CLASSES[y_pred[idx]]}"
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    for pair, count in sorted(pair_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {pair}: {count} ảnh")

    # 4. Vẽ trực quan chi tiết các ca đoán sai để đưa vào báo cáo
    num_show = min(max_samples, err_cnt)
    fig, axes = plt.subplots(num_show, 4, figsize=(15, 3.2 * num_show))
    if num_show == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(error_indices[:num_show]):
        true_lbl = CLASSES[y_test[idx]]
        pred_lbl = CLASSES[y_pred[idx]]
        probs = y_probs[idx] * 100
        rgb_img = X_test_rgb[idx]

        # Cột 1: Ảnh gốc 64x64
        axes[row, 0].imshow(rgb_img)
        axes[row, 0].set_title(
            f"Thật: {true_lbl} | Đoán: {pred_lbl} ({probs[y_pred[idx]]:.1f}%)",
            color="red", fontsize=10, fontweight="bold"
        )
        axes[row, 0].axis("off")

        # Cột 2: Ảnh mức xám cân bằng Histogram (đầu vào của HOG)
        gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray_img)
        axes[row, 1].imshow(gray_eq, cmap="gray")
        axes[row, 1].set_title("Ảnh xám EqualizeHist", fontsize=9)
        axes[row, 1].axis("off")

        # Cột 3: Trực quan hóa biên cạnh HOG
        _, hog_vis = hog(
            gray_eq, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True
        )
        axes[row, 2].imshow(hog_vis, cmap="inferno")
        axes[row, 2].set_title("Biểu diễn biên cạnh HOG", fontsize=9)
        axes[row, 2].axis("off")

        # Cột 4: Xác suất dự đoán cho cả 5 lớp
        colors = [
            "#2ca02c" if i == y_test[idx] else ("#d62728" if i == y_pred[idx] else "#b0b0b0")
            for i in range(len(CLASSES))
        ]
        axes[row, 3].barh(CLASSES, probs, color=colors)
        axes[row, 3].set_xlim(0, 100)
        axes[row, 3].set_title("Phân bố xác suất (%) 5 lớp", fontsize=9)
        axes[row, 3].invert_yaxis()

    plt.tight_layout()
    err_path = os.path.join(OUT_DIR, "6_error_analysis.png")
    plt.savefig(err_path, dpi=200)
    plt.close()
    print(f"\n[OK] Đã xuất ảnh phân tích chi tiết các ca đoán sai tại: {err_path}")

if __name__ == "__main__":
    diagnose_misclassifications(max_samples=10)