import os
import time
import joblib
import numpy as np
import cv2
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Import hàm tải dữ liệu đã tiền xử lý từ file data_preprocessing.py
from data_preprocessing import load_preprocessed_data, OUTPUT_DIR

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ==============================================================================
# MODULE 1: TRÍCH XUẤT ĐẶC TRƯNG CHO 1 ẢNH (DÙNG CHUNG CHO TRAIN & INFERENCE)
# ==============================================================================
def extract_hog_feature(gray_img):
    """Trích xuất đặc trưng hình dạng HOG từ ảnh xám 64x64 -> Vector 1.764 chiều"""
    feat = hog(
        gray_img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    )
    return feat


def extract_3d_color_histogram(hsv_img, bins=(8, 8, 8)):
    """
    Trích xuất 3D Color Histogram liên kết chéo 3 kênh màu (Cross-channel)
    theo phương pháp của Paper 2 (Wei Li et al., 2022) -> Vector 512 chiều.
    """
    hist = cv2.calcHist(
        [hsv_img],
        channels=[0, 1, 2],
        mask=None,
        histSize=list(bins),
        ranges=[0, 180, 0, 256, 0, 256]
    )
    cv2.normalize(hist, hist)
    return hist.flatten()


def extract_combined_features(gray_img, hsv_img):
    """Nối ghép đặc trưng HOG (1.764) + 3D Color Histogram (512) = 2.276 chiều"""
    hog_feat = extract_hog_feature(gray_img)
    color_feat = extract_3d_color_histogram(hsv_img)
    return np.concatenate([hog_feat, color_feat])


# ==============================================================================
# MODULE 2: XÂY DỰNG MA TRẬN ĐẶC TRƯNG & GIẢM CHIỀU PCA CHO TOÀN BỘ DATASET
# ==============================================================================
def build_feature_matrices(use_pca=True, variance_ratio=0.95):
    print("1. Đang tải và tiền xử lý dữ liệu từ 'data_preprocessing.py'...")
    _, train_grays, train_hsvs, y_train = load_preprocessed_data("train")
    _, test_grays, test_hsvs, y_test = load_preprocessed_data("test")

    print("2. Đang trích xuất đặc trưng kết hợp (HOG + 3D Color Histogram)...")
    t0 = time.time()
    X_train_raw = np.array([
        extract_combined_features(g, h) for g, h in zip(train_grays, train_hsvs)
    ])
    X_test_raw = np.array([
        extract_combined_features(g, h) for g, h in zip(test_grays, test_hsvs)
    ])
    extract_time = time.time() - t0
    print(f"   -> Kích thước vector đặc trưng gốc: {X_train_raw.shape[1]} chiều "
          f"(Thời gian trích xuất: {extract_time:.2f}s)")

    # Chuẩn hóa Z-score (StandardScaler) trước khi áp dụng PCA / SVM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    if use_pca:
        print(f"3. Đang nén chiều dữ liệu bằng PCA (giữ lại {variance_ratio*100:.0f}% phương sai)...")
        pca = PCA(n_components=variance_ratio, random_state=42)
        X_train_final = pca.fit_transform(X_train_scaled)
        X_test_final = pca.transform(X_test_scaled)
        print(f"   -> Số chiều sau khi giảm bằng PCA: {X_train_final.shape[1]} chiều "
              f"(Giảm {(1 - X_train_final.shape[1]/X_train_raw.shape[1])*100:.1f}% kích thước)")
    else:
        pca = None
        X_train_final = X_train_scaled
        X_test_final = X_test_scaled

    # Lưu bộ biến đổi Scaler & PCA để dùng lại khi dự đoán ảnh thực tế ở Bước 4
    joblib.dump({"scaler": scaler, "pca": pca}, os.path.join(MODEL_DIR, "feature_transformer.pkl"))
    print(f"[OK] Đã lưu bộ trích xuất & nén đặc trưng tại: models/feature_transformer.pkl")

    return X_train_final, y_train, X_test_final, y_test, X_train_scaled, X_test_scaled


if __name__ == "__main__":
    build_feature_matrices(use_pca=True, variance_ratio=0.95)