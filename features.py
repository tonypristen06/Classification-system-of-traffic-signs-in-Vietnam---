import os
import csv
import time
import json
import joblib
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm import tqdm

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
DATA_DIR = os.path.join(PROJECT_DIR, "dataset")
ROI_DIR = os.path.join(DATA_DIR, "roi_dataset")
ROI_GRAY_DIR = os.path.join(DATA_DIR, "roi_dataset_gray_clahe")  # Ảnh xám CLAHE từ File 1 (Zaibi et al., 2021)
CSV_PATH = os.path.join(DATA_DIR, "localization_labels.csv")

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
BEST_PARAMS_PATH = os.path.join(OUT_DIR, "best_hyperparams.json")

# 5 nhóm biển báo cơ bản theo Điều 15 QCVN 41:2019/BGTVT
CLASSES = ['P', 'W', 'R', 'I', 'S']
LABEL_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}

# ================= HÀM HỖ TRỢ ĐƯỜNG DẪN UNICODE =================
def cv_imread_color(file_path):
    return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)

def cv_imread_gray(file_path):
    return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

# ==============================================================================
# MODULE 1: ADAPTIVE DATA AUGMENTATION (CHỈ ÁP DỤNG CHO TẬP TRAIN)
# ==============================================================================
def compute_adaptive_aug_multiplier(all_items, max_aug=4):
    """
    Tự động tính hệ số sinh mẫu tăng cường theo phân phối thực tế của tập Train:
    - Mục tiêu cân bằng (N_target) = trung vị (median) số mẫu của 5 lớp.
    - Hệ số sinh thêm = clip(round(N_target / N_c) - 1, 0, max_aug).
    """
    train_counts = {cls: 0 for cls in CLASSES}
    for cls_name, _, _, split_group, _, _ in all_items:
        if split_group == "train":
            train_counts[cls_name] += 1

    target_count = int(np.median(list(train_counts.values())))
    aug_multiplier = {}
    for cls in CLASSES:
        cnt = max(1, train_counts[cls])
        ratio = int(round(target_count / cnt)) - 1
        aug_multiplier[cls] = int(np.clip(ratio, 0, max_aug))

    return train_counts, target_count, aug_multiplier

def augment_paired_signs(img_bgr, img_gray_clahe, rng):
    """
    Tăng cường dữ liệu đồng bộ cho cả 2 nhánh (ML màu & DL xám CLAHE):
    1. Cùng một ma trận biến đổi hình học: xoay [-15, +15] độ + dịch chuyển [-6%, +6%] + thu phóng [0.94, 1.06].
    2. Điều chỉnh độ sáng [-25%, +25%] trên kênh V (nhánh ML) và cường độ sáng (nhánh DL).
    """
    h, w = img_bgr.shape[:2]

    # 1. Sinh chung tham số biến đổi hình học
    angle = rng.uniform(-15.0, 15.0)
    scale = rng.uniform(0.94, 1.06)
    tx = rng.uniform(-0.06 * w, 0.06 * w)
    ty = rng.uniform(-0.06 * h, 0.06 * h)
    brightness_factor = rng.uniform(0.75, 1.25)

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    # Biến đổi nhánh ML (BGR)
    aug_bgr = cv2.warpAffine(
        img_bgr, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    hsv = cv2.cvtColor(aug_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * brightness_factor, 0, 255)
    aug_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Biến đổi nhánh DL (Grayscale + CLAHE)
    aug_gray = cv2.warpAffine(
        img_gray_clahe, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    aug_gray = np.clip(aug_gray.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)

    return aug_bgr, aug_gray

# ==============================================================================
# MODULE 2: TRÍCH XUẤT ĐẶC TRƯNG NHÁNH ML (CÂN BẰNG HÌNH DẠNG + MÀU SẮC KHÔNG GIAN)
# ==============================================================================
def extract_hog_feature(gray_img):
    """1. Đặc trưng hình dạng cục bộ HOG từ ảnh xám 64x64 -> Vector 1.764 chiều (đã chuẩn hóa L2)"""
    gray_eq = cv2.equalizeHist(gray_img)
    feat = hog(
        gray_eq,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    ).astype(np.float32)
    norm = np.linalg.norm(feat) + 1e-6
    return feat / norm

def extract_rich_color_features(hsv_img):
    """
    2. Đặc trưng màu sắc đa cấp -> Vector (512 + 36 + 18 = 566 chiều, chuẩn hóa L2):
       - 3D HSV Histogram (8x8x8 = 512 chiều)
       - 1D Hue Histogram lọc độ bão hòa S > 40 (36 bins) -> Bắt chuẩn màu Đỏ / Vàng / Xanh dương
       - Thống kê HSV theo vùng không gian (Toàn ảnh / Viền ngoài / Lõi trung tâm -> 18 chiều)
    """
    # a) 3D HSV Histogram
    hist_3d = cv2.calcHist(
        [hsv_img],
        channels=[0, 1, 2],
        mask=None,
        histSize=[8, 8, 8],
        ranges=[0, 180, 0, 256, 0, 256]
    )
    cv2.normalize(hist_3d, hist_3d)
    feat_3d = hist_3d.flatten()

    # b) 1D Hue Histogram chỉ xét các điểm có màu sắc rõ ràng (S > 40, V > 40)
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
    norm = np.linalg.norm(feat_color) + 1e-6
    return feat_color / norm

def extract_geometric_features(orig_w, orig_h):
    """3. Đặc trưng hình học gốc trước khi resize về 64x64 -> Vector 2 chiều"""
    aspect_ratio = orig_w / float(orig_h + 1e-6)
    log_area = np.log1p(orig_w * orig_h) / 15.0
    return np.array([aspect_ratio, log_area], dtype=np.float32)

def extract_combined_ml_features(img_bgr, orig_w=64, orig_h=64, color_weight=2.5):
    """Nối ghép HOG (1.764) + Rich Color (566, nhân trọng số) + Geometric (2) = 2.332 chiều"""
    gray_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return np.concatenate([
        extract_hog_feature(gray_img),
        extract_rich_color_features(hsv_img) * color_weight,
        extract_geometric_features(orig_w, orig_h)
    ]).astype(np.float32)

# ==============================================================================
# MODULE 3: XÂY DỰNG MA TRẬN ĐẶC TRƯNG & GIẢM CHIỀU PCA (TÁCH RIÊNG TRAIN/VAL/TEST)
# ==============================================================================
def build_feature_matrices(use_pca=True, variance_ratio=0.95, use_augmentation=True):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(FEAT_DIR, exist_ok=True)
    rng = np.random.default_rng(seed=42)

    if os.path.exists(BEST_PARAMS_PATH):
        with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
            svm_cfg = json.load(f).get("Multimodal_RBF_SVM", {})
            if "pca_var" in svm_cfg:
                variance_ratio = svm_cfg["pca_var"]

    print("1. Đang đọc bảng metadata (split & kích thước gốc) từ localization_labels.csv...")
    roi_meta_map = {}
    img_counter = {}

    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_file = row.get("image_filename") or row.get("filename") or row.get("image") or ""
            img_base = os.path.splitext(os.path.basename(img_file))[0]
            cls_name = (row.get("class_name") or row.get("label") or row.get("class") or "").strip()

            if "roi_filename" in row and row["roi_filename"]:
                roi_filename = os.path.basename(row["roi_filename"])
            else:
                roi_idx = (
                    row.get("roi_index")
                    or row.get("roi_id")
                    or row.get("bbox_index")
                    or row.get("index")
                )
                if roi_idx is None:
                    roi_idx = img_counter.get(img_base, 0)
                    img_counter[img_base] = roi_idx + 1
                roi_filename = f"{img_base}_roi{roi_idx}.jpg"

            if cls_name not in LABEL_TO_IDX:
                continue

            split_val = (row.get("split") or "train").strip().lower()
            split_group = split_val if split_val in ("train", "val", "test") else "train"
            orig_w = float(row.get("w") or row.get("width") or 64.0)
            orig_h = float(row.get("h") or row.get("height") or 64.0)
            roi_meta_map[(cls_name, roi_filename)] = (split_group, orig_w, orig_h)

    all_items = []
    for cls_name in CLASSES:
        cls_folder_ml = os.path.join(ROI_DIR, cls_name)
        cls_folder_dl = os.path.join(ROI_GRAY_DIR, cls_name)
        if not os.path.exists(cls_folder_ml):
            continue
        for fname in os.listdir(cls_folder_ml):
            if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                fpath_ml = os.path.join(cls_folder_ml, fname)
                fpath_dl = os.path.join(cls_folder_dl, fname)
                if not os.path.exists(fpath_dl):
                    continue
                split_group, orig_w, orig_h = roi_meta_map.get((cls_name, fname), ("train", 64.0, 64.0))
                all_items.append((cls_name, fpath_ml, fpath_dl, split_group, orig_w, orig_h))

    # Tính hệ số Adaptive Data Augmentation cho tập Train
    train_counts, target_count, aug_multiplier = compute_adaptive_aug_multiplier(all_items, max_aug=4)
    if not use_augmentation:
        aug_multiplier = {cls: 0 for cls in CLASSES}

    print(f"   -> Phân bố mẫu Train gốc: {train_counts}")
    print(f"   -> Ngưỡng mục tiêu cân bằng (Median): ~{target_count} mẫu/lớp | Hệ số sinh thêm: {aug_multiplier}")

    print(f"2. Đang trích xuất đặc trưng ML (HOG+RichColor+Geo) & nạp ảnh DL (Gray+CLAHE) cho {len(all_items)} mẫu...")
    t0 = time.time()
    data = {
        "train": {"ml_raw": [], "dl_gray": [], "y": []},
        "val":   {"ml_raw": [], "dl_gray": [], "y": []},
        "test":  {"ml_raw": [], "dl_gray": [], "y": []}
    }

    color_weight = 2.5
    for cls_name, fpath_ml, fpath_dl, split_group, orig_w, orig_h in tqdm(all_items, desc="Augment & Extract"):
        img_bgr = cv_imread_color(fpath_ml)
        img_gray = cv_imread_gray(fpath_dl)
        if img_bgr is None or img_gray is None:
            continue

        label_idx = LABEL_TO_IDX[cls_name]
        # Lưu bản gốc cho cả 3 tập Train / Val / Test
        data[split_group]["ml_raw"].append(extract_combined_ml_features(img_bgr, orig_w, orig_h, color_weight))
        data[split_group]["dl_gray"].append(img_gray[:, :, np.newaxis])  # (64, 64, 1)
        data[split_group]["y"].append(label_idx)

        # Chỉ sinh thêm ảnh tăng cường trên tập TRAIN theo hệ số thích nghi
        if split_group == "train" and use_augmentation:
            n_aug = aug_multiplier.get(cls_name, 0)
            for _ in range(n_aug):
                aug_bgr, aug_gray = augment_paired_signs(img_bgr, img_gray, rng)
                data["train"]["ml_raw"].append(extract_combined_ml_features(aug_bgr, orig_w, orig_h, color_weight))
                data["train"]["dl_gray"].append(aug_gray[:, :, np.newaxis])
                data["train"]["y"].append(label_idx)

    if len(data["train"]["y"]) == 0 or len(data["val"]["y"]) == 0 or len(data["test"]["y"]) == 0:
        raise ValueError(
            f"Thiếu dữ liệu ở một trong các tập! "
            f"Train={len(data['train']['y'])}, Val={len(data['val']['y'])}, Test={len(data['test']['y'])}. "
            f"Hãy chạy lại 1_data_preprocessing.py trước."
        )

    X_ml_tr_raw = np.array(data["train"]["ml_raw"], dtype=np.float32)
    X_ml_va_raw = np.array(data["val"]["ml_raw"], dtype=np.float32)
    X_ml_te_raw = np.array(data["test"]["ml_raw"], dtype=np.float32)
    print(f"   -> Kích thước vector ML gốc: {X_ml_tr_raw.shape[1]} chiều | Tổng mẫu Train: {len(data['train']['y'])} (Thời gian: {time.time() - t0:.2f}s)")

    # Fit StandardScaler CHỈ TRÊN TẬP TRAIN để chống rò rỉ dữ liệu (Data Leakage)
    geo_weight = 3.0
    scaler = StandardScaler()
    X_ml_tr_scaled = scaler.fit_transform(X_ml_tr_raw)
    X_ml_va_scaled = scaler.transform(X_ml_va_raw)
    X_ml_te_scaled = scaler.transform(X_ml_te_raw)

    X_ml_tr_scaled[:, -2:] *= geo_weight
    X_ml_va_scaled[:, -2:] *= geo_weight
    X_ml_te_scaled[:, -2:] *= geo_weight

    np.save(os.path.join(FEAT_DIR, "X_ml_train_scaled.npy"), X_ml_tr_scaled.astype(np.float32))
    np.save(os.path.join(FEAT_DIR, "X_ml_val_scaled.npy"), X_ml_va_scaled.astype(np.float32))

    if use_pca:
        print(f"3. Đang nén chiều dữ liệu ML bằng PCA (fit trên Train, giữ {variance_ratio*100:.0f}% phương sai)...")
        pca = PCA(n_components=variance_ratio, random_state=42)
        X_ml_tr_final = pca.fit_transform(X_ml_tr_scaled).astype(np.float32)
        X_ml_va_final = pca.transform(X_ml_va_scaled).astype(np.float32)
        X_ml_te_final = pca.transform(X_ml_te_scaled).astype(np.float32)
        print(f"   -> Số chiều sau PCA: {X_ml_tr_final.shape[1]} chiều "
              f"(Giảm {(1 - X_ml_tr_final.shape[1]/X_ml_tr_raw.shape[1])*100:.1f}% kích thước)")
    else:
        pca = None
        X_ml_tr_final = X_ml_tr_scaled.astype(np.float32)
        X_ml_va_final = X_ml_va_scaled.astype(np.float32)
        X_ml_te_final = X_ml_te_scaled.astype(np.float32)

    joblib.dump(
        {"scaler": scaler, "pca": pca, "geo_weight": geo_weight, "color_weight": color_weight},
        os.path.join(MODEL_DIR, "feature_transformer.pkl")
    )

    ml_splits = {"train": X_ml_tr_final, "val": X_ml_va_final, "test": X_ml_te_final}
    for sp in ("train", "val", "test"):
        np.save(os.path.join(FEAT_DIR, f"X_hog_hsv_{sp}.npy"), ml_splits[sp])
        np.save(os.path.join(FEAT_DIR, f"X_dl_gray_{sp}.npy"), np.array(data[sp]["dl_gray"], dtype=np.uint8))
        np.save(os.path.join(FEAT_DIR, f"y_{sp}.npy"), np.array(data[sp]["y"], dtype=np.int64))

    counts_tr_after = np.bincount(data["train"]["y"], minlength=len(CLASSES))
    print(f"\n[OK] Đã lưu bộ biến đổi tại: models/feature_transformer.pkl")
    print(f"[OK] Đã xuất ma trận DL (Gray+CLAHE 1 kênh) tại: outputs/features/X_dl_gray_*.npy")
    print(f"[OK] Phân bố Train sau Augmentation ({CLASSES}): {dict(zip(CLASSES, counts_tr_after.tolist()))}")
    print(f"[OK] Val={len(data['val']['y'])} mẫu gốc | Test={len(data['test']['y'])} mẫu gốc")

if __name__ == "__main__":
    build_feature_matrices(use_pca=True, variance_ratio=0.95, use_augmentation=True)