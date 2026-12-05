import os
import json
import cv2
import numpy as np

PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
ROI_DIR = os.path.join(PROJECT_DIR, "dataset", "roi_dataset")
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
CLASSES = ['P', 'W', 'R', 'I', 'S']

def find_exact_error_files():
    with open(os.path.join(OUT_DIR, "6_error_breakdown.json"), "r", encoding="utf-8") as f:
        breakdown = json.load(f)

    target_indices = (
        breakdown["indices"]["both_wrong"]
        + breakdown["indices"]["only_dl_wrong"]
        + breakdown["indices"]["only_ml_wrong"]
    )

    X_dl_test = np.load(os.path.join(FEAT_DIR, "X_dl_gray_test.npy"))
    y_test = np.load(os.path.join(FEAT_DIR, "y_test.npy"))
    if X_dl_test.ndim == 4:
        X_dl_test = X_dl_test[:, :, :, 0] if X_dl_test.shape[-1] == 1 else X_dl_test[:, 0, :, :]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for idx in target_indices:
        cls_label = CLASSES[y_test[idx]]
        target_img = X_dl_test[idx].astype(np.float32)
        cls_folder = os.path.join(ROI_DIR, cls_label)

        best_file = None
        min_diff = float("inf")

        for fname in os.listdir(cls_folder):
            if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
                continue
            fpath = os.path.join(cls_folder, fname)
            bgr = cv2.imdecode(np.fromfile(fpath, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            resized = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
            gray_clahe = clahe.apply(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)).astype(np.float32)
            diff = min(
                np.mean(np.abs(gray_clahe - target_img)),
                np.mean(np.abs((gray_clahe / 255.0) - target_img))
            )

            if diff < min_diff:
                min_diff = diff
                best_file = fname
                if min_diff < 1e-4:
                    break

        print(f"Mẫu #{idx:<4d} [Lớp {cls_label}] -> {os.path.join(cls_folder, best_file)} (sai số pixel={min_diff:.6f})")

if __name__ == "__main__":
    find_exact_error_files()