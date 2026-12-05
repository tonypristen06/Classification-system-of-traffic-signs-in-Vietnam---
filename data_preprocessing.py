import os
import csv
import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from tqdm import tqdm

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
BASE_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki\dataset"
NDJSON_PATH = os.path.join(BASE_DIR, "classification-of-traffic-signs-vn.ndjson")

RAW_DIR = os.path.join(BASE_DIR, "raw_dataset")
ROI_DIR = os.path.join(BASE_DIR, "roi_dataset")
ROI_GRAY_DIR = os.path.join(BASE_DIR, "roi_dataset_gray_clahe")  # Đầu ra chuẩn Zaibi et al. (2021) cho LeNet-5
CSV_PATH = os.path.join(BASE_DIR, "localization_labels.csv")

IMG_SIZE = 64
# 5 nhóm biển báo cơ bản theo Điều 15 QCVN 41:2019/BGTVT (bỏ qua IE)
VALID_CLASSES = {'P', 'W', 'R', 'I', 'S'}

# ================= HÀM HỖ TRỢ ĐƯỜNG DẪN TIẾNG VIỆT =================
def cv_imread(file_path):
    return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)

def cv_imwrite(file_path, img):
    ext = os.path.splitext(file_path)[1]
    result, n = cv2.imencode(ext, img)
    if result:
        with open(file_path, mode='w+b') as f:
            n.tofile(f)

# ================= BƯỚC 1: ĐỌC NDJSON & TẢI ẢNH =================
def load_ndjson_and_download():
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(NDJSON_PATH, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    # Dòng 1 chứa metadata & class_names
    meta = lines[0]
    class_map = {int(k): v for k, v in meta.get("class_names", {}).items()}
    image_items = [item for item in lines[1:] if item.get("type") == "image"]

    print(f"[Bước 1] Danh sách lớp gốc trong dataset: {class_map}")
    print(f"[Bước 1] Các lớp giữ lại (5 nhóm chuẩn): {sorted(VALID_CLASSES)}")
    print(f"[Bước 1] Tổng số ảnh tìm thấy: {len(image_items)}")

    tasks = []
    for item in image_items:
        fname = item["file"]
        url = item["url"]
        img_path = os.path.join(RAW_DIR, fname)
        if not os.path.exists(img_path):
            tasks.append((url, img_path))

    def _download(task):
        url, path = task
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f"Lỗi khi tải ảnh từ {url}: {e}")

    if tasks:
        print(f"Đang tải {len(tasks)} ảnh về {RAW_DIR}...")
        with ThreadPoolExecutor(max_workers=16) as executor:
            list(tqdm(executor.map(_download, tasks), total=len(tasks)))
    else:
        print("-> Toàn bộ ảnh gốc đã có sẵn trong raw_dataset!")

    return class_map, image_items

# ================= BƯỚC 2: TIỀN XỬ LÝ ẢNH ROI CHO 2 NHÁNH =================
def preprocess_roi_ml(roi):
    """Nhánh ML (RBF SVM): Chuẩn hóa 64x64 và cân bằng sáng CLAHE trên kênh L (không gian LAB)"""
    resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)
    return enhanced

def preprocess_roi_lenet5(roi):
    """
    Nhánh DL (Enhanced LeNet-5 theo Zaibi et al., 2021):
    Resize 64x64 -> Chuyển thang xám (Grayscale) -> Cân bằng Histogram thích nghi (CLAHE)
    """
    resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    return gray_eq

# ================= BƯỚC 3: CẮT ROI & XUẤT NHÃN LOCALIZATION =================
def process_dataset(class_map, image_items):
    os.makedirs(ROI_DIR, exist_ok=True)
    os.makedirs(ROI_GRAY_DIR, exist_ok=True)

    # Dọn dẹp thư mục cũ của các lớp bị loại bỏ (ví dụ IE) ở cả 2 thư mục ROI
    for target_dir in [ROI_DIR, ROI_GRAY_DIR]:
        for old_folder in os.listdir(target_dir):
            if old_folder not in VALID_CLASSES:
                old_path = os.path.join(target_dir, old_folder)
                if os.path.isdir(old_path):
                    shutil.rmtree(old_path)
                    print(f"-> Đã dọn dẹp thư mục lớp loại bỏ: {old_path}")

    csv_rows = []
    roi_count = 0
    class_counts = {name: 0 for name in sorted(VALID_CLASSES)}

    for item in tqdm(image_items, desc="[Bước 2] Cắt ROI & Tiền xử lý (ML + LeNet-5)"):
        fname = item["file"]
        split = item.get("split", "train")
        img_path = os.path.join(RAW_DIR, fname)

        if not os.path.exists(img_path):
            continue

        img = cv_imread(img_path)
        if img is None:
            continue

        h_img, w_img = img.shape[:2]
        boxes = item.get("annotations", {}).get("boxes", [])

        base_name = os.path.splitext(fname)[0]
        for idx, box in enumerate(boxes):
            # Định dạng YOLO: [class_id, x_center_norm, y_center_norm, w_norm, h_norm]
            cls_id = int(box[0])
            xc_norm, yc_norm, w_norm, h_norm = box[1], box[2], box[3], box[4]
            class_name = class_map.get(cls_id, str(cls_id))

            # Bỏ qua lớp không thuộc 5 nhóm chuẩn (ví dụ IE)
            if class_name not in VALID_CLASSES:
                continue

            # Quy đổi tọa độ chuẩn hóa sang tọa độ pixel (x_min, y_min, w, h)
            w = int(round(w_norm * w_img))
            h = int(round(h_norm * h_img))
            x = max(0, int(round((xc_norm - w_norm / 2.0) * w_img)))
            y = max(0, int(round((yc_norm - h_norm / 2.0) * h_img)))

            x2 = min(w_img, x + w)
            y2 = min(h_img, y + h)
            actual_w = x2 - x
            actual_h = y2 - y

            # Lọc bỏ các khung quá nhỏ (nhiễu < 10px)
            if actual_w < 10 or actual_h < 10:
                continue

            roi = img[y:y2, x:x2]
            if roi.size == 0:
                continue

            # 1. Lưu thông tin cho bài toán Localization (kèm tập train/val/test)
            csv_rows.append([fname, split, class_name, x, y, actual_w, actual_h, w_img, h_img])

            # 2a. Tiền xử lý và lưu ảnh màu ROI cho nhánh ML (HOG + HSV + Geometric)
            clean_roi_ml = preprocess_roi_ml(roi)
            class_dir_ml = os.path.join(ROI_DIR, class_name)
            os.makedirs(class_dir_ml, exist_ok=True)
            cv_imwrite(os.path.join(class_dir_ml, f"{base_name}_roi{idx}.jpg"), clean_roi_ml)

            # 2b. Tiền xử lý và lưu ảnh xám CLAHE cho nhánh DL (Enhanced LeNet-5 - Zaibi et al., 2021)
            clean_roi_dl = preprocess_roi_lenet5(roi)
            class_dir_dl = os.path.join(ROI_GRAY_DIR, class_name)
            os.makedirs(class_dir_dl, exist_ok=True)
            cv_imwrite(os.path.join(class_dir_dl, f"{base_name}_roi{idx}.jpg"), clean_roi_dl)

            roi_count += 1
            class_counts[class_name] += 1

    # Ghi file localization_labels.csv
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["image_filename", "split", "class_name", "x", "y", "w", "h", "img_width", "img_height"])
        writer.writerows(csv_rows)

    print("\n================ TỔNG KẾT TIỀN XỬ LÝ ================")
    print(f"- Tổng số mẫu ROI đã cắt & chuẩn hóa:      {roi_count} ảnh")
    print(f"- Thư mục ROI màu (Nhánh ML - SVM):         {ROI_DIR}")
    print(f"- Thư mục ROI xám CLAHE (Nhánh DL - LeNet): {ROI_GRAY_DIR}")
    print(f"- File tọa độ Bounding Box:                 {CSV_PATH}")
    print("- Phân bố số lượng từng lớp:")
    for cls, cnt in sorted(class_counts.items()):
        print(f"   + Lớp {cls}: {cnt} ảnh")

if __name__ == "__main__":
    class_map, image_items = load_ndjson_and_download()
    process_dataset(class_map, image_items)