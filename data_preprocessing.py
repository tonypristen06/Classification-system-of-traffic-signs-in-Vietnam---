import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# CẤU HÌNH CHUNG CHO TOÀN BỘ DỰ ÁN
# ==============================================================================
DATASET_DIR = "dataset"
OUTPUT_DIR = "outputs"
SPLITS = ["train", "test"]
CLASSES = ["Cam", "Chidan", "Hieulenh", "Nguyhiem", "Phu"]
TARGET_SIZE = (64, 64)

# Tự động tạo thư mục outputs nếu chưa tồn tại
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================================
# MODULE 1: HÀM TIỀN XỬ LÝ CHUẨN CHO 1 ẢNH (DÙNG CHUNG CHO TRAIN & INFERENCE)
# ==============================================================================
def preprocess_image(img_bgr, target_size=TARGET_SIZE):
    """
    Quy trình tiền xử lý ảnh biển báo giao thông:
    1. Chuẩn hóa kích thước về 64x64 pixels (dùng nội suy phù hợp tránh răng cưa).
    2. Cân bằng sáng cục bộ CLAHE trên kênh L (không gian LAB) để khắc phục ảnh tối
       nhưng vẫn giữ nguyên vẹn sắc độ màu gốc của biển báo.
    3. Làm sắc nét biên cạnh (Unsharp Masking) giúp nổi bật mũi tên, chữ số, viền.

    Trả về:
        sharpened_bgr (np.ndarray): Ảnh màu BGR đã tiền xử lý.
        gray (np.ndarray): Ảnh xám 1 kênh (dùng cho Canny & HOG).
        hsv (np.ndarray): Ảnh HSV (dùng cho Color Histogram).
    """
    # Bước 1: Resize đồng nhất kích thước
    interp = cv2.INTER_AREA if (img_bgr.shape[0] > target_size[0]) else cv2.INTER_CUBIC
    resized = cv2.resize(img_bgr, target_size, interpolation=interp)

    # Bước 2: Cân bằng sáng CLAHE trên kênh L (LAB)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)

    # Bước 3: Làm sắc nét ảnh (Unsharp Masking)
    gaussian_blur = cv2.GaussianBlur(enhanced_bgr, (0, 0), sigmaX=1.5)
    sharpened_bgr = cv2.addWeighted(enhanced_bgr, 1.5, gaussian_blur, -0.5, 0)

    # Xuất các không gian màu phục vụ trích xuất đặc trưng phía sau
    gray = cv2.cvtColor(sharpened_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(sharpened_bgr, cv2.COLOR_BGR2HSV)

    return sharpened_bgr, gray, hsv


# ==============================================================================
# MODULE 2: TẢI VÀ TIỀN XỬ LÝ TOÀN BỘ DATASET (GỌI TỪ FILE 2_features.py)
# ==============================================================================
def load_preprocessed_data(split="train"):
    """
    Đọc toàn bộ ảnh trong dataset/<split>/, áp dụng preprocess_image()
    và trả về danh sách các ảnh đã làm sạch kèm nhãn số (0 -> 4).
    """
    bgr_list, gray_list, hsv_list, labels = [], [], [], []
    split_dir = os.path.join(DATASET_DIR, split)

    for label_idx, cls in enumerate(CLASSES):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"[Cảnh báo] Không tìm thấy thư mục: {cls_dir}")
            continue

        for fname in os.listdir(cls_dir):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(cls_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue

            sharp_bgr, gray, hsv = preprocess_image(img)
            bgr_list.append(sharp_bgr)
            gray_list.append(gray)
            hsv_list.append(hsv)
            labels.append(label_idx)

    return bgr_list, gray_list, hsv_list, np.array(labels)


# ==============================================================================
# MODULE 3: KHÁM PHÁ DỮ LIỆU (EDA) & XUẤT BIỂU ĐỒ BÁO CÁO
# ==============================================================================
def run_eda():
    stats = {split: {cls: 0 for cls in CLASSES} for split in SPLITS}
    widths, heights, brightness_vals = [], [], []
    sample_images = {}

    for split in SPLITS:
        for cls in CLASSES:
            folder = os.path.join(DATASET_DIR, split, cls)
            if not os.path.exists(folder):
                continue
            files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            stats[split][cls] = len(files)

            for fname in files:
                img_path = os.path.join(folder, fname)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                h, w, _ = img.shape
                widths.append(w)
                heights.append(h)

                # Tính độ sáng trung bình qua kênh V trong HSV
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                brightness_vals.append(np.mean(hsv[:, :, 2]))

                # Lưu 1 ảnh mẫu mỗi lớp để trực quan hóa
                if split == "train" and cls not in sample_images:
                    sample_images[cls] = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), w, h)

    if len(widths) == 0:
        print("[Lỗi] Không tìm thấy dữ liệu ảnh trong thư mục 'dataset/'. Vui lòng kiểm tra lại đường dẫn!")
        return

    # 1. In bảng thống kê ra Console
    print("\n" + "=" * 55)
    print("THỐNG KÊ KHÁM PHÁ DỮ LIỆU (EDA)")
    print("=" * 55)
    print(f"{'Lớp biển báo':<15} | {'Train':<10} | {'Test':<10} | {'Tổng':<10}")
    print("-" * 55)
    for cls in CLASSES:
        tr = stats["train"][cls]
        te = stats["test"][cls]
        print(f"{cls:<15} | {tr:<10} | {te:<10} | {tr + te:<10}")
    print("-" * 55)
    print(f"- Kích thước gốc trung bình : {np.mean(widths):.1f} x {np.mean(heights):.1f} px")
    print(f"- Độ sáng trung bình (0-255): {np.mean(brightness_vals):.1f}")
    print(f"- Tỷ lệ ảnh thiếu sáng (<80): {np.mean(np.array(brightness_vals) < 80) * 100:.1f}%")
    print("=" * 55 + "\n")

    # 2. Vẽ và lưu 3 biểu đồ phân tích dữ liệu
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    x = np.arange(len(CLASSES))
    bar_w = 0.35
    axes[0].bar(x - bar_w/2, [stats["train"][c] for c in CLASSES], bar_w, label="Train", color="#2b5c8f")
    axes[0].bar(x + bar_w/2, [stats["test"][c] for c in CLASSES], bar_w, label="Test", color="#e07a5f")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASSES)
    axes[0].set_title("Phân bố số lượng ảnh theo lớp")
    axes[0].set_ylabel("Số lượng ảnh")
    axes[0].legend()

    axes[1].scatter(widths, heights, alpha=0.4, color="#3d405b", s=15)
    axes[1].axvline(64, color="red", linestyle="--", label="Chuẩn 64x64")
    axes[1].axhline(64, color="red", linestyle="--")
    axes[1].set_title("Phân bố kích thước ảnh gốc (px)")
    axes[1].set_xlabel("Chiều rộng (Width)")
    axes[1].set_ylabel("Chiều cao (Height)")
    axes[1].legend()

    axes[2].hist(brightness_vals, bins=25, color="#81b29a", edgecolor="black")
    axes[2].axvline(80, color="red", linestyle="--", label="Ngưỡng ảnh tối (<80)")
    axes[2].set_title("Phân bố độ sáng (Kênh V - HSV)")
    axes[2].set_xlabel("Giá trị độ sáng (0 - 255)")
    axes[2].set_ylabel("Số lượng ảnh")
    axes[2].legend()

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "1_eda_charts.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[OK] Đã lưu biểu đồ EDA tại: {chart_path}")

    # 3. Lưu lưới ảnh mẫu gốc của 5 lớp
    if sample_images:
        fig2, axes2 = plt.subplots(1, len(sample_images), figsize=(15, 3.2))
        for idx, (cls, (img_rgb, w, h)) in enumerate(sample_images.items()):
            axes2[idx].imshow(img_rgb)
            axes2[idx].set_title(f"{cls}\n({w}x{h} px)")
            axes2[idx].axis("off")
        plt.tight_layout()
        sample_path = os.path.join(OUTPUT_DIR, "2_eda_samples.png")
        plt.savefig(sample_path, dpi=300)
        plt.close()
        print(f"[OK] Đã lưu ảnh mẫu gốc tại: {sample_path}")


def visualize_preprocessing(sample_img_path):
    """Xuất ảnh minh họa Trước vs Sau tiền xử lý để đưa vào báo cáo"""
    raw = cv2.imread(sample_img_path)
    if raw is None:
        return
    sharp_bgr, gray, _ = preprocess_image(raw)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    axes[0].imshow(cv2.cvtColor(cv2.resize(raw, TARGET_SIZE), cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Ảnh gốc (Resize 64x64)")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2RGB))
    axes[1].set_title("2. Sau CLAHE + Sharpening")
    axes[1].axis("off")

    axes[2].imshow(gray, cmap="gray")
    axes[2].set_title("3. Ảnh xám (Đầu vào HOG/Canny)")
    axes[2].axis("off")

    plt.tight_layout()
    comp_path = os.path.join(OUTPUT_DIR, "3_preprocessing_comparison.png")
    plt.savefig(comp_path, dpi=300)
    plt.close()
    print(f"[OK] Đã lưu ảnh so sánh tiền xử lý tại: {comp_path}")


# ==============================================================================
# CHẠY THỬ NGHIỆM KHI GỌI TRỰC TIẾP FILE NÀY
# ==============================================================================
if __name__ == "__main__":
    run_eda()
    
    # Tìm 1 ảnh bất kỳ trong tập train để xuất hình minh họa tiền xử lý
    for cls in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, "train", cls)
        if os.path.exists(cls_dir):
            imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if imgs:
                visualize_preprocessing(os.path.join(cls_dir, imgs[0]))
                break