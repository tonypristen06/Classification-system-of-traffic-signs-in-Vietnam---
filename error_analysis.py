import os
import json
import numpy as np
import matplotlib.pyplot as plt
import cv2

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
DATA_DIR = os.path.join(PROJECT_DIR, "dataset")
ROI_DIR = os.path.join(DATA_DIR, "roi_dataset")
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")

CLASSES = ['P', 'W', 'R', 'I', 'S']

def format_top3(probs_row):
    """Định dạng chuỗi Top-3 nhãn có xác suất cao nhất"""
    top3_idx = np.argsort(probs_row)[::-1][:3]
    return " | ".join([f"{CLASSES[i]}:{probs_row[i]*100:.0f}%" for i in top3_idx])

def run_error_analysis():
    os.makedirs(OUT_DIR, exist_ok=True)

    ml_probs_path = os.path.join(OUT_DIR, "ml_test_probs.npy")
    dl_probs_path = os.path.join(OUT_DIR, "dl_test_probs.npy")
    y_test_path = os.path.join(FEAT_DIR, "y_test.npy")

    for p in [ml_probs_path, dl_probs_path, y_test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Thiếu tệp đầu vào: {p}. Hãy chạy evaluate.py trước.")

    ml_probs = np.load(ml_probs_path)
    dl_probs = np.load(dl_probs_path)
    y_test = np.load(y_test_path)

    ml_preds = np.argmax(ml_probs, axis=1)
    dl_preds = np.argmax(dl_probs, axis=1)

    ml_wrong = (ml_preds != y_test)
    dl_wrong = (dl_preds != y_test)

    both_wrong_idx = np.where(ml_wrong & dl_wrong)[0]
    only_ml_wrong_idx = np.where(ml_wrong & (~dl_wrong))[0]
    only_dl_wrong_idx = np.where((~ml_wrong) & dl_wrong)[0]

    breakdown = {
        "total_test_samples": int(len(y_test)),
        "ml_total_errors": int(np.sum(ml_wrong)),
        "dl_total_errors": int(np.sum(dl_wrong)),
        "both_models_wrong": int(len(both_wrong_idx)),
        "only_ml_wrong_dl_correct": int(len(only_ml_wrong_idx)),
        "only_dl_wrong_ml_correct": int(len(only_dl_wrong_idx)),
        "indices": {
            "both_wrong": both_wrong_idx.tolist(),
            "only_ml_wrong": only_ml_wrong_idx.tolist(),
            "only_dl_wrong": only_dl_wrong_idx.tolist()
        }
    }

    json_out = os.path.join(OUT_DIR, "6_error_breakdown.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(breakdown, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 90)
    print(f"[PHÂN TÍCH LỖI CHÉO TRÊN TẬP TEST ĐỘC LẬP ({len(y_test)} MẪU)]")
    print("=" * 90)
    print(f"- Tổng số ca dự đoán sai của Multimodal RBF SVM : {breakdown['ml_total_errors']} / {len(y_test)} mẫu (Acc: {(1 - breakdown['ml_total_errors']/len(y_test))*100:.2f}%)")
    print(f"- Tổng số ca dự đoán sai của Enhanced LeNet-5   : {breakdown['dl_total_errors']} / {len(y_test)} mẫu (Acc: {(1 - breakdown['dl_total_errors']/len(y_test))*100:.2f}%)")
    print(f"- Số ca CẢ HAI MÔ HÌNH CÙNG SAI (Hardest cases) : {breakdown['both_models_wrong']} mẫu -> Index: {both_wrong_idx.tolist()}")
    print(f"- Số ca CHỈ ML SAI (DL sửa đúng nhờ CNN)        : {breakdown['only_ml_wrong_dl_correct']} mẫu -> Index: {only_ml_wrong_idx.tolist()}")
    print(f"- Số ca CHỈ DL SAI (ML sửa đúng nhờ màu HSV)    : {breakdown['only_dl_wrong_ml_correct']} mẫu -> Index: {only_dl_wrong_idx.tolist()}")
    print("=" * 90)

    # Nạp ảnh Test để trực quan hóa
    x_dl_test_path = os.path.join(FEAT_DIR, "X_dl_gray_test.npy")
    test_paths_file = os.path.join(FEAT_DIR, "test_paths.json")

    use_raw_rgb = False
    test_paths = []
    if os.path.exists(test_paths_file):
        with open(test_paths_file, "r", encoding="utf-8") as f:
            test_paths = json.load(f)
        if len(test_paths) == len(y_test):
            use_raw_rgb = True

    X_dl_test = np.load(x_dl_test_path)
    # Xử lý chuẩn cả 2 trường hợp channel-last (N, 64, 64, 1) và channel-first (N, 1, 64, 64)
    if X_dl_test.ndim == 4:
        if X_dl_test.shape[-1] == 1:
            X_dl_test = X_dl_test[:, :, :, 0]
        elif X_dl_test.shape[1] == 1:
            X_dl_test = X_dl_test[:, 0, :, :]

    # Gom toàn bộ các ca lỗi theo thứ tự ưu tiên: Cả 2 cùng sai -> Chỉ DL sai -> Chỉ ML sai
    selected_cases = []
    for idx in both_wrong_idx:
        selected_cases.append((idx, "Cả 2 cùng sai"))
    for idx in only_dl_wrong_idx:
        selected_cases.append((idx, "Chỉ DL sai (ML đúng)"))
    for idx in only_ml_wrong_idx:
        selected_cases.append((idx, "Chỉ ML sai (DL đúng)"))

    if len(selected_cases) == 0:
        print("[INFO] Không có ca lỗi nào để vẽ lưới.")
        return

    # Hiển thị tối đa 16 ca lỗi tiêu biểu trên lưới 4 cột
    selected_cases = selected_cases[:16]
    cols = 4
    rows = int(np.ceil(len(selected_cases) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15.5, 4.1 * rows))
    axes = np.atleast_2d(axes)

    print("\n[CHI TIẾT TOP-3 XÁC SUẤT TRÊN TỪNG CA LỖI]")
    for plot_i in range(rows * cols):
        r, c = divmod(plot_i, cols)
        ax = axes[r, c]
        ax.set_xticks([])
        ax.set_yticks([])

        if plot_i >= len(selected_cases):
            ax.axis("off")
            continue

        sample_idx, group_tag = selected_cases[plot_i]
        true_cls = CLASSES[y_test[sample_idx]]
        ml_top3_str = format_top3(ml_probs[sample_idx])
        dl_top3_str = format_top3(dl_probs[sample_idx])

        print(f"Mẫu #{sample_idx:<4d} [{group_tag:<20s}] | Thực tế: {true_cls} | SVM: ({ml_top3_str}) | LeNet: ({dl_top3_str})")

        img_shown = False
        if use_raw_rgb and os.path.exists(test_paths[sample_idx]):
            bgr = cv2.imdecode(np.fromfile(test_paths[sample_idx], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                ax.imshow(cv2.cvtColor(cv2.resize(bgr, (64, 64)), cv2.COLOR_BGR2RGB))
                img_shown = True

        if not img_shown:
            ax.imshow(X_dl_test[sample_idx], cmap="gray")

        title_color = "#b2182b" if "Cả 2" in group_tag else ("#d95f02" if "DL sai" in group_tag else "#2b5c8f")
        ax.set_title(
            f"[{group_tag}] Mẫu #{sample_idx} (Thực tế: {true_cls})\n"
            f"SVM: {ml_top3_str}\n"
            f"LeNet: {dl_top3_str}",
            fontsize=8.0,
            color=title_color,
            fontweight="bold"
        )

    plt.tight_layout()
    grid_out = os.path.join(OUT_DIR, "6_error_cases_grid.png")
    plt.savefig(grid_out, dpi=300)
    plt.close()

    print("=" * 90)
    print(f"[OK] Đã xuất thống kê chi tiết tại: {json_out}")
    print(f"[OK] Đã xuất lưới ảnh phân tích lỗi tại: {grid_out}")

if __name__ == "__main__":
    run_error_analysis()