import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")

CLASSES = ['P', 'W', 'R', 'I', 'S']
CLASS_NAMES_VN = {
    'P': 'P (Cấm)',
    'W': 'W (Nguy hiểm)',
    'R': 'R (Hiệu lệnh)',
    'I': 'I (Chỉ dẫn)',
    'S': 'S (Biển phụ)'
}
NUM_CLASSES = len(CLASSES)

def extract_metrics_safe(rep_dict, probs, y_true):
    """Tự động đọc chỉ số từ JSON hoặc tính trực tiếp từ probs nếu tên khóa JSON khác nhau"""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
    preds = np.argmax(probs, axis=1)

    acc = rep_dict.get("test_accuracy") or rep_dict.get("accuracy") or accuracy_score(y_true, preds)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, preds, average="macro")
    _, _, wf1, _ = precision_recall_fscore_support(y_true, preds, average="weighted")

    macro_p = rep_dict.get("test_macro_precision") or rep_dict.get("macro_precision") or mp
    macro_r = rep_dict.get("test_macro_recall") or rep_dict.get("macro_recall") or mr
    macro_f1 = rep_dict.get("test_macro_f1") or rep_dict.get("macro_f1") or mf1
    weighted_f1 = rep_dict.get("test_weighted_f1") or rep_dict.get("weighted_f1") or wf1

    train_time = rep_dict.get("train_time_sec") or rep_dict.get("training_time_sec") or 0.0
    inf_ms = rep_dict.get("inference_ms_per_img") or rep_dict.get("inference_time_ms") or 0.0
    per_class = rep_dict.get("per_class_report") or rep_dict.get("classification_report") or classification_report(
        y_true, preds, target_names=CLASSES, output_dict=True
    )
    return {
        "acc": float(acc),
        "macro_p": float(macro_p),
        "macro_r": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "train_time": round(float(train_time), 2),
        "inf_ms": round(float(inf_ms), 4),
        "per_class": per_class
    }

def evaluate_and_compare():
    os.makedirs(OUT_DIR, exist_ok=True)

    ml_report_path = os.path.join(OUT_DIR, "ml_test_report.json")
    dl_report_path = os.path.join(OUT_DIR, "dl_test_report.json")
    ml_probs_path = os.path.join(OUT_DIR, "ml_test_probs.npy")
    dl_probs_path = os.path.join(OUT_DIR, "dl_test_probs.npy")
    y_test_path = os.path.join(FEAT_DIR, "y_test.npy")
    x_test_ml_path = os.path.join(FEAT_DIR, "X_hog_hsv_test.npy")

    if not os.path.exists(ml_probs_path):
        svm_model_path = os.path.join(MODEL_DIR, "best_svm_model.pkl")
        if os.path.exists(svm_model_path) and os.path.exists(x_test_ml_path):
            print("[INFO] Đang tính ml_test_probs.npy từ best_svm_model.pkl...")
            svm_model = joblib.load(svm_model_path)
            X_te_ml = np.load(x_test_ml_path)
            np.save(ml_probs_path, svm_model.predict_proba(X_te_ml))

    ml_rep_raw = json.load(open(ml_report_path, "r", encoding="utf-8")) if os.path.exists(ml_report_path) else {}
    dl_rep_raw = json.load(open(dl_report_path, "r", encoding="utf-8")) if os.path.exists(dl_report_path) else {}

    ml_probs = np.load(ml_probs_path)
    dl_probs = np.load(dl_probs_path)
    y_test = np.load(y_test_path)

    ml_m = extract_metrics_safe(ml_rep_raw, ml_probs, y_test)
    dl_m = extract_metrics_safe(dl_rep_raw, dl_probs, y_test)

    feat_dim = ml_rep_raw.get("feature_dim")
    if feat_dim is None and os.path.exists(x_test_ml_path):
        feat_dim = np.load(x_test_ml_path, mmap_mode="r").shape[1]
    feat_dim = feat_dim or 1068

    dl_params = dl_rep_raw.get("trainable_params", 3959665)

    # 1. Tính Macro ROC-AUC cho từng mô hình
    y_test_bin = label_binarize(y_test, classes=list(range(NUM_CLASSES)))
    ml_auc_per_class, dl_auc_per_class = {}, {}
    ml_fpr, ml_tpr, dl_fpr, dl_tpr = {}, {}, {}, {}

    for i, cls in enumerate(CLASSES):
        ml_fpr[i], ml_tpr[i], _ = roc_curve(y_test_bin[:, i], ml_probs[:, i])
        ml_auc_per_class[cls] = auc(ml_fpr[i], ml_tpr[i])

        dl_fpr[i], dl_tpr[i], _ = roc_curve(y_test_bin[:, i], dl_probs[:, i])
        dl_auc_per_class[cls] = auc(dl_fpr[i], dl_tpr[i])

    ml_macro_auc = float(np.mean(list(ml_auc_per_class.values())))
    dl_macro_auc = float(np.mean(list(dl_auc_per_class.values())))

    # 2. Tạo bảng tổng hợp đối chiếu
    summary_rows = [
        {
            "Mô hình": "Multimodal RBF SVM (Wei Li et al., 2022)",
            "Đầu vào": f"HOG+HSV+Geo -> PCA ({feat_dim}d)",
            "Test Accuracy (%)": round(ml_m["acc"] * 100, 2),
            "Macro Precision": round(ml_m["macro_p"], 4),
            "Macro Recall": round(ml_m["macro_r"], 4),
            "Macro F1-Score": round(ml_m["macro_f1"], 4),
            "Weighted F1-Score": round(ml_m["weighted_f1"], 4),
            "Macro ROC-AUC": round(ml_macro_auc, 4),
            "Thời gian Train (s)": ml_m["train_time"],
            "Tốc độ suy luận (ms/ảnh)": ml_m["inf_ms"]
        },
        {
            "Mô hình": "Enhanced LeNet-5 (Zaibi et al., 2021)",
            "Đầu vào": f"1-Ch Gray+CLAHE ({dl_params:,} params)",
            "Test Accuracy (%)": round(dl_m["acc"] * 100, 2),
            "Macro Precision": round(dl_m["macro_p"], 4),
            "Macro Recall": round(dl_m["macro_r"], 4),
            "Macro F1-Score": round(dl_m["macro_f1"], 4),
            "Weighted F1-Score": round(dl_m["weighted_f1"], 4),
            "Macro ROC-AUC": round(dl_macro_auc, 4),
            "Thời gian Train (s)": dl_m["train_time"],
            "Tốc độ suy luận (ms/ảnh)": dl_m["inf_ms"]
        }
    ]

    df_summary = pd.DataFrame(summary_rows)
    csv_out = os.path.join(OUT_DIR, "4_final_comparison.csv")
    df_summary.to_csv(csv_out, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 95)
    print("[BẢNG ĐỐI CHIẾU TỔNG HỢP TRÊN TẬP TEST ĐỘC LẬP (2.050 MẪU)]")
    print("=" * 95)
    print(df_summary.to_string(index=False))
    print("=" * 95)

    # 3. Biểu đồ cột so sánh F1-Score theo từng nhóm biển báo
    ml_f1s = [ml_m["per_class"][c]["f1-score"] for c in CLASSES]
    dl_f1s = [dl_m["per_class"][c]["f1-score"] for c in CLASSES]

    x = np.arange(NUM_CLASSES)
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    rects1 = ax.bar(x - width/2, ml_f1s, width, label="Multimodal RBF SVM (ML)", color="#2b5c8f")
    rects2 = ax.bar(x + width/2, dl_f1s, width, label="Enhanced LeNet-5 (DL)", color="#2e8b57")

    ax.set_ylabel("F1-Score")
    ax.set_title("So sánh F1-Score theo từng nhóm biển báo trên tập Test (QCVN 41:2019)")
    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_NAMES_VN[c] for c in CLASSES])
    ax.set_ylim(0.75, 1.03)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "4_per_class_f1_comparison.png"), dpi=300)
    plt.close()

    # 4. Biểu đồ đường cong ROC-AUC đa lớp
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#e41a1c", "#ff7f00", "#377eb8", "#4daf4a", "#984ea3"]

    for i, (cls, color) in enumerate(zip(CLASSES, colors)):
        axes[0].plot(ml_fpr[i], ml_tpr[i], color=color, lw=1.8,
                     label=f"{cls} (AUC = {ml_auc_per_class[cls]:.4f})")
        axes[1].plot(dl_fpr[i], dl_tpr[i], color=color, lw=1.8,
                     label=f"{cls} (AUC = {dl_auc_per_class[cls]:.4f})")

    for idx, title in enumerate([
        f"ROC Curve - Multimodal RBF SVM (Macro AUC = {ml_macro_auc:.4f})",
        f"ROC Curve - Enhanced LeNet-5 (Macro AUC = {dl_macro_auc:.4f})"
    ]):
        axes[idx].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
        axes[idx].set_xlim([0.0, 1.0])
        axes[idx].set_ylim([0.0, 1.02])
        axes[idx].set_xlabel("False Positive Rate (FPR)")
        axes[idx].set_ylabel("True Positive Rate (TPR)")
        axes[idx].set_title(title)
        axes[idx].legend(loc="lower right", fontsize=8.5)
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "4_roc_auc_comparison.png"), dpi=300)
    plt.close()

    print(f"[OK] Đã xuất bảng so sánh tại: {csv_out}")
    print("[OK] Đã xuất 2 biểu đồ đối chiếu: outputs/4_per_class_f1_comparison.png & outputs/4_roc_auc_comparison.png")

if __name__ == "__main__":
    evaluate_and_compare()