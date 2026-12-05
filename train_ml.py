import os
import time
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
BEST_PARAMS_PATH = os.path.join(OUT_DIR, "best_hyperparams.json")

CLASSES = ['P', 'W', 'R', 'I', 'S']

def train_and_evaluate_ml():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Nạp siêu tham số tối ưu từ best_hyperparams.json
    cfg = {"pca_var": 0.99, "C": 5.0, "gamma": "auto"}
    if os.path.exists(BEST_PARAMS_PATH):
        with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
            loaded = json.load(f).get("Multimodal_RBF_SVM", {})
            cfg.update(loaded)

    print("=" * 75)
    print(f"[HUẤN LUYỆN CHÍNH THỨC ML] Multimodal RBF SVM (Wei Li et al., 2022)")
    print(f"Cấu hình tối ưu: PCA={cfg['pca_var']} | C={cfg['C']} | gamma={cfg['gamma']}")
    print("=" * 75)

    # 2. Nạp ma trận đặc trưng đã nén PCA (1068 chiều)
    X_tr = np.load(os.path.join(FEAT_DIR, "X_hog_hsv_train.npy"))
    X_va = np.load(os.path.join(FEAT_DIR, "X_hog_hsv_val.npy"))
    X_te = np.load(os.path.join(FEAT_DIR, "X_hog_hsv_test.npy"))

    y_tr = np.load(os.path.join(FEAT_DIR, "y_train.npy"))
    y_va = np.load(os.path.join(FEAT_DIR, "y_val.npy"))
    y_te = np.load(os.path.join(FEAT_DIR, "y_test.npy"))

    print(f"[DATA] Train: {X_tr.shape} | Val: {X_va.shape} | Test: {X_te.shape}")

    # 3. Khởi tạo và huấn luyện mô hình SVC (bật probability=True để vẽ ROC-AUC ở File 4)
    t0 = time.time()
    svm_model = SVC(
        kernel="rbf",
        C=float(cfg["C"]),
        gamma=cfg["gamma"],
        class_weight="balanced",
        probability=True,
        cache_size=1500,
        random_state=42
    )
    svm_model.fit(X_tr, y_tr)
    train_time = time.time() - t0
    print(f"[TRAIN] Hoàn tất huấn luyện SVM trong {train_time:.2f} giây.")

    # Lưu mô hình
    model_path = os.path.join(MODEL_DIR, "best_svm_model.pkl")
    joblib.dump(svm_model, model_path)
    print(f"[SAVE] Đã lưu trọng số mô hình tại: {model_path}")

    # 4. Đánh giá trên tập Validation & Test độc lập
    val_preds = svm_model.predict(X_va)
    val_acc = accuracy_score(y_va, val_preds)
    _, _, val_f1, _ = precision_recall_fscore_support(y_va, val_preds, average="macro")

    # Đo tốc độ suy luận trung bình trên tập Test
    t_inf_start = time.time()
    test_probs = svm_model.predict_proba(X_te)
    test_preds = np.argmax(test_probs, axis=1)
    inf_time_ms = ((time.time() - t_inf_start) / len(X_te)) * 1000.0

    test_acc = accuracy_score(y_te, test_preds)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_te, test_preds, average="macro")
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_te, test_preds, average="weighted")

    print("\n" + "-" * 75)
    print(f"[KẾT QUẢ TEST - MULTIMODAL RBF SVM]")
    print(f"  - Validation Accuracy : {val_acc*100:.2f}% | Val Macro F1 : {val_f1:.4f}")
    print(f"  - Test Accuracy       : {test_acc*100:.2f}%")
    print(f"  - Test Macro F1       : {macro_f1:.4f} (Precision={macro_p:.4f}, Recall={macro_r:.4f})")
    print(f"  - Test Weighted F1    : {weighted_f1:.4f}")
    print(f"  - Tốc độ suy luận     : {inf_time_ms:.2f} ms/ảnh")
    print("-" * 75)
    print(classification_report(y_te, test_preds, target_names=CLASSES, digits=4))

    # 5. Vẽ và lưu Ma trận nhầm lẫn (Confusion Matrix)
    cm = confusion_matrix(y_te, test_preds)
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Confusion Matrix - Multimodal RBF SVM\n(Test Acc: {test_acc*100:.2f}% | Macro F1: {macro_f1:.4f})")
    plt.xlabel("Dự đoán (Predicted)")
    plt.ylabel("Thực tế (Ground Truth)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "3a_cm_svm.png"), dpi=300)
    plt.close()

    # 6. Xuất báo cáo JSON và xác suất dự đoán cho File 4 & File 6
    np.save(os.path.join(OUT_DIR, "ml_test_probs.npy"), test_probs)
    report_dict = classification_report(y_te, test_preds, target_names=CLASSES, output_dict=True)
    summary_report = {
        "model_name": "Multimodal_RBF_SVM",
        "hyperparams": cfg,
        "feature_dim": int(X_tr.shape[1]),
        "train_time_sec": round(train_time, 2),
        "inference_ms_per_img": round(inf_time_ms, 4),
        "val_accuracy": round(float(val_acc), 4),
        "val_macro_f1": round(float(val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_precision": round(float(macro_p), 4),
        "test_macro_recall": round(float(macro_r), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "test_weighted_f1": round(float(weighted_f1), 4),
        "per_class_report": report_dict
    }
    with open(os.path.join(OUT_DIR, "ml_test_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=4, ensure_ascii=False)

    print("[OK] Đã xuất báo cáo outputs/ml_test_report.json và biểu đồ outputs/3a_cm_svm.png")

if __name__ == "__main__":
    train_and_evaluate_ml()