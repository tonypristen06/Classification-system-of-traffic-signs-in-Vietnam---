import os
import time
import json
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
BEST_PARAMS_PATH = os.path.join(OUT_DIR, "best_hyperparams.json")
TUNING_REPORT_PATH = os.path.join(OUT_DIR, "tuning_report.json")

CLASSES = ['P', 'W', 'R', 'I', 'S']
NUM_CLASSES = len(CLASSES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==============================================================================
# KIẾN TRÚC ENHANCED LENET-5 CHUẨN ZAIBI ET AL. (2021) (ĐỒNG BỘ VỚI 3b_train_dl.py)
# ==============================================================================
class EnhancedLeNet5(nn.Module):
    """
    Kiến trúc Enhanced LeNet-5 theo Zaibi et al. (2021):
    - Đầu vào 1 kênh Grayscale + CLAHE (64x64)
    - Block 1: Conv(5x5, 60) -> BN -> LeakyReLU -> Conv(5x5, 60) -> BN -> LeakyReLU -> MaxPool(2x2)
    - Block 2: Conv(3x3, 30) -> BN -> LeakyReLU -> Conv(3x3, 30) -> BN -> LeakyReLU -> MaxPool(2x2) -> Dropout
    - Classifier: 1 lớp FC duy nhất (500 nút) -> BN -> LeakyReLU -> Dropout -> Output (5 lớp)
    """
    def __init__(self, num_classes=5, dropout_rate=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 60, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(60),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(60, 60, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(60),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 64x64 -> 32x32
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(60, 30, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(30, 30, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            nn.Dropout(dropout_rate)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(30 * 16 * 16, 500, bias=False),
            nn.BatchNorm1d(500),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(500, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)


# ==============================================================================
# [1/2] TUNING MACHINE LEARNING: HOG + 3D HSV + GEO + PCA + RBF SVM
# ==============================================================================
def tune_ml(full_report, best_params):
    print("\n" + "=" * 75)
    print("[1/2] GRID SEARCH SIÊU THAM SỐ ML: HOG + 3D HSV + GEO + PCA + RBF SVM")
    print("=" * 75)

    X_tr_sc = np.load(os.path.join(FEAT_DIR, "X_ml_train_scaled.npy"))
    X_va_sc = np.load(os.path.join(FEAT_DIR, "X_ml_val_scaled.npy"))
    y_tr = np.load(os.path.join(FEAT_DIR, "y_train.npy"))
    y_va = np.load(os.path.join(FEAT_DIR, "y_val.npy"))

    pca_vars = [0.95, 0.99]
    c_values = [1.0, 5.0, 10.0, 20.0]
    gamma_values = ["scale", "auto"]

    best_f1 = -1.0
    best_cfg = None
    trial_logs = []

    for pca_var in pca_vars:
        pca = PCA(n_components=pca_var, random_state=42)
        X_tr_pca = pca.fit_transform(X_tr_sc)
        X_va_pca = pca.transform(X_va_sc)
        n_comp = X_tr_pca.shape[1]

        for C_val, gamma_val in itertools.product(c_values, gamma_values):
            t0 = time.time()
            clf = SVC(
                kernel="rbf",
                C=C_val,
                gamma=gamma_val,
                class_weight="balanced",
                cache_size=1000,
                random_state=42
            )
            clf.fit(X_tr_pca, y_tr)
            preds = clf.predict(X_va_pca)

            acc = accuracy_score(y_va, preds)
            macro_f1 = f1_score(y_va, preds, average="macro")
            elapsed = time.time() - t0

            record = {
                "pca_var": pca_var,
                "n_components": int(n_comp),
                "C": C_val,
                "gamma": gamma_val,
                "val_acc": round(float(acc), 4),
                "val_macro_f1": round(float(macro_f1), 4),
                "time_sec": round(elapsed, 2)
            }
            trial_logs.append(record)
            print(f"  PCA={pca_var:.2f} ({n_comp:4d}d) | C={C_val:4.1f} | gamma={gamma_val:5s} "
                  f"-> Val Acc={acc*100:6.2f}% | Macro F1={macro_f1:.4f} ({elapsed:.1f}s)")

            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_cfg = record

    print(f"\n>>> [BEST ML] PCA={best_cfg['pca_var']} ({best_cfg['n_components']}d) | C={best_cfg['C']} | gamma={best_cfg['gamma']} "
          f"| Val Macro F1={best_cfg['val_macro_f1']:.4f} (Acc={best_cfg['val_acc']*100:.2f}%)")

    best_params["Multimodal_RBF_SVM"] = best_cfg
    full_report["Multimodal_RBF_SVM"] = trial_logs


# ==============================================================================
# HÀM HỖ TRỢ HUẤN LUYỆN NHANH TRÊN GPU CHO GRID SEARCH DEEP LEARNING
# ==============================================================================
def prepare_dl_tensors():
    # Nạp ảnh xám 1 kênh đã qua CLAHE từ File 1 & features.py
    X_tr = np.load(os.path.join(FEAT_DIR, "X_dl_gray_train.npy")).astype(np.float32) / 255.0
    X_va = np.load(os.path.join(FEAT_DIR, "X_dl_gray_val.npy")).astype(np.float32) / 255.0
    y_tr = np.load(os.path.join(FEAT_DIR, "y_train.npy"))
    y_va = np.load(os.path.join(FEAT_DIR, "y_val.npy"))

    # Chuẩn hóa Z-score 1 kênh chỉ tính trên tập Train
    mean = float(X_tr.mean())
    std = float(X_tr.std() + 1e-6)

    X_tr = np.transpose((X_tr - mean) / std, (0, 3, 1, 2))  # (N, 1, 64, 64)
    X_va = np.transpose((X_va - mean) / std, (0, 3, 1, 2))

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_tr
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)

    train_ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32, device=DEVICE),
        torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
    )
    val_ds = TensorDataset(
        torch.tensor(X_va, dtype=torch.float32, device=DEVICE),
        torch.tensor(y_va, dtype=torch.long, device=DEVICE)
    )
    return train_ds, val_ds, weight_tensor


def evaluate_dl_config(train_ds, val_ds, weight_tensor, lr, dropout, batch_size, epochs=15):
    set_seed(42)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = EnhancedLeNet5(num_classes=NUM_CLASSES, dropout_rate=dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_val_acc = 0.0

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(bx)
                loss = criterion(out, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    preds = model(bx).argmax(dim=1)
                all_preds.append(preds)
                all_targets.append(by)

        y_pred_np = torch.cat(all_preds).cpu().numpy()
        y_true_np = torch.cat(all_targets).cpu().numpy()

        val_f1 = f1_score(y_true_np, y_pred_np, average="macro")
        val_acc = accuracy_score(y_true_np, y_pred_np)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc

    return best_val_acc, best_val_f1


# ==============================================================================
# [2/2] TUNING DEEP LEARNING: ENHANCED LENET-5 (GRAYSCALE + CLAHE)
# ==============================================================================
def tune_dl_model(full_report, best_params):
    train_ds, val_ds, weight_tensor = prepare_dl_tensors()

    search_space = {
        "lr": [1e-3, 5e-4, 1e-4],
        "dropout": [0.3, 0.5],
        "batch_size": [64, 128, 256]
    }
    combos = list(itertools.product(search_space["lr"], search_space["dropout"], search_space["batch_size"]))

    model_name = "Enhanced_LeNet5"
    print("\n" + "=" * 75)
    print(f"[2/2] GRID SEARCH SIÊU THAM SỐ DL: {model_name} (1-Channel Gray+CLAHE | Device: {DEVICE})")
    print("=" * 75)

    best_f1 = -1.0
    best_cfg = None
    trial_logs = []

    for lr, dropout, bs in combos:
        t0 = time.time()
        val_acc, val_f1 = evaluate_dl_config(
            train_ds, val_ds, weight_tensor,
            lr=lr, dropout=dropout, batch_size=bs, epochs=15
        )
        elapsed = time.time() - t0

        record = {
            "lr": lr,
            "dropout": dropout,
            "batch_size": bs,
            "val_acc": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_f1), 4),
            "time_sec": round(elapsed, 2)
        }
        trial_logs.append(record)
        print(f"  lr={lr:.0e} | dropout={dropout:.1f} | batch={bs:3d} "
              f"-> Val Acc={val_acc*100:6.2f}% | Macro F1={val_f1:.4f} ({elapsed:.1f}s)")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_cfg = record

    print(f"\n>>> [BEST {model_name}] lr={best_cfg['lr']} | dropout={best_cfg['dropout']} | batch={best_cfg['batch_size']} "
          f"| Val Macro F1={best_cfg['val_macro_f1']:.4f} (Acc={best_cfg['val_acc']*100:.2f}%)")

    best_params[model_name] = best_cfg
    full_report[model_name] = trial_logs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    best_params = {}
    full_report = {}

    tune_ml(full_report, best_params)
    tune_dl_model(full_report, best_params)

    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4, ensure_ascii=False)

    with open(TUNING_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 75)
    print(f"[HOÀN TẤT TUNING] Tổng thời gian: {(time.time() - t_start)/60:.2f} phút")
    print(f"  - Siêu tham số tối ưu đã lưu tại: {BEST_PARAMS_PATH}")
    print(f"  - Nhật ký toàn bộ quá trình thử nghiệm: {TUNING_REPORT_PATH}")
    print("=" * 75)


if __name__ == "__main__":
    main()