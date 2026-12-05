import os
import time
import json
import copy
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
FEAT_DIR = os.path.join(PROJECT_DIR, "outputs", "features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
BEST_PARAMS_PATH = os.path.join(OUT_DIR, "best_hyperparams.json")
NORM_STATS_PATH = os.path.join(MODEL_DIR, "dl_norm_stats.json")

CLASSES = ['P', 'W', 'R', 'I', 'S']
NUM_CLASSES = len(CLASSES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==============================================================================
# KIẾN TRÚC ENHANCED LENET-5 CHUẨN ZAIBI ET AL. (2021)
# ==============================================================================
class EnhancedLeNet5(nn.Module):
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


def prepare_all_datasets():
    X_tr_raw = np.load(os.path.join(FEAT_DIR, "X_dl_gray_train.npy")).astype(np.float32) / 255.0
    X_va_raw = np.load(os.path.join(FEAT_DIR, "X_dl_gray_val.npy")).astype(np.float32) / 255.0
    X_te_raw = np.load(os.path.join(FEAT_DIR, "X_dl_gray_test.npy")).astype(np.float32) / 255.0

    y_tr = np.load(os.path.join(FEAT_DIR, "y_train.npy"))
    y_va = np.load(os.path.join(FEAT_DIR, "y_val.npy"))
    y_te = np.load(os.path.join(FEAT_DIR, "y_test.npy"))

    # Chuẩn hóa Z-score chỉ tính trên tập Train
    mean = float(X_tr_raw.mean())
    std = float(X_tr_raw.std() + 1e-6)

    with open(NORM_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "preprocessing": "Grayscale + CLAHE + Z-score",
            "in_channels": 1,
            "mean": mean,
            "std": std
        }, f, indent=4)

    X_tr = np.transpose((X_tr_raw - mean) / std, (0, 3, 1, 2))
    X_va = np.transpose((X_va_raw - mean) / std, (0, 3, 1, 2))
    X_te = np.transpose((X_te_raw - mean) / std, (0, 3, 1, 2))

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
    test_ds = TensorDataset(
        torch.tensor(X_te, dtype=torch.float32, device=DEVICE),
        torch.tensor(y_te, dtype=torch.long, device=DEVICE)
    )
    return train_ds, val_ds, test_ds, y_te, weight_tensor


def train_and_evaluate_dl(epochs=45, patience=10):
    set_seed(42)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Nạp siêu tham số tối ưu từ best_hyperparams.json
    cfg = {"lr": 0.0005, "dropout": 0.5, "batch_size": 64}
    if os.path.exists(BEST_PARAMS_PATH):
        with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
            loaded = json.load(f).get("Enhanced_LeNet5", {})
            cfg.update(loaded)

    print("=" * 75)
    print(f"[HUẤN LUYỆN CHÍNH THỨC DL] Enhanced LeNet-5 (Zaibi et al., 2021)")
    print(f"Cấu hình tối ưu: lr={cfg['lr']} | dropout={cfg['dropout']} | batch_size={cfg['batch_size']} | Device={DEVICE}")
    print("=" * 75)

    train_ds, val_ds, test_ds, y_te, weight_tensor = prepare_all_datasets()
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    model = EnhancedLeNet5(num_classes=NUM_CLASSES, dropout_rate=float(cfg["dropout"])).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] Tổng số tham số huấn luyện: {total_params:,} tham số")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(bx)
                loss = criterion(out, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += loss.item() * by.size(0)
            tr_correct += (out.argmax(dim=1) == by).sum().item()
            tr_total += by.size(0)
        scheduler.step()

        # Đánh giá trên Validation
        model.eval()
        va_loss_sum, va_preds, va_targets = 0.0, [], []
        with torch.no_grad():
            for bx, by in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(bx)
                    loss = criterion(out, by)
                va_loss_sum += loss.item() * by.size(0)
                va_preds.append(out.argmax(dim=1))
                va_targets.append(by)

        y_va_pred = torch.cat(va_preds).cpu().numpy()
        y_va_true = torch.cat(va_targets).cpu().numpy()

        tr_loss = tr_loss_sum / tr_total
        tr_acc = tr_correct / tr_total
        va_loss = va_loss_sum / len(y_va_true)
        va_acc = accuracy_score(y_va_true, y_va_pred)
        va_f1 = f1_score(y_va_true, y_va_pred, average="macro")

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["val_f1"].append(va_f1)

        mark = ""
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_val_acc = va_acc
            best_weights = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
            mark = " <-- [BEST]"
        else:
            no_improve_epochs += 1

        if epoch % 5 == 0 or epoch == 1 or mark != "":
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% "
                  f"| Val Loss: {va_loss:.4f} Acc: {va_acc*100:.2f}% Macro F1: {va_f1:.4f}{mark}")

        if no_improve_epochs >= patience:
            print(f"[EARLY STOPPING] Dừng sớm tại epoch {epoch} do Val Macro F1 không cải thiện sau {patience} epochs.")
            break

    train_time = time.time() - t0
    model.load_state_dict(best_weights)
    model_path = os.path.join(MODEL_DIR, "best_Enhanced_LeNet5.pth")
    torch.save(best_weights, model_path)
    print(f"\n[SAVE] Đã lưu bộ trọng số tốt nhất tại: {model_path} (Thời gian train: {train_time:.2f}s)")

    # 3. Đánh giá chính thức trên tập Test độc lập & đo tốc độ suy luận
    model.eval()
    all_probs = []
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_inf_start = time.time()
    with torch.no_grad():
        for bx, _ in test_loader:
            probs = torch.softmax(model(bx), dim=1)
            all_probs.append(probs.cpu().numpy())
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    inf_time_ms = ((time.time() - t_inf_start) / len(y_te)) * 1000.0

    test_probs = np.vstack(all_probs)
    test_preds = np.argmax(test_probs, axis=1)

    test_acc = accuracy_score(y_te, test_preds)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_te, test_preds, average="macro")
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_te, test_preds, average="weighted")

    print("\n" + "-" * 75)
    print(f"[KẾT QUẢ TEST - ENHANCED LENET-5 (GRAYSCALE + CLAHE)]")
    print(f"  - Best Val Accuracy   : {best_val_acc*100:.2f}% | Best Val Macro F1 : {best_val_f1:.4f}")
    print(f"  - Test Accuracy       : {test_acc*100:.2f}%")
    print(f"  - Test Macro F1       : {macro_f1:.4f} (Precision={macro_p:.4f}, Recall={macro_r:.4f})")
    print(f"  - Test Weighted F1    : {weighted_f1:.4f}")
    print(f"  - Tốc độ suy luận     : {inf_time_ms:.4f} ms/ảnh")
    print("-" * 75)
    print(classification_report(y_te, test_preds, target_names=CLASSES, digits=4))

    # 4. Vẽ biểu đồ đường cong hội tụ (Loss & Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_title("Đường cong Hàm mất mát (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot([a * 100 for a in history["train_acc"]], label="Train Accuracy (%)")
    axes[1].plot([a * 100 for a in history["val_acc"]], label="Val Accuracy (%)")
    axes[1].set_title("Đường cong Độ chính xác (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "3b_training_curves_lenet5.png"), dpi=300)
    plt.close()

    # 5. Vẽ Ma trận nhầm lẫn (Confusion Matrix)
    cm = confusion_matrix(y_te, test_preds)
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Confusion Matrix - Enhanced LeNet-5 (Gray+CLAHE)\n(Test Acc: {test_acc*100:.2f}% | Macro F1: {macro_f1:.4f})")
    plt.xlabel("Dự đoán (Predicted)")
    plt.ylabel("Thực tế (Ground Truth)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "3b_cm_lenet5.png"), dpi=300)
    plt.close()

    # 6. Xuất báo cáo JSON và xác suất dự đoán cho File 4 & File 6
    np.save(os.path.join(OUT_DIR, "dl_test_probs.npy"), test_probs)
    report_dict = classification_report(y_te, test_preds, target_names=CLASSES, output_dict=True)
    summary_report = {
        "model_name": "Enhanced_LeNet5",
        "hyperparams": cfg,
        "trainable_params": int(total_params),
        "train_time_sec": round(train_time, 2),
        "inference_ms_per_img": round(inf_time_ms, 4),
        "val_accuracy": round(float(best_val_acc), 4),
        "val_macro_f1": round(float(best_val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_precision": round(float(macro_p), 4),
        "test_macro_recall": round(float(macro_r), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "test_weighted_f1": round(float(weighted_f1), 4),
        "per_class_report": report_dict
    }
    with open(os.path.join(OUT_DIR, "dl_test_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=4, ensure_ascii=False)

    print("[OK] Đã xuất báo cáo outputs/dl_test_report.json và 2 biểu đồ tại outputs/")

if __name__ == "__main__":
    train_and_evaluate_dl(epochs=45, patience=10)