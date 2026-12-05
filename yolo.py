import os
import yaml
import torch
from ultralytics import YOLO

PROJECT_DIR = r"D:\pristen\UIT\hk1 - 2026 - 2027\cs231\do an cuoi ki\do an cuoi ki"
YAML_PATH = os.path.join(PROJECT_DIR, "yolo_dataset_1class", "data.yaml")
LAST_CKPT = os.path.join(PROJECT_DIR, "runs", "detect", "train_1class_yolov8s", "weights", "last.pt")

def resume_training():
    # Tắt benchmark cuDNN để tránh lỗi CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH trên Windows
    torch.backends.cudnn.benchmark = False

    if not os.path.exists(LAST_CKPT):
        raise FileNotFoundError(f"Không tìm thấy checkpoint {LAST_CKPT} để resume.")

    print(f"Đang tiếp tục huấn luyện từ checkpoint: {LAST_CKPT}")
    model = YOLO(LAST_CKPT)

    # Tiếp tục train từ Epoch 32 đến hết Epoch 50
    model.train(
        resume=True,
        workers=2,
        device=0
    )

    best_weights = os.path.join(PROJECT_DIR, "runs", "detect", "train_1class_yolov8s", "weights", "best.pt")
    if os.path.exists(best_weights):
        print(f"\nĐang đánh giá mô hình tốt nhất ({best_weights})...")
        best_model = YOLO(best_weights)
        with open(YAML_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        eval_split = "test" if "test" in cfg else "val"
        metrics = best_model.val(data=YAML_PATH, split=eval_split, imgsz=640, batch=8, workers=2)
        print(f"{eval_split.upper()} mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")

if __name__ == "__main__":
    resume_training()