import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-9)

def main():
    # Bước 1: Đo IoU lớn nhất giữa các biển báo thật trong cùng 1 ảnh (tập Val)
    label_dir = Path(r"yolo_dataset_1class/labels/val")
    gt_ious = []
    for txt_file in label_dir.glob("*.txt"):
        boxes = []
        for line in txt_file.read_text().splitlines():
            parts = list(map(float, line.strip().split()))
            if len(parts) == 5:
                _, xc, yc, w, h = parts
                boxes.append([xc - w/2, yc - h/2, xc + w/2, yc + h/2])
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                gt_ious.append(compute_iou(boxes[i], boxes[j]))

    max_gt_iou = max(gt_ious) if gt_ious else 0.0
    p99_gt_iou = np.percentile(gt_ious, 99) if gt_ious else 0.0
    print(f"[Thống kê Ground-Truth Val] Số cặp biển cùng ảnh: {len(gt_ious)}")
    print(f"  - 99% cặp biển thật có IoU <= {p99_gt_iou:.4f}")
    print(f"  - Cặp biển thật chồng lấn lớn nhất (Max GT IoU): {max_gt_iou:.4f}\n")

    # Bước 2: Quét hiệu năng theo ngưỡng IoU tại conf = 0.4204
    model = YOLO(r"runs/detect/train_1class_yolov8s/weights/best.pt")
    data_yaml = r"yolo_dataset_1class/data.yaml"

    print(f"{'NMS IoU':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'mAP@50':<10}")
    print("-" * 60)
    for iou_th in [0.35, 0.40, 0.45, 0.50, 0.60, 0.70]:
        m = model.val(data=data_yaml, split="val", conf=0.4204, iou=iou_th, workers=0, verbose=False)
        p, r = m.box.mp, m.box.mr
        f1 = 2 * p * r / (p + r + 1e-9)
        print(f"{iou_th:<10.2f} | {p*100:<9.2f}% | {r*100:<9.2f}% | {f1*100:<9.2f}% | {m.box.map50*100:<9.2f}%")

if __name__ == '__main__':
    main()