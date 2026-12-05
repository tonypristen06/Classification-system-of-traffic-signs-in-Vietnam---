import numpy as np
from ultralytics import YOLO

def main():
    # 1. Nạp trọng số YOLOv8s 1-class đã huấn luyện
    model = YOLO(r"runs/detect/train_1class_yolov8s/weights/best.pt")
    data_yaml = r"yolo_dataset_1class/data.yaml"

    # 2. Chạy đánh giá chuẩn trên tập Validation (workers=0 để tránh lỗi spawn trên Windows)
    metrics = model.val(data=data_yaml, split="val", iou=0.45, workers=0, verbose=False)

    # 3. Tự động tìm đúng đường cong F1-Confidence, Precision-Confidence và Recall-Confidence
    conf_grid = f1_curve = prec_curve = rec_curve = None
    for x_vals, y_vals, x_name, y_name in metrics.box.curves_results:
        y_lower = y_name.lower()
        if "f1" in y_lower:
            conf_grid = np.asarray(x_vals)
            f1_curve = np.asarray(y_vals[0])
        elif "precision" in y_lower:
            prec_curve = np.asarray(y_vals[0])
        elif "recall" in y_lower:
            rec_curve = np.asarray(y_vals[0])

    # Dự phòng theo thứ tự chuẩn của Ultralytics 8.4 nếu tên trục thay đổi
    if f1_curve is None:
        conf_grid = np.asarray(metrics.box.curves_results[1][0])
        f1_curve = np.asarray(metrics.box.curves_results[1][1][0])
        prec_curve = np.asarray(metrics.box.curves_results[2][1][0])
        rec_curve = np.asarray(metrics.box.curves_results[3][1][0])

    # 4. Tìm chỉ số đạt F1 lớn nhất
    best_idx = int(np.argmax(f1_curve))
    best_conf = float(conf_grid[best_idx])
    best_f1 = float(f1_curve[best_idx])
    best_p = float(prec_curve[best_idx])
    best_r = float(rec_curve[best_idx])

    print("=" * 60)
    print("NGƯỠNG CONFIDENCE TỐI ƯU CHÍNH XÁC (TẬP VALIDATION):")
    print(f"  - Best Confidence Threshold : {best_conf:.4f}")
    print(f"  - Max F1-Score            : {best_f1*100:.2f}%")
    print(f"  - Precision tại đỉnh      : {best_p*100:.2f}%")
    print(f"  - Recall tại đỉnh         : {best_r*100:.2f}%")
    print("=" * 60)

if __name__ == '__main__':
    main()