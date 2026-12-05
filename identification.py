import os
import glob
import shutil
import pandas as pd
from ultralytics import YOLO

# 1. Tự động tìm tất cả file .csv trong thư mục hiện tại và thư mục con
csv_files = glob.glob("**/*.csv", recursive=True)
if not csv_files:
    raise FileNotFoundError("Không tìm thấy file .csv nào trong thư mục dự án! Hãy kiểm tra lại.")

print("Các file CSV tìm thấy:", csv_files)

# Gộp tất cả file CSV tìm được (ví dụ train/_annotations.csv, test/_annotations.csv)
df_list = []
for f in csv_files:
    temp_df = pd.read_csv(f)
    # Lưu lại thư mục chứa file csv đó để tìm ảnh tương ứng
    temp_df['source_dir'] = os.path.dirname(f)
    df_list.append(temp_df)

df = pd.concat(df_list, ignore_index=True)

DATASET_DIR = "yolo_dataset"
CLASSES = ['P', 'W', 'R', 'S', 'I']
class_to_id = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}

# 2. Chuyển đổi sang định dạng YOLO
for split in ['train', 'test', 'valid']:
    os.makedirs(f"{DATASET_DIR}/images/{split}", exist_ok=True)
    os.makedirs(f"{DATASET_DIR}/labels/{split}", exist_ok=True)

for (split, filename, source_dir), group in df.groupby(['split', 'filename', 'source_dir']):
    target_split = split if split in ['train', 'test', 'valid'] else 'train'
    
    # Tìm ảnh ở cùng thư mục với file CSV hoặc trong thư mục 'images'
    possible_paths = [
        os.path.join(source_dir, filename),
        os.path.join("images", filename),
        filename
    ]
    src_img = next((p for p in possible_paths if os.path.exists(p)), None)
    
    if src_img:
        dst_img = os.path.join(DATASET_DIR, "images", target_split, filename)
        shutil.copy(src_img, dst_img)
    else:
        print(f"Cảnh báo: Không tìm thấy ảnh {filename}")
        continue

    txt_name = os.path.splitext(filename)[0] + ".txt"
    txt_path = os.path.join(DATASET_DIR, "labels", target_split, txt_name)
    
    with open(txt_path, "w") as f:
        for _, row in group.iterrows():
            if row['class'] not in class_to_id:
                continue
            cls_id = class_to_id[row['class']]
            img_w, img_h = row['width'], row['height']
            
            x_center = (row['x'] + row['w'] / 2.0) / img_w
            y_center = (row['y'] + row['h'] / 2.0) / img_h
            w_norm = row['w'] / img_w
            h_norm = row['h'] / img_h
            
            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

# Kiểm tra xem có ảnh trong train không, nếu không có thì dùng tạm test làm train
train_imgs = os.listdir(f"{DATASET_DIR}/images/train")
val_split = "valid" if os.listdir(f"{DATASET_DIR}/images/valid") else "test"
train_split = "train" if train_imgs else val_split

# 3. Tạo file data.yaml
yaml_content = f"""
path: {os.path.abspath(DATASET_DIR)}
train: images/{train_split}
val: images/{val_split}

names:
  0: P
  1: W
  2: R
  3: S
  4: I
"""
with open("data.yaml", "w") as f:
    f.write(yaml_content.strip())

# 4. Huấn luyện mô hình
model = YOLO("yolov8n.pt")
model.train(data="data.yaml", epochs=50, imgsz=512, batch=16)