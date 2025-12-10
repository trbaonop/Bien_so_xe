import os
import shutil
import random

# ==== PATH GỐC ====
IMAGE_DIR = "data_bienso/images"
LABEL_DIR = "data_bienso/labels"

# ==== PATH ĐÍCH ====
OUT_DIR = "output"
TRAIN_IMG = os.path.join(OUT_DIR, "train/images")
TRAIN_LB  = os.path.join(OUT_DIR, "train/labels")
VAL_IMG   = os.path.join(OUT_DIR, "val/images")
VAL_LB    = os.path.join(OUT_DIR, "val/labels")

for path in [TRAIN_IMG, TRAIN_LB, VAL_IMG, VAL_LB]:
    os.makedirs(path, exist_ok=True)

# Lấy danh sách ảnh
images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

random.shuffle(images)

train_size = int(len(images) * 0.7)
train_files = images[:train_size]
val_files   = images[train_size:]

def copy_files(file_list, dest_img, dest_label):
    for img_name in file_list:
        try:
            print("Đang copy:", img_name)

            img_path = os.path.join(IMAGE_DIR, img_name)

            # label tương ứng
            label_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = os.path.join(LABEL_DIR, label_name)

            # Copy ảnh
            shutil.copy(img_path, os.path.join(dest_img, img_name))

            # Copy label nếu có
            if os.path.exists(label_path):
                shutil.copy(label_path, os.path.join(dest_label, label_name))
            else:
                print("⚠️ Thiếu label:", label_name)

        except Exception as e:
            print("❌ Lỗi khi xử lý", img_name, ":", e)
            continue

copy_files(train_files, TRAIN_IMG, TRAIN_LB)
copy_files(val_files, VAL_IMG, VAL_LB)

print("🎉 Xong! Train:", len(train_files), " - Val:", len(val_files))
