# -*- coding: utf-8 -*-
# File: crop_bien_so.py
from ultralytics import YOLO
import cv2
import os

# ================== LOAD MODEL YOLO CỦA MÀY ==================
model = YOLO(r"D:/code/shimeji-main/kien_ai/runs/detect/train6/weights/best.pt")

# ================== THƯ MỤC LƯU BIỂN SỐ CẮT RA ==================
output_folder = "bien_so_da_cat"
os.makedirs(output_folder, exist_ok=True)

# ================== ẢNH ĐẦU VÀO (có thể 1 ảnh hoặc cả thư mục) ==================
img_path = r"D:\code\shimeji-main\kien_ai\test2.jpg"        # đổi thành tên ảnh của mày
# hoặc nếu muốn xử lý cả thư mục:
# img_path = "duong_dan_thu_muc_cua_may"

img = cv2.imread(img_path)
if img is None:
    print("Không đọc được ảnh! Kiểm tra đường dẫn.")
    exit()

results = model(img, conf=0.2)[0]   # giảm conf để không bỏ sót

count = 0
for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

    # Mở rộng tí cho đẹp (không bị cắt sát chữ)
    pad = 15
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img.shape[1], x2 + pad)
    y2 = min(img.shape[0], y2 + pad)

    # CẮT CHỈ MỖI BIỂN SỐ
    crop = img[y1:y2, x1:x2]

    # Lưu ra file (đánh số thứ tự hoặc dùng conf)
    count += 1
    save_name = os.path.join(output_folder, f"bien_so_{count}.jpg")
    cv2.imwrite(save_name, crop)
    print(f"Đã cắt và lưu: {save_name} (kích thước: {crop.shape[1]}x{crop.shape[0]})")

print(f"\nXONG! Đã cắt được {count} biển số → lưu vào thư mục: {output_folder}")