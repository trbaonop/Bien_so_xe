# -*- coding: utf-8 -*-
from ultralytics import YOLO
import cv2
import easyocr
import numpy as np

# ================== 1. LOAD YOLO CỦA MÀY ==================
model = YOLO(r"D:/code/shimeji-main/kien_ai/runs/detect/train6/weights/best.pt")

# ================== 2. LOAD EASYOCR (tiếng Anh + tiếng Việt) ==================
reader = easyocr.Reader(['en', 'vi'], gpu=False)  # thêm 'vi' để nó hiểu font VN tốt hơn

# ================== 3. ĐỌC ẢNH ==================
img_path = r"D:\code\shimeji-main\kien_ai\test1.jpg"        # đổi tên ảnh của mày ở đây
img = cv2.imread(img_path)
orig = img.copy()

# ================== 4. YOLO DETECT ==================
results = model(img_path, conf=0.2)[0]   # giảm conf xuống để bắt hết box

best_text = ""
best_conf = 0
best_box = None

print(f"Tìm thấy {len(results.boxes)} vùng biển số...")

for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
    conf = box.conf.item()

    # Mở rộng box tí cho chắc
    pad = 12
    x1 = max(0, x1-pad);    y1 = max(0, y1-pad)
    x2 = min(img.shape[1], x2+pad); y2 = min(img.shape[0], y2+pad)

    crop = img[y1:y2, x1:x2]

    # ================== TIỀN XỬ LÝ SIÊU MẠNH CHO EASYOCR ==================
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)                    
    gray = cv2.convertScaleAbs(gray, alpha=2.5, beta=30)
    # Làm nét + khử nhiễu
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    # Threshold mạnh
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    # Nếu nền trắng chữ đen → đảo lại cho EasyOCR thích
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)
    # Phóng to 3 lần
    binary = cv2.resize(binary, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    # ================== EASYOCR ĐỌC ==================
    result = reader.readtext(binary, detail=0, paragraph=False)
    text = ''.join(result).upper().replace(' ', '').replace('O', '0').replace('I', '1').replace('Đ', 'D')

    print(f"   → EasyOCR đọc: '{text}' (conf YOLO: {conf:.3f})")

    # Chỉ lấy biển hợp lệ: có chữ + số, dài từ 6 trở lên
    if len(text) >= 6 and any(c.isdigit() for c in text) and any(c.isalpha() for c in text):
        score = len(text) * conf
        if score > best_conf:
            best_conf = score
            best_text = text
            best_box = (x1, y1, x2, y2)

# ================== KẾT QUẢ CUỐI CÙNG ==================
if best_box:
    x1, y1, x2, y2 = best_box
    cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(orig, best_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
    print(f"\nBIỂN SỐ CHÍNH XÁC: {best_text}")
else:
    print("\nKhông tìm thấy biển số nào hợp lệ!")

# Lưu ảnh kết quả
cv2.imwrite("RESULT_EASYOCR2.jpg", orig)
cv2.imshow("KET QUA - EASYOCR + YOLO2", orig)
cv2.waitKey(0)
cv2.destroyAllWindows()