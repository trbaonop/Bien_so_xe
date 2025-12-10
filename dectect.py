from ultralytics import YOLO

# Load model đã train
model = YOLO(r"runs/detect/train6/weights/best.pt")

# Đường dẫn ảnh cần test
img_path = r"D:\code\shimeji-main\kien_ai\test1.jpg"

# Chạy detect
results = model.predict(source=img_path, save=True)

print("Done! Ảnh kết quả lưu trong thư mục 'runs/detect/predict' ")
