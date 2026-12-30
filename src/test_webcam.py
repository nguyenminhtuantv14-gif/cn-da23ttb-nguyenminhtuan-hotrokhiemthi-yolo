from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")   # lần đầu sẽ tự tải model nhỏ nhất (cần có mạng)
cap = cv2.VideoCapture(0)    # 0 = webcam laptop

TEN_CUA_SO = "Demo"
cv2.namedWindow(TEN_CUA_SO)  # tạo cửa sổ trước để kiểm tra nút X

while True:
    ok, frame = cap.read()
    if not ok:
        print("Không đọc được webcam")
        break

    results = model(frame, imgsz=320, verbose=False)  # imgsz nhỏ để chạy nhanh
    cv2.imshow(TEN_CUA_SO, results[0].plot())

    phim = cv2.waitKey(1) & 0xFF
    if phim in (ord("q"), ord("Q"), 27):              # Q hoặc ESC để thoát
        break
    if cv2.getWindowProperty(TEN_CUA_SO, cv2.WND_PROP_VISIBLE) < 1:  # bấm nút X
        break

cap.release()
cv2.destroyAllWindows()