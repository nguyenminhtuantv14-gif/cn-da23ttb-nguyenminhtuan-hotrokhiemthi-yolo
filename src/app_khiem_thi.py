from ultralytics import YOLO
import cv2
import threading
import time
import os
import tempfile
from gtts import gTTS
import pygame

# ---------- Từ điển tên tiếng Việt ----------
TEN_VIET = {
    # Mô hình COCO
    "person": "người",
    "bicycle": "xe đạp",
    "motorcycle": "xe máy",
    "car": "ô tô",
    "bus": "xe buýt",
    "truck": "xe tải",
    "traffic light": "đèn giao thông",
    "stop sign": "biển dừng",
    "chair": "ghế",
    "bench": "ghế dài",
    "dining table": "bàn",
    "dog": "chó",
    "cat": "mèo",
    "backpack": "ba lô",
    "bottle": "chai",
    "cell phone": "điện thoại",
    # Mô hình tự huấn luyện
    "door": "cửa",
    "stairs": "cầu thang",
    "waste container": "thùng rác",
    "street light": "cột đèn",
    "traffic sign": "biển báo",
}

NGUONG_TIN_CAY = 0.5       # vật COCO
NGUONG_MODEL_RIENG = 0.4   # vật của mô hình tự train (thấp hơn để ít bỏ sót)
GIAN_CACH_DOC = 3
CHAY_MOI_N_KHUNG = 2       # mô hình riêng chạy mỗi 2 khung cho nhẹ máy
UU_TIEN = ["cầu thang", "ô tô", "xe buýt", "xe tải", "xe máy", "xe đạp", "cửa"]   # đứng trước đọc trước
TEN_CUA_SO = "Ung dung ho tro nguoi khiem thi"

# ---------- Giọng nói tiếng Việt bằng gTTS ----------
pygame.mixer.init()
dang_doc = False
bo_nho_am_thanh = {}

def doc(text):
    global dang_doc
    if dang_doc:
        return
    def _run():
        global dang_doc
        dang_doc = True
        try:
            if text not in bo_nho_am_thanh:
                tep = os.path.join(tempfile.gettempdir(), f"tts_{abs(hash(text))}.mp3")
                gTTS(text=text, lang="vi").save(tep)
                bo_nho_am_thanh[text] = tep
            pygame.mixer.music.load(bo_nho_am_thanh[text])
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
        except Exception as e:
            print("Lỗi giọng nói (kiểm tra mạng):", e)
        dang_doc = False
    threading.Thread(target=_run, daemon=True).start()

def vi_tri(x_giua, chieu_rong):
    ti_le = x_giua / chieu_rong
    if ti_le < 0.33:
        return "bên trái"
    elif ti_le > 0.66:
        return "bên phải"
    return "phía trước"

def do_uu_tien(cau):
    for i, ten in enumerate(UU_TIEN):
        if cau.startswith(ten):
            return i
    return len(UU_TIEN)

# ---------- Hai mô hình ----------
model_coco = YOLO("yolov8n.pt")        # người, xe, ghế...
model_rieng = YOLO("multi_best.pt")    # cửa, cầu thang, thùng rác, cột đèn, biển báo
TEN_MODEL_RIENG = set(model_rieng.names.values())
print("Các lớp của mô hình riêng:", model_rieng.names)

cap = cv2.VideoCapture(1)
lan_doc_cuoi = {}
dem_khung = 0
ket_qua_rieng = None
cv2.namedWindow(TEN_CUA_SO)

while True:
    ok, frame = cap.read()
    if not ok:
        print("Không đọc được webcam")
        break

    dem_khung += 1
    w = frame.shape[1]
    thong_bao = []

    # --- Mô hình COCO ---
    kq1 = model_coco(frame, imgsz=320, verbose=False)[0]
    hien_thi = kq1.plot()
    danh_sach = [(model_coco.names[int(b.cls[0])], float(b.conf[0]), b.xyxy[0].tolist())
                 for b in kq1.boxes]

    # --- Mô hình riêng (chạy thưa hơn) ---
    if dem_khung % CHAY_MOI_N_KHUNG == 0:
        ket_qua_rieng = model_rieng(frame, imgsz=320, verbose=False)[0]
    if ket_qua_rieng is not None:
        for b in ket_qua_rieng.boxes:
            ten = model_rieng.names[int(b.cls[0])]
            do_tin = float(b.conf[0])
            if ten in TEN_VIET and do_tin >= NGUONG_MODEL_RIENG:
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                cv2.rectangle(hien_thi, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(hien_thi, f"{ten} {do_tin:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                danh_sach.append((ten, do_tin, b.xyxy[0].tolist()))

    # --- Tạo câu thông báo (vật ưu tiên xét trước) ---
    danh_sach.sort(key=lambda d: do_uu_tien(TEN_VIET.get(d[0], "")))
    for ten, tin_cay, (x1, y1, x2, y2) in danh_sach:
        nguong = NGUONG_MODEL_RIENG if ten in TEN_MODEL_RIENG else NGUONG_TIN_CAY
        if ten not in TEN_VIET or tin_cay < nguong:
            continue
        huong = vi_tri((x1 + x2) / 2, w)
        if dang_doc or len(thong_bao) >= 2:
            break   # chưa đọc được thì không đánh dấu
        khoa = (ten, huong)
        if time.time() - lan_doc_cuoi.get(khoa, 0) > GIAN_CACH_DOC:
            thong_bao.append(f"{TEN_VIET[ten]} {huong}")
            lan_doc_cuoi[khoa] = time.time()

    if thong_bao and not dang_doc:
        cau = ", ".join(thong_bao)
        print("Đọc:", cau)
        doc(cau)

    cv2.imshow(TEN_CUA_SO, hien_thi)

    phim = cv2.waitKey(1) & 0xFF
    if phim in (ord("q"), ord("Q"), 27):
        break
    if cv2.getWindowProperty(TEN_CUA_SO, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()