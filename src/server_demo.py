from flask import Flask, request, jsonify, Response
from ultralytics import YOLO
from gtts import gTTS
import numpy as np
import cv2
import socket
import io
import os
import html
import sqlite3

TEN_VIET = {
    "person": "người", "bicycle": "xe đạp", "motorcycle": "xe máy",
    "car": "ô tô", "bus": "xe buýt", "truck": "xe tải",
    "traffic light": "đèn giao thông", "stop sign": "biển dừng",
    "chair": "ghế", "bench": "ghế dài", "dining table": "bàn",
    "dog": "chó", "cat": "mèo", "backpack": "ba lô",
    "bottle": "chai", "cell phone": "điện thoại",
    "laptop": "máy tính xách tay", "tv": "màn hình", "mouse": "chuột máy tính",
    "keyboard": "bàn phím", "cup": "cốc", "book": "sách",
    "door": "cửa", "stairs": "cầu thang", "waste container": "thùng rác",
    "street light": "cột đèn", "traffic sign": "biển báo",
}
NGUONG_TIN_CAY = 0.5
NGUONG_MODEL_RIENG = 0.4
UU_TIEN = ["cầu thang", "ô tô", "xe buýt", "xe tải", "xe máy", "xe đạp", "cửa"]

model_coco = YOLO("yolov8s.pt")   # máy chậm thì đổi lại "yolov8n.pt"
model_rieng = YOLO("multi_best.pt")
print("Các lớp của mô hình riêng:", model_rieng.names)

bo_nho_tts = {}   # lưu sẵn âm thanh các câu đã đọc

# ---------- Cơ sở dữ liệu SQLite (tạo bằng thiet_ke/tao_csdl.py) ----------
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thiet_ke", "khiem_thi.db")
HUONG_HOP_LE = ("bên trái", "phía trước", "bên phải")


def db_san_sang():
    return os.path.exists(DB_PATH)


def db_ket_noi():
    con = sqlite3.connect(DB_PATH, timeout=5)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def them_lop_moi():
    """Thêm các lớp đồ vật trong phòng vào danh mục để lịch sử ghi được."""
    con = db_ket_noi()
    for ten in ("laptop", "tv", "mouse", "keyboard", "cup", "book"):
        con.execute("INSERT OR IGNORE INTO DanhMucVatThe (ma_mo_hinh, ten_anh, ten_viet) VALUES (1, ?, ?)",
                    (ten, TEN_VIET[ten]))
    con.commit()
    con.close()


if db_san_sang():
    them_lop_moi()
    print("CSDL lịch sử:", DB_PATH)
else:
    print("CẢNH BÁO: chưa có", DB_PATH, "- chạy 'python thiet_ke\\tao_csdl.py' để bật ghi lịch sử")


def vi_tri(x_giua, w):
    t = x_giua / w
    if t < 0.33:
        return "bên trái"
    if t > 0.66:
        return "bên phải"
    return "phía trước"


def ip_may():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "IP_CUA_LAPTOP"
    finally:
        s.close()


PAGE = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hỗ trợ người khiếm thị</title>
<style>
body{margin:0;font-family:sans-serif;background:#111;color:#fff;text-align:center}
video{width:100%;max-height:55vh;background:#000}
button{font-size:22px;padding:16px 26px;margin:10px;border-radius:12px;border:0}
#log{font-size:20px;padding:8px}
#gv,#kt{font-size:14px;color:#aaa;padding:2px}
</style></head><body>
<video id="v" autoplay playsinline muted></video>
<div><button id="btn">Bắt đầu</button><button id="thu">Thử giọng</button></div>
<div id="gv"></div>
<div id="log">Chưa bắt đầu</div>
<div id="kt"></div>
<canvas id="c" style="display:none"></canvas>
<script>
const v = document.getElementById('v');
const c = document.getElementById('c');
const log = document.getElementById('log');
const gv = document.getElementById('gv');
const kt = document.getElementById('kt');
const au = new Audio();
const SILENT = 'data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=';
let chay = false, dangGui = false, dangNoi = false;
let phien = null;   // mã phiên sử dụng trong CSDL
const lanCuoi = {};
let khungTruoc = new Set();
let henGio = null;
const GIAN_CACH = 3000;

function timGiong() {
  const ds = window.speechSynthesis ? speechSynthesis.getVoices() : [];
  return ds.find(x => x.lang && x.lang.toLowerCase().replace('_', '-').startsWith('vi'));
}
function capNhatGiong() {
  const g = timGiong();
  gv.textContent = g ? ('Giọng tiếng Việt của điện thoại: ' + g.name)
                     : 'Điện thoại chưa có giọng Việt, dùng giọng từ laptop';
}
if (window.speechSynthesis) { speechSynthesis.onvoiceschanged = capNhatGiong; }
capNhatGiong();

function noi(text) {
  dangNoi = true;
  clearTimeout(henGio);
  const xong = () => { dangNoi = false; hoiPhuc(); };
  const g = timGiong();
  if (g) {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'vi-VN';
    u.voice = g;
    u.onend = xong;
    u.onerror = xong;
    henGio = setTimeout(xong, 4000);
    speechSynthesis.speak(u);
  } else {
    au.onended = xong;
    au.onerror = xong;
    au.src = '/tts?text=' + encodeURIComponent(text);
    au.play().catch(() => xong());
    henGio = setTimeout(xong, 6000);
  }
}

async function vong() {
  if (!chay) { vongChay = false; return; }
  if (!dangGui && v.videoWidth) {
    dangGui = true;
    try {
      const w = 480, h = Math.round(v.videoHeight * w / v.videoWidth);
      c.width = w; c.height = h;
      c.getContext('2d').drawImage(v, 0, 0, w, h);
      const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.7));
      const t0 = performance.now();
      const res = await fetch('/detect', { method: 'POST', body: blob });
      const data = await res.json();
      if (!chay) { dangGui = false; vongChay = false; if (chay) { vongChay = true; vong(); } return; }
      const ms = Math.round(performance.now() - t0);
      const now = Date.now();
      const cau = [];
      const ghi = [];
      const truoc = khungTruoc;
      khungTruoc = new Set(data.vat.map(d => d.ten + '|' + d.huong));
      for (const d of data.vat) {
        if (dangNoi) break;
        if (cau.length >= 2) break;   // vật chưa được đọc thì không đánh dấu
        const k = d.ten + '|' + d.huong;
        // phải thấy ở 2 khung liên tiếp (trừ cầu thang) để bớt báo nhầm
        if (d.ten_anh !== 'stairs' && !truoc.has(k)) continue;
        if (now - (lanCuoi[k] || 0) > GIAN_CACH) {
          cau.push(d.ten + ' ' + d.huong);
          ghi.push({ ten_anh: d.ten_anh, huong: d.huong, conf: d.conf });
          lanCuoi[k] = now;
        }
      }
      if (cau.length) {
        const t = cau.join(', ');
        log.textContent = 'Đọc: ' + t + ' (' + ms + ' ms)';
        ghiLichSu(ghi);
        noi(t);
      } else {
        log.textContent = 'Đang quan sát... (' + data.vat.length + ' vật, ' + ms + ' ms)';
      }
    } catch (e) {
      log.textContent = 'Lỗi: ' + e;
    }
    dangGui = false;
  }
  setTimeout(vong, 100);
}

// mở khóa âm thanh: phải làm ngay lúc người dùng bấm nút
function moKhoaAmThanh() {
  au.src = SILENT;
  au.play().catch(() => {});
  if (window.speechSynthesis) {
    const u = new SpeechSynthesisUtterance(' ');
    u.volume = 0;
    speechSynthesis.speak(u);
  }
}

document.getElementById('thu').onclick = () => {
  moKhoaAmThanh();
  noi('Xin chào, đây là thử giọng nói');
};

let stream = null;
let vongChay = false;
let lastT = -1, lastMove = Date.now();

// iPhone thường làm đứng camera khi phát âm thanh, nên phải bật lại camera
async function batCamera() {
  try {
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    if (!chay) { stream.getTracks().forEach(t => t.stop()); return; }
    v.srcObject = stream;
    stream.getVideoTracks()[0].onended = () => { if (chay) setTimeout(batCamera, 300); };
    await v.play();
    kt.textContent = 'Camera đang chạy';
    lastMove = Date.now();
  } catch (e) {
    kt.textContent = 'Lỗi camera: ' + e;
    log.textContent = 'Không mở được camera: ' + e;
  }
}

function hoiPhuc() {
  if (!chay) return;
  const tr = stream ? stream.getVideoTracks()[0] : null;
  if (!tr || tr.readyState !== 'live') { batCamera(); return; }
  if (v.paused) v.play().catch(() => batCamera());
}

v.onpause = () => { if (chay) v.play().catch(() => {}); };

// canh gác: nếu hình đứng yên hơn 2,5 giây thì bật lại camera
setInterval(() => {
  if (!chay) return;
  if (v.currentTime !== lastT) { lastT = v.currentTime; lastMove = Date.now(); return; }
  if (Date.now() - lastMove > 2500) { lastMove = Date.now(); batCamera(); }
}, 1000);

function ghiLichSu(ds) {
  if (phien === null) return;
  fetch('/ghi_lich_su', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ phien: phien, vat: ds })
  }).catch(() => {});
}

window.addEventListener('pagehide', () => {
  if (phien !== null) navigator.sendBeacon('/phien/ket_thuc', JSON.stringify({ phien: phien }));
});

function dung() {
  chay = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  v.srcObject = null;
  if (phien !== null) navigator.sendBeacon('/phien/ket_thuc', JSON.stringify({ phien: phien }));
  phien = null;
  document.getElementById('btn').textContent = 'Bắt đầu';
  log.textContent = 'Đã dừng';
  noi('Đã dừng');
}

document.getElementById('btn').onclick = async () => {
  moKhoaAmThanh();
  if (chay) { dung(); return; }
  document.getElementById('btn').textContent = 'Dừng';
  noi('Đã bắt đầu');
  chay = true;
  if (phien === null) {
    try {
      const r = await fetch('/phien/bat_dau', { method: 'POST' });
      const j = await r.json();
      phien = j.phien;
    } catch (e) {}
  }
  await batCamera();
  if (!vongChay) { vongChay = true; vong(); }
};
</script></body></html>"""

app = Flask(__name__)


@app.route("/")
def trang_chu():
    return PAGE


@app.route("/tts")
def tts():
    text = request.args.get("text", "").strip()
    if not text:
        return Response(b"", mimetype="audio/mpeg")
    if text not in bo_nho_tts:
        buf = io.BytesIO()
        gTTS(text=text, lang="vi").write_to_fp(buf)
        bo_nho_tts[text] = buf.getvalue()
    return Response(bo_nho_tts[text], mimetype="audio/mpeg")


@app.route("/detect", methods=["POST"])
def detect():
    arr = np.frombuffer(request.get_data(), np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(vat=[])
    w = frame.shape[1]
    ket = []
    for model, nguong in ((model_coco, NGUONG_TIN_CAY), (model_rieng, NGUONG_MODEL_RIENG)):
        r = model(frame, imgsz=480, verbose=False)[0]
        for b in r.boxes:
            ten = model.names[int(b.cls[0])]
            conf = float(b.conf[0])
            if model is model_rieng and ten != "stairs":
                nguong_lop = 0.6
            else:
                nguong_lop = nguong
            if ten in TEN_VIET and conf >= nguong_lop:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                ket.append({"ten": TEN_VIET[ten], "ten_anh": ten, "huong": vi_tri((x1 + x2) / 2, w), "conf": round(conf, 2)})
    ket.sort(key=lambda d: UU_TIEN.index(d["ten"]) if d["ten"] in UU_TIEN else len(UU_TIEN))
    if ket:
        print("Phát hiện:", ket)
    return jsonify(vat=ket)


@app.route("/phien/bat_dau", methods=["POST"])
def phien_bat_dau():
    if not db_san_sang():
        return jsonify(phien=None)
    ua = request.headers.get("User-Agent", "")
    thiet_bi = "iPhone" if "iPhone" in ua else ("Android" if "Android" in ua else "Máy tính")
    con = db_ket_noi()
    try:
        cur = con.execute(
            "INSERT INTO PhienSuDung (thoi_gian_bat_dau, thiet_bi) VALUES (datetime('now','localtime'), ?)",
            (thiet_bi,))
        con.commit()
        return jsonify(phien=cur.lastrowid)
    finally:
        con.close()


@app.route("/phien/ket_thuc", methods=["POST"])
def phien_ket_thuc():
    if not db_san_sang():
        return jsonify(ok=False)
    data = request.get_json(force=True, silent=True) or {}
    con = db_ket_noi()
    try:
        con.execute(
            "UPDATE PhienSuDung SET thoi_gian_ket_thuc = datetime('now','localtime') "
            "WHERE ma_phien = ? AND thoi_gian_ket_thuc IS NULL", (data.get("phien"),))
        con.commit()
        return jsonify(ok=True)
    finally:
        con.close()


@app.route("/ghi_lich_su", methods=["POST"])
def ghi_lich_su():
    if not db_san_sang():
        return jsonify(ghi=0)
    data = request.get_json(force=True, silent=True) or {}
    phien = data.get("phien")
    if phien is None:
        return jsonify(ghi=0)
    con = db_ket_noi()
    so_dong = 0
    try:
        for v in data.get("vat", []):
            huong = v.get("huong")
            try:
                conf = float(v.get("conf"))
            except (TypeError, ValueError):
                continue
            if huong not in HUONG_HOP_LE or not 0 <= conf <= 1:
                continue
            hang = con.execute("SELECT ma_vat_the FROM DanhMucVatThe WHERE ten_anh = ?",
                               (v.get("ten_anh"),)).fetchone()
            if hang is None:
                continue
            con.execute(
                "INSERT INTO LichSuNhanDien (ma_phien, ma_vat_the, thoi_gian, huong, do_tin_cay, da_doc) "
                "VALUES (?, ?, datetime('now','localtime'), ?, ?, 1)",
                (phien, hang[0], huong, conf))
            so_dong += 1
        con.commit()
        return jsonify(ghi=so_dong)
    except sqlite3.IntegrityError:
        return jsonify(ghi=0)
    finally:
        con.close()


@app.route("/thong_ke")
def thong_ke():
    if not db_san_sang():
        return "Chưa có cơ sở dữ liệu. Hãy chạy: python thiet_ke\\tao_csdl.py"
    con = db_ket_noi()
    try:
        so_phien = con.execute("SELECT COUNT(*) FROM PhienSuDung").fetchone()[0]
        so_ban_ghi = con.execute("SELECT COUNT(*) FROM LichSuNhanDien").fetchone()[0]
        top = con.execute(
            "SELECT d.ten_viet, COUNT(*), ROUND(AVG(l.do_tin_cay), 2) FROM LichSuNhanDien l "
            "JOIN DanhMucVatThe d ON d.ma_vat_the = l.ma_vat_the "
            "GROUP BY d.ma_vat_the ORDER BY COUNT(*) DESC").fetchall()
        gan_day = con.execute(
            "SELECT l.thoi_gian, d.ten_viet, l.huong, l.do_tin_cay FROM LichSuNhanDien l "
            "JOIN DanhMucVatThe d ON d.ma_vat_the = l.ma_vat_the "
            "ORDER BY l.ma_lich_su DESC LIMIT 20").fetchall()
    finally:
        con.close()

    def bang(tieu_de, hang):
        dong = "".join("<tr>" + "".join(f"<td>{html.escape(str(o))}</td>" for o in h) + "</tr>" for h in hang)
        dau = "".join(f"<th>{t}</th>" for t in tieu_de)
        return f"<table><tr>{dau}</tr>{dong}</table>"

    return (
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Thống kê nhận diện</title>"
        "<style>body{font-family:sans-serif;margin:20px}table{border-collapse:collapse;margin:10px 0}"
        "td,th{border:1px solid #888;padding:6px 12px;text-align:left}</style></head><body>"
        "<h2>Thống kê nhận diện</h2>"
        f"<p>Số phiên sử dụng: <b>{so_phien}</b> | Số lần đã đọc cảnh báo: <b>{so_ban_ghi}</b></p>"
        "<h3>Vật thể được báo nhiều nhất</h3>"
        + bang(["Vật thể", "Số lần", "Độ tin cậy trung bình"], top)
        + "<h3>20 lần gần nhất</h3>"
        + bang(["Thời gian", "Vật thể", "Hướng", "Độ tin cậy"], gan_day)
        + "</body></html>"
    )


if __name__ == "__main__":
    print(f"\n>>> Trên iPhone (Safari) mở: https://{ip_may()}:5000\n")
    app.run(host="0.0.0.0", port=5000, ssl_context="adhoc")