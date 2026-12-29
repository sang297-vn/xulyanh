# Giao dien web nhan dien hoa va goi y luong nuoc tuoi (ban 2, 15 loai)
# Chay: .venv_webcam/bin/streamlit run web.py
# (web_v1.py la ban cu, chi co 5 loai lan)

import base64
import io
import json
import os
import threading
from html import escape

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

st.set_page_config(page_title="Nhận diện hoa", layout="wide")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from nhan_dien import NhanDien
from tuoi_nuoc import TUOI, goi_y_tuoi
from webcam import ve

XANH, CAM, XAM = "#2f8f4e", "#c25a0a", "#5f6875"
thong_tin = json.load(open("models/thong_tin_v2.json"))
nguon_anh = json.load(open("anh_mau/nguon.json", encoding="utf-8"))
quet_camera = components.declare_component("quet_camera", path=os.path.abspath("camera_web"))


@st.cache_resource(show_spinner="Đang nạp mô hình, lần đầu mất vài giây...")
def nap_model():
    return NhanDien(), threading.Lock()


def nhan_dien(anh, lien_tuc=False):
    """Model dung chung cho moi nguoi xem, nen khoa lai va giu bo nho khung hinh truoc theo tung nguoi."""
    model, khoa = nap_model()
    with khoa:
        model.truoc = st.session_state.get("truoc", []) if lien_tuc else []
        model.co_do = model.CO_QUET if lien_tuc else 960      # quet camera can nhanh, anh tai len can ky
        kq = model(anh, lien_tuc=lien_tuc)
        if lien_tuc:
            st.session_state["truoc"] = model.truoc
    return kq


def the_ket_qua(kq, chau):
    """Cac the ket qua: moi loai hoa mot the; khong co hoa thi ghi ro "Khong phai hoa"."""
    ra, da_co = "", set()
    for o in sorted(kq, key=lambda o: -o["diem"]):
        if o["loai"] != "hoa" or o["ten"] in da_co:
            continue
        da_co.add(o["ten"])
        viet, nuoc, cach = goi_y_tuoi(o["ten"], chau)
        ra += f"""<div class="the"><span class="nhan" style="background:{XANH}">Chắc {o['diem'] * 100:.0f}%</span>
<div class="ten" style="font-style:normal">{viet}</div><div class="viet"><i>{o['ten']}</i></div>
<div class="nuoc">{'<b>' + nuoc + '</b><br>' if nuoc else ''}{cach}</div>
<div style="margin-top:10px"><a href="{TUOI[o['ten']][4]}" target="_blank">Nguồn cách tưới</a></div></div>"""
    if ra:
        return ra

    doan = [o for o in kq if o["loai"] == "chua_chac"]
    if doan:
        viet = TUOI[max(doan, key=lambda o: o["diem"])["ten"]][0]
        return (f'<div class="the"><span class="nhan" style="background:{CAM}">Chưa chắc chắn</span>'
                f'<div class="khong-hoa">Có thể là {viet.lower()}</div>'
                f'<div class="viet">Đưa hoa lại gần hoặc chụp rõ hơn để có kết quả chắc chắn.</div></div>')
    if any(o["loai"] == "hoa_la" for o in kq):
        return (f'<div class="the"><span class="nhan" style="background:{CAM}">Hoa lạ</span>'
                f'<div class="khong-hoa">Hoa chưa có trong dữ liệu</div>'
                f'<div class="viet">Đây là hoa, nhưng không thuộc {len(TUOI)} loài đã học.</div></div>')
    vat = list(dict.fromkeys(o["ten"] for o in sorted(kq, key=lambda o: -o["diem"])))
    return (f'<div class="the"><span class="nhan" style="background:{XAM}">Không có hoa</span>'
            f'<div class="khong-hoa">Không phải hoa</div><div class="viet">'
            + ("Thấy: " + escape(", ".join(vat)) if vat else "Không nhận ra vật nào trong ảnh.") + '</div></div>')


def cho_trinh_duyet(kq, chau, hien_vat):
    """Doi ket qua sang dang de camera_web/index.html ve len video"""
    ra = []
    for o in sorted(kq, key=lambda o: ["vat", "hoa_la", "chua_chac", "hoa"].index(o["loai"])):
        if o["loai"] == "vat":
            if not hien_vat:
                continue
            mau, dong = XAM, [f"Không phải hoa ({o['ten']})"]
        elif o["loai"] == "hoa_la":
            mau, dong = CAM, [o["ten"]]
        elif o["loai"] == "chua_chac":
            mau, dong = CAM, ["Có thể là " + TUOI[o["ten"]][0].lower()]
        else:
            viet, nuoc, cach = goi_y_tuoi(o["ten"], chau)
            mau, dong = XANH, [s for s in (f"{viet}  {o['diem'] * 100:.0f}%", nuoc, cach) if s]
        ra.append({"khung": [float(v) for v in o["khung"]], "mau": mau, "dong": dong, "dam": o["loai"] == "hoa"})
    return ra


@st.cache_data
def anh_mau(name):
    with open("anh_mau/" + name + ".jpg", "rb") as f:
        return base64.b64encode(f.read()).decode()


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, p, h1, h2, h3, label, button { font-family: 'Inter', sans-serif !important; }
.stApp { background: #f4f6fb; }
.block-container { padding-top: 1.5rem; max-width: 1180px; }
header[data-testid="stHeader"] { background: transparent; }

.header { background: #111827; color: white; border-radius: 20px; padding: 32px 36px;
          display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; }
.header h1 { color: white; font-size: 34px; font-weight: 800; margin: 0; padding: 0; line-height: 1.15; }
.header .sub { color: #9ca3af; margin-top: 8px; font-size: 15px; }
.header .nhom { text-align: right; color: #d1d5db; font-size: 13.5px; line-height: 1.7; }
.header .nhom b { color: white; }
.vach { display: flex; height: 6px; border-radius: 99px; overflow: hidden; margin-top: 14px; width: 220px; }
.vach span { flex: 1; }

.so-lieu { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 18px 0 8px 0; }
.o { background: white; border-radius: 16px; padding: 18px 22px; border: 1px solid #e5e7eb; }
.o .so { font-size: 28px; font-weight: 800; }
.o .chu { color: #6b7280; font-size: 13.5px; }

.the { background: white; border-radius: 18px; padding: 24px 26px; border: 1px solid #e5e7eb; }
.nhan { display: inline-block; padding: 4px 12px; border-radius: 99px; font-size: 12.5px;
        font-weight: 600; color: white; }
.ten { font-size: 30px; font-weight: 800; font-style: italic; color: #111827; margin: 10px 0 2px 0; }
.viet { color: #6b7280; font-size: 15px; }
.phan-tram { font-size: 46px; font-weight: 800; margin-top: 14px; }
.dong { margin: 12px 0; }
.dong .tren { display: flex; justify-content: space-between; font-size: 14px; color: #374151; margin-bottom: 5px; }
.thanh { height: 10px; background: #f1f3f5; border-radius: 99px; overflow: hidden; }
.thanh div { height: 100%; border-radius: 99px; }

.loai { background: white; border-radius: 16px; overflow: hidden; border: 1px solid #e5e7eb; }
.loai img { width: 100%; height: 150px; object-fit: cover; display: block; }
.loai .nd { padding: 12px 14px 14px 14px; border-top: 4px solid; }
.loai .nd i { font-weight: 600; color: #111827; font-size: 14px; }
.loai .nd span { display: block; color: #6b7280; font-size: 13px; margin-top: 2px; }

[data-testid="stFileUploaderDropzone"] { background: white; border: 2px dashed #cbd5e1; border-radius: 16px; padding: 26px; }
[data-testid="stImage"] img { border-radius: 16px; }
/* co dinh mau chu, de web khong bi mo khi trinh duyet dang o che do toi (dark mode) */
.stApp { color: #111827; }
h1, h2, h3, h4 { color: #111827 !important; }
.header h1 { color: white !important; }
h3 { font-weight: 700 !important; }
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] svg { color: #4b5563 !important; }
[data-testid="stFileUploaderDropzone"] button { background: white !important; border: 1px solid #d1d5db !important; }
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * { color: #111827 !important; }
[data-testid="stFileUploaderFile"] div, [data-testid="stFileUploaderFile"] small,
[data-testid="stFileUploaderFile"] svg { color: #374151 !important; }
[data-testid="stFileUploaderDeleteBtn"] button svg { color: #374151 !important; }
[data-testid="stAlert"] p { color: inherit; }
button[role="tab"], button[role="tab"] * { color: #4b5563 !important; font-weight: 600; }
button[role="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] * { color: #7048e8 !important; }
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img { border-radius: 16px; }
[data-testid="stCameraInput"] > div { background: #eef0f4 !important; border-radius: 16px; }
[data-testid="stCameraInput"] > div p, [data-testid="stCameraInput"] > div span { color: #374151 !important; }
[data-testid="stCameraInput"] button { background: #111827 !important; }
[data-testid="stCameraInput"] button, [data-testid="stCameraInput"] button * { color: white !important; }
[data-testid="stWidgetLabel"] p, .stCheckbox p, [data-testid="stToggle"] p { color: #374151 !important; }
[data-testid="stCaptionContainer"] p { color: #6b7280 !important; }
.the + .the { margin-top: 14px; }
.nuoc { background: #e7f5ff; color: #0b4a75; border-radius: 12px; padding: 12px 14px; margin-top: 14px; font-size: 15px; line-height: 1.5; }
.nuoc b { font-size: 17px; }
.the a { color: #5f3dc4; font-size: 13px; }
.khong-hoa { font-size: 24px; font-weight: 800; color: #111827; margin-top: 10px; }
.loai { height: 100%; }
.loai .nd .tuoi { color: #0b4a75; }
.loai .nd small { display: block; color: #9ca3af; font-size: 11px; margin-top: 6px; }
.luoi { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px; }
.footer { text-align: center; color: #9ca3af; font-size: 13px; margin: 30px 0 10px 0; }
</style>
""", unsafe_allow_html=True)

# ---------------- Phan dau trang ----------------
st.markdown("""
<div class="header">
  <div>
    <h1>Nhận diện hoa<br>và gợi ý tưới nước</h1>
    <div class="sub">Bài tập lớn môn Xử lý ảnh · Đại học Bách khoa Hà Nội</div>
    <div class="vach"><span style="background:#d63384"></span><span style="background:#f76707"></span><span style="background:#7048e8"></span><span style="background:#f59f00"></span><span style="background:#2f9e44"></span></div>
  </div>
  <div class="nhom">
    <b>Vũ Ngọc Sáng</b> · 20237173<br>
    <b>Trịnh Đức Minh</b> · 20237162<br>
    <b>Nguyễn Chí Tường</b> · 20237182<br>
    GVHD: PGS.TS. Mạc Thị Thoa
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="so-lieu">
  <div class="o"><div class="so" style="color:#7048e8">{len(TUOI)}</div><div class="chu">loài hoa nhận diện được</div></div>
  <div class="o"><div class="so" style="color:#2f9e44">{thong_tin['phan_loai_dung'] * 100:.1f}%</div><div class="chu">phân loại đúng trên tập test, khi đã cắt sẵn vùng hoa</div></div>
  <div class="o"><div class="so" style="color:#d9480f">{thong_tin['he_thong_dung'] * 100:.1f}%</div><div class="chu">cả hệ thống tự tìm hoa và gọi đúng tên</div></div>
</div>
""", unsafe_allow_html=True)

chau = st.slider("Đường kính chậu (cm), để tính lượng nước", 10, 50, 20, 2)
tab1, tab2 = st.tabs(["Quét camera", "Tải ảnh lên"])


# ---------------- Quet camera lien tuc ----------------
# fragment: moi khung hinh chi chay lai phan nay, khong tai lai ca trang
@st.fragment
def phan_camera(chau):
    col1, col2 = st.columns([2, 1], gap="large")
    khung = st.session_state.get("camera")
    if khung and khung["id"] != st.session_state.get("id_cu"):
        st.session_state["id_cu"] = khung["id"]
        if khung["anh"]:
            anh = cv2.imdecode(np.frombuffer(base64.b64decode(khung["anh"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
            st.session_state["kq"] = nhan_dien(anh, lien_tuc=True)
            st.session_state["co"] = anh.shape[:2]
        else:                                   # nguoi dung tat camera
            st.session_state["kq"], st.session_state["truoc"] = None, []
    kq = st.session_state.get("kq")
    with col1:
        hien_vat = st.toggle("Khoanh cả những vật không phải hoa", value=True)
        gui = None
        if kq is not None:
            cao, rong = st.session_state["co"]
            gui = {"id": khung["id"], "cao": cao, "rong": rong, "vat": cho_trinh_duyet(kq, chau, hien_vat),
                   "bao": "" if any(o["loai"] != "vat" for o in kq) else "Không phải hoa"}
        quet_camera(ket_qua=gui, key="camera", default=None)
    with col2:
        st.subheader("Kết quả")
        st.markdown(the_ket_qua(kq, chau) if kq is not None else
                    '<div class="the" style="color:#6b7280">Bấm Bật camera và cho phép trình duyệt dùng camera. '
                    'Web quét liên tục, thấy hoa sẽ hiện tên và lượng nước cần tưới.</div>', unsafe_allow_html=True)


with tab1:
    phan_camera(chau)

# ---------------- Tai anh len ----------------
with tab2:
    col1, col2 = st.columns([2, 1], gap="large")
    with col1:
        tep = st.file_uploader("Chọn ảnh", label_visibility="collapsed",
                               type=["jpg", "jpeg", "png", "bmp", "jfif", "webp"])
    kq = loi = None
    if tep is not None:
        try:
            # xoay dung chieu theo thong tin anh dien thoai, thu nho anh qua lon
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(tep.getvalue()))).convert("RGB")
            im.thumbnail((1600, 1600))
            anh = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
            kq = nhan_dien(anh)
        except (OSError, Image.DecompressionBombError):
            loi = "Không đọc được ảnh này. Hãy thử ảnh JPG hoặc PNG khác."
    with col1:
        if loi:
            st.error(loi)
        elif kq is not None:
            st.image(cv2.cvtColor(ve(anh, kq, chau), cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.subheader("Kết quả")
        st.markdown(the_ket_qua(kq, chau) if kq is not None else
                    '<div class="the" style="color:#6b7280">Chưa có ảnh. Chọn hoặc kéo thả một ảnh vào ô bên trái.</div>',
                    unsafe_allow_html=True)

# ---------------- Cac loai nhan dien duoc ----------------
st.write("")
st.subheader("Các loài nhận diện được")
the = ""
for ten in TUOI:
    viet, nuoc, cach = goi_y_tuoi(ten, chau)
    n = nguon_anh.get(ten)
    ghi_nguon = (f'<small>Ảnh: <a href="{escape(n["trang_goc"])}" target="_blank">{escape(n["nguoi_chup"])}</a>, CC BY 4.0</small>'
                 if n else "")
    the += (f'<div class="loai"><img src="data:image/jpeg;base64,{anh_mau(ten)}" alt="{viet}">'
            f'<div class="nd" style="border-color:{XANH}"><b>{viet}</b><span><i>{ten}</i></span>'
            f'<span class="tuoi">{nuoc or cach}</span>{ghi_nguon}</div></div>')
st.markdown('<div class="luoi">' + the + '</div>', unsafe_allow_html=True)
st.caption("Số ml là ước tính theo cỡ chậu, không phải số đo. Luôn kiểm tra độ ẩm của đất trước khi tưới.")

st.markdown('<div class="footer">YOLO-World khoanh vùng · MobileNetV2 phân loại · Keras / PyTorch · Streamlit</div>',
            unsafe_allow_html=True)
