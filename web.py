# Giao dien web nhan dien hoa lan
# Chay: streamlit run web.py

import os
import json
import base64

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Nhận diện hoa lan", layout="wide")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

flower_names = ['Calopogon tuberosus',
                'Corallorhiza maculata',
                'Cypripedium acaule',
                'Cypripedium parviflorum',
                'Epipactis palustris']
if os.path.exists('models/class_names.json'):
    flower_names = json.load(open('models/class_names.json'))

# ten tieng viet va mau rieng cho tung loai
thong_tin = {
    'Calopogon tuberosus':     ('Phong lan Bắc Mỹ',    '#d63384'),
    'Corallorhiza maculata':   ('Lan san hô lốm đốm',  '#f76707'),
    'Cypripedium acaule':      ('Lan hài không cuống', '#7048e8'),
    'Cypripedium parviflorum': ('Lan hài hoa nhỏ',     '#f59f00'),
    'Epipactis palustris':     ('Lan đầm lầy',         '#2f9e44'),
}

do_chinh_xac = None
if os.path.exists('models/history.json'):
    do_chinh_xac = json.load(open('models/history.json'))['val_accuracy'][-1] * 100

so_anh = 0
if os.path.exists('models/dataset_info.json'):
    so_anh = json.load(open('models/dataset_info.json'))['so_anh']


@st.cache_resource
def get_model():
    path = 'models/Orchid_Recog_Model.h5'
    # khi dua len GitHub, file model duoc chia 2 phan (GitHub web chi cho tai file < 25MB)
    if not os.path.exists(path) and os.path.exists(path + '.part1'):
        with open(path, 'wb') as out:
            for k in (1, 2):
                with open(path + '.part%d' % k, 'rb') as f:
                    out.write(f.read())
    return load_model(path)


def classify_images(image_path):
    input_image = tf.keras.utils.load_img(image_path, target_size=(180, 180))
    input_image_array = tf.keras.utils.img_to_array(input_image)
    input_image_exp_dim = tf.expand_dims(input_image_array, 0)
    predictions = get_model().predict(input_image_exp_dim, verbose=0)
    return tf.nn.softmax(predictions[0]).numpy()


@st.cache_data
def anh_mau(name):
    # anh mau cua tung loai nam trong thu muc anh_mau, doi sang base64 de chen vao html
    path = 'anh_mau/' + name + '.jpg'
    if not os.path.exists(path):
        return ''
    with open(path, 'rb') as f:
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
.footer { text-align: center; color: #9ca3af; font-size: 13px; margin: 30px 0 10px 0; }
</style>
""", unsafe_allow_html=True)

# ---------------- Phan dau trang ----------------
st.markdown("""
<div class="header">
  <div>
    <h1>Nhận diện hoa lan<br>bằng mạng CNN</h1>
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

acc_text = f"{do_chinh_xac:.1f}%" if do_chinh_xac else "--"
so_anh_text = f"{so_anh:,}".replace(",", ".")
st.markdown(f"""
<div class="so-lieu">
  <div class="o"><div class="so" style="color:#7048e8">{len(flower_names)}</div><div class="chu">loài hoa lan</div></div>
  <div class="o"><div class="so" style="color:#2f9e44">{acc_text}</div><div class="chu">độ chính xác trên tập test</div></div>
  <div class="o"><div class="so" style="color:#f76707">{so_anh_text}</div><div class="chu">ảnh dùng để train và test</div></div>
</div>
""", unsafe_allow_html=True)

# ---------------- Tai anh va ket qua ----------------
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("Chọn ảnh")
    tab1, tab2 = st.tabs(["Tải ảnh lên", "Chụp bằng camera"])
    with tab1:
        anh_tai = st.file_uploader('Chọn ảnh hoa lan', label_visibility='collapsed',
                                   type=['jpg', 'jpeg', 'png', 'bmp', 'jfif', 'webp'],
                                   key='file_uploader1')
    with tab2:
        # chi bat camera khi nguoi dung bam, de trang web khong xin quyen camera ngay khi mo
        bat_camera = st.toggle("Bật camera")
        anh_camera = None
        if bat_camera:
            st.caption("Cho phép trình duyệt dùng camera, đưa bông hoa vào khung hình rồi bấm Take Photo.")
            anh_camera = st.camera_input('Chụp ảnh hoa lan', label_visibility='collapsed')

    # uu tien anh vua chup bang camera, neu khong co thi lay anh tai len
    uploaded_file = anh_camera if anh_camera is not None else anh_tai
    if uploaded_file is not None:
        os.makedirs('uploads', exist_ok=True)
        with open(os.path.join('uploads', uploaded_file.name), 'wb') as f:
            f.write(uploaded_file.getbuffer())
        if uploaded_file is anh_tai:
            st.image(uploaded_file, use_container_width=True)

with col2:
    st.subheader("Kết quả")
    if uploaded_file is None:
        st.markdown('<div class="the" style="color:#6b7280">Chưa có ảnh. Hãy chọn hoặc kéo thả một ảnh hoa lan '
                    'vào ô bên trái, hoặc chụp bằng camera, mô hình sẽ cho biết đó là loài nào.</div>', unsafe_allow_html=True)
    else:
        result = classify_images(uploaded_file)
        i = int(np.argmax(result))
        name = flower_names[i]
        viet, mau = thong_tin.get(name, ('', '#495057'))

        if result[i] >= 0.85:
            muc = 'Rất chắc chắn'
        elif result[i] >= 0.6:
            muc = 'Khá chắc chắn'
        else:
            muc = 'Chưa chắc chắn'

        cac_dong = ''
        for j in np.argsort(result)[::-1]:
            m = thong_tin.get(flower_names[j], ('', '#adb5bd'))[1]
            cac_dong += (f'<div class="dong"><div class="tren"><span>{flower_names[j]}</span>'
                         f'<span>{result[j] * 100:.1f}%</span></div>'
                         f'<div class="thanh"><div style="width:{max(result[j] * 100, 1):.1f}%; '
                         f'background:{m}"></div></div></div>')

        st.markdown(f"""
        <div class="the">
          <span class="nhan" style="background:{mau}">{muc}</span>
          <div class="ten">{name}</div>
          <div class="viet">{viet}</div>
          <div class="phan-tram" style="color:{mau}">{result[i] * 100:.2f}%</div>
          <div style="margin-top:18px; font-weight:600; color:#111827">Xác suất từng loài</div>
          {cac_dong}
        </div>
        """, unsafe_allow_html=True)

        if result[i] < 0.6:
            st.warning("Độ tin cậy thấp, ảnh có thể không thuộc 5 loài trên.")

# ---------------- Anh mau cac loai ----------------
st.write("")
st.subheader("Các loài nhận diện được")
cols = st.columns(len(flower_names))
for col, ten in zip(cols, flower_names):
    viet, mau = thong_tin.get(ten, ('', '#adb5bd'))
    with col:
        st.markdown(f"""
        <div class="loai">
          <img src="data:image/jpeg;base64,{anh_mau(ten)}">
          <div class="nd" style="border-color:{mau}"><i>{ten}</i><span>{viet}</span></div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('<div class="footer">Mô hình CNN 3 lớp tích chập · TensorFlow / Keras · Streamlit</div>',
            unsafe_allow_html=True)
