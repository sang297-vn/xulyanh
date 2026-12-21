# Phân loại hoa lan bằng mạng CNN

Dựng lại từ báo cáo BTL môn Xử lý ảnh (ĐH Bách Khoa Hà Nội, 12/2024).
TensorFlow/Keras để huấn luyện, Streamlit cho giao diện web.

## Cấu trúc

```
XLa/
├── dataset/
│   ├── training set/<tên loài>/   # 80% ảnh
│   └── testing set/<tên loài>/    # 20% ảnh (dùng làm validation)
├── xu_ly_anh.py       # TOÀN BỘ xử lý ảnh: tải ảnh, CNN, huấn luyện, dự đoán
├── web.py             # TOÀN BỘ giao diện web (Streamlit)
├── models/            # Orchid_Recog_Model.h5, class_names.json
├── reports/figures/   # đồ thị accuracy, ảnh data augmentation
└── .vscode/           # cấu hình chạy sẵn trong VS Code
```

5 loài: Calopogon tuberosus, Corallorhiza maculata, Cypripedium acaule,
Cypripedium parviflorum, Epipactis palustris.

## Cách chạy

```bash
cd ~/XLa
python3 -m venv .venv            # đã tạo sẵn
.venv/bin/pip install -r requirements.txt
```

1. **Chuẩn bị dữ liệu**: chép ảnh của nhóm vào `dataset/training set/<loài>/` và
   `dataset/testing set/<loài>/`. Nếu chưa có, chạy
   `.venv/bin/python xu_ly_anh.py download` để tải ảnh mẫu.
2. **Huấn luyện**: `.venv/bin/python xu_ly_anh.py train` (hoặc `train 150` để chạy 150 epochs).
   Dự đoán 1 ảnh: `.venv/bin/python xu_ly_anh.py predict anh.jpg`.
3. **Chạy web**: `.venv/bin/streamlit run web.py`, rồi mở http://localhost:8501.

Trong VS Code: mở thư mục `XLa`, chọn trình thông dịch `.venv`, rồi vào
**Run and Debug** chọn 1 → 2 → 3.

## Chỗ báo cáo không ghi rõ (mình tự chọn)

| Nội dung | Báo cáo | Ở đây |
|---|---|---|
| Bộ dữ liệu | "lấy trên Kaggle", không ghi tên | Ảnh iNaturalist (research grade, giấy phép CC) tải qua GBIF |
| Số lớp | Chữ: 5 loài lan. Ảnh code: `Dense(6)` có thêm `Rose` | Số lớp = số thư mục con (mặc định 5) |
| Tăng cường dữ liệu | Có, nhưng không in code | RandomFlip, RandomRotation(0.1), RandomZoom(0.1) |
| Compile | Không in | Adam, SparseCategoricalCrossentropy(from_logits=True) |
| Batch size | Không ghi | 32 |
| Tỉ lệ chia | "testing 80% / validation 20%" (có vẻ nhầm tên) | training set 80%, testing set 20% |
| App Android | Có ở mục 5.3 | Chưa làm |

Kết quả báo cáo: khoảng 90% validation accuracy sau 80–150 epochs.
Kết quả bản dựng lại: 90,8% trên testing set sau 80 epochs.
