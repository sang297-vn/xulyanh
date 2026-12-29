# Nhận diện hoa và gợi ý tưới nước (bản đưa lên mạng)

Bài tập lớn môn Xử lý ảnh, Đại học Bách khoa Hà Nội. Nhận diện 15 loài hoa qua camera hoặc ảnh tải lên,
báo "Không phải hoa" với vật khác, gợi ý lượng nước tưới theo cỡ chậu.

## Đưa lên Streamlit Community Cloud

1. Tạo repo trên GitHub rồi tải **toàn bộ nội dung** thư mục này lên, giữ nguyên các thư mục con
   (nhớ cả thư mục ẩn `.streamlit`; trên Mac bấm Cmd + Shift + . để thấy).
   File lớn nhất khoảng 9 MB nên tải được bằng trình duyệt.
2. Vào https://share.streamlit.io, tạo app từ repo đó, **Main file path** là `web.py`.
3. Trong **Advanced settings** chọn **Python 3.12**, rồi bấm Deploy.

Camera chỉ hoạt động khi web mở bằng https (Streamlit Cloud có sẵn).

## Chạy thử trên máy

```bash
pip install -r requirements.txt
streamlit run web.py
```

## Ghi chú

- Model chạy bằng ONNX Runtime trên CPU. `models/bo_do.onnx` được chia thành các file `.part1`, `.part2`..., web tự ghép.
- Kết quả trên 607 ảnh test: cả hệ thống tự tìm hoa và gọi đúng tên 88,8%. Riêng lúc quét camera,
  web dùng ảnh nhỏ hơn cho nhanh, đạt 85,7%.
- Số ml là ước tính theo cỡ chậu (công thức trong `tuoi_nuoc.py`), không phải số đo.
- Bộ dò dùng YOLO-World của Ultralytics, giấy phép AGPL-3.0: khi đưa web lên công khai thì mã nguồn cũng phải công khai.
- Ảnh mẫu 10 loài mới: iNaturalist, CC BY 4.0, tác giả ghi trong `anh_mau/nguon.json`.
- Thư mục này được tạo bằng `tao_ban_deploy.py` trong dự án gốc.
