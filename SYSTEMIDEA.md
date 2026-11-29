Danh sách các bước triển khai dự kiến
Bước 1: Chuẩn hóa dữ liệu đầu vào & Phân loại ảnh (Grayscale vs Color)
- Dùng Pillow đọc ảnh và nạp vào ma trận NumPy.
- Viết thuật toán kiểm tra tự động phân loại Grayscale và Color.
  (Dựa trên độ lệch giữa các kênh màu)

Bước 2: Xây dựng hàm Tích chập 2D thuần (Core 2D Convolution)
- Tự viết hàm trượt kernel qua ma trận ảnh
  (Kỹ thuật bù viền (Zero-padding hoặc Replicate padding))
- .Viết hàm tạo nhân Gaussian (làm mịn) và nhân Sobel (đạo hàm tìm biên).

Bước 3: Xây dựng Pipeline Tranh phác thảo chì (Pencil Sketch)
- Chuyển đổi mức xám chuẩn ITU-R BT.601.
- Phép toán đảo ngược mức xám
    Làm mờ Gaussian qua tích chập
    Thuật toán trộn màu Color Dodge.
- Tích hợp tham số điều chỉnh độ sáng/độ tương phản nét chì.

Bước 4: Xây dựng Pipeline Tranh vẽ màu (Color Cartoon/Painting)
- Làm phẳng bề mặt màu (Median Filter hoặc làm mờ bảo toàn biên đơn giản)
    Tạo mảng màu phẳng.
- Trích xuất nét viền đen của vật thể bằng toán tử Sobel.
- Chập nét viền đen lên các mảng màu để tạo hiệu ứng tranh hoạt hình.

Bước 5: Tích hợp xử lý hàng loạt (Batch Processing tối đa 10 ảnh)
- Duyệt qua danh sách tối đa 10 file ảnh tải lên.
- Tự động điều hướng: 
    Ảnh xám ra tranh chì; 
    Ảnh màu ra tranh hoạt hình màu (hoặc tùy chọn tranh chì)
- .Tự động xuất kết quả và lưu ra thư mục nghiệm thu.

Bước 6: Xây dựng giao diện trực quan (GUI với thanh trượt Slider)
- Dùng thư viện chuẩn Tkinter (có sẵn trong Python, không cần cài thêm).
- Cho phép bấm chọn 1 đến 10 ảnh 
    Có thanh trượt (Slider) kéo chỉnh độ dày nét vẽ / độ tương phản 
    Nút lưu file.