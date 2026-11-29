import os
from modules.image_io import load_image, is_grayscale_image, to_grayscale

# 1. Đường dẫn ảnh test (Bạn thay bằng tên ảnh có thật trong máy bạn)
test_file = "test - RGB.jpg"

if not os.path.exists(test_file):
    print(f"Chưa tìm thấy file {test_file}. Hãy copy 1 bức ảnh vào thư mục BTL và đổi tên thành test.jpg nhé!")
else:
    # 2. Đọc ảnh
    img = load_image(test_file)
    print(f"Ảnh: {test_file}")
    print(f"Kích thước ma trận: {img.shape}")

    # 3. Kiểm tra tự động màu hay đen trắng
    is_gray = is_grayscale_image(img)
    if is_gray:
        print("=> Kết quả phân loại: Đây là ẢNH ĐEN TRẮNG (Grayscale)")
    else:
        print("=> Kết quả phân loại: Đây là ẢNH MÀU (Color)")

    # 4. Thử chuyển sang ảnh xám
    gray_img = to_grayscale(img)
    print(f"Kích thước sau khi đổi mức xám: {gray_img.shape}")