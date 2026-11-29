"""
Anh den trang thuan tuy: ma tran 2 chieu kich thuoc
Anh RGB: ma tran 3 chieu kich thuoc
Cam bay: anh den trang nhung luu duoi dinh dang RGB
  -> Tinh do sai lech 3 mau de xac dinh
"""

import numpy as np
from PIL import Image, ImageOps

# Kích hoạt hỗ trợ đọc ảnh .avif (Web) và .heic/.heif (iPhone/iOS) nếu đã cài plugin
try:
    import pillow_avif
except ImportError:
    pass

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


def load_image(image_path):
    """
    Đọc ảnh từ đường dẫn file (hỗ trợ JPG, JPEG, JPE, JFIF, PNG, WEBP, AVIF, HEIC, HEIF, BMP, TIFF, GIF, ICO)
    và chuyển thành mảng ma trận NumPy chuẩn RGB.
    """
    try:
        pil_img = Image.open(image_path)
        # Tự động xoay đúng chiều ảnh chụp từ điện thoại dựa theo thông tin EXIF
        pil_img = ImageOps.exif_transpose(pil_img)

        # Nếu ảnh có kênh trong suốt (RGBA, LA) thì ghép trên nền trắng sạch trước khi chuyển RGB
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = pil_img.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            pil_img = Image.alpha_composite(white_bg, rgba).convert("RGB")
        elif pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        img_np = np.array(pil_img, dtype=np.uint8)
        return img_np
    except Exception as e:
        print(f"Lỗi khi đọc file ảnh {image_path}: {e}")
        return None


def is_grayscale_image(img_np, threshold=1.5):
    """
    Kiểm tra tự động xem ảnh đầu vào là ảnh đen trắng hay ảnh màu.
    """
    if img_np.ndim == 2:
        return True

    if img_np.ndim == 3 and img_np.shape[2] == 3:
        r = img_np[:, :, 0].astype(np.float32)
        g = img_np[:, :, 1].astype(np.float32)
        b = img_np[:, :, 2].astype(np.float32)

        diff = np.abs(r - g) + np.abs(g - b) + np.abs(b - r)
        mean_diff = np.mean(diff)
        return bool(mean_diff < threshold)

    return False


def to_grayscale(img_np):
    """
    Chuyển đổi một mảng ảnh RGB sang mảng ảnh mức xám 2D (H, W).
    Áp dụng công thức chuẩn ITU-R BT.601: Gray = 0.299*R + 0.587*G + 0.114*B
    """
    if img_np.ndim == 2:
        return img_np

    r = img_np[:, :, 0].astype(np.float32)
    g = img_np[:, :, 1].astype(np.float32)
    b = img_np[:, :, 2].astype(np.float32)

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(gray, 0, 255).astype(np.uint8)


def save_image(img_np, output_path):
    """
    Lưu mảng ma trận điểm ảnh thành file ảnh ra ổ đĩa.
    """
    pil_img = Image.fromarray(img_np.astype(np.uint8))
    pil_img.save(output_path)
    print(f"-> Đã lưu ảnh thành công: {output_path}")