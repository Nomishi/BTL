import os
import numpy as np
from PIL import Image
from modules.image_io import load_image, is_grayscale_image, save_image
from modules.sketch_effects import create_pencil_sketch
from modules.color_effects import create_color_painting

MAX_BATCH_SIZE = 10


def resize_for_processing(img_np, max_dim=550):
    """
    Chuẩn hóa kích thước ảnh nếu quá lớn để đảm bảo tích chập NumPy thuần
    chạy mượt mà khi demo trực tiếp.
    """
    h, w = img_np.shape[:2]
    if max(h, w) <= max_dim:
        return img_np

    pil_img = Image.fromarray(img_np)
    pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return np.array(pil_img)


def inspect_image_info(file_path, max_dim=550):
    """
    Đọc nhanh thông tin 1 ảnh khi người dùng vừa import để hiển thị Preview:
    Trả về dict gồm ảnh gốc đã chuẩn hóa kích thước, loại ảnh (Grayscale/RGB) và tên file.
    """
    img_np = load_image(file_path)
    if img_np is None:
        return None

    img_resized = resize_for_processing(img_np, max_dim=max_dim)
    is_gray = is_grayscale_image(img_resized)
    src_type = "Đen trắng (Grayscale)" if is_gray else "Ảnh màu (RGB)"

    return {
        "path": file_path,
        "file_name": os.path.basename(file_path),
        "img_np": img_resized,
        "is_gray": is_gray,
        "src_type": src_type
    }


def process_single_image(
        img_np,
        mode="auto",
        sketch_params=None,
        color_params=None,
        detail_mask=None,
        clean_mask=None
):
    """
    Xử lý 1 bức ảnh dựa trên chế độ:
    - mode="auto": Tự nhận diện ảnh đen trắng -> Tranh chì; ảnh màu -> Tranh màu.
    - mode="sketch": Ép xuất Tranh phác thảo chì.
    - mode="color": Xuất Tranh vẽ màu.
    """
    if sketch_params is None:
        sketch_params = {
            "blur_size": 9,
            "blur_sigma": 2.5,
            "stroke_darkness": 1.8,
            "edge_weight": 0.35,
            "shading_depth": 0.25
        }
    if color_params is None:
        color_params = {
            "smooth_radius": 4,
            "color_sigma": 45.0,
            "color_levels": 14,
            "stroke_darkness": 1.7,
            "edge_weight": 0.35
        }

    is_gray = is_grayscale_image(img_np)
    src_type_label = "Ảnh Đen Trắng (Grayscale)" if is_gray else "Ảnh Màu (RGB)"

    if mode == "sketch" or (mode == "auto" and is_gray):
        result_img = create_pencil_sketch(
            img_np,
            blur_size=sketch_params.get("blur_size", 9),
            blur_sigma=sketch_params.get("blur_sigma", 2.5),
            stroke_darkness=sketch_params.get("stroke_darkness", 1.8),
            edge_weight=sketch_params.get("edge_weight", 0.35),
            shading_depth=sketch_params.get("shading_depth", 0.25),
            detail_mask=detail_mask,
            clean_mask=clean_mask
        )
        style_label = "Tranh Phác Thảo Chì"
    else:
        result_img = create_color_painting(
            img_np,
            smooth_radius=color_params.get("smooth_radius", 4),
            color_sigma=color_params.get("color_sigma", 45.0),
            color_levels=color_params.get("color_levels", 14),
            stroke_darkness=color_params.get("stroke_darkness", 1.7),
            edge_weight=color_params.get("edge_weight", 0.35),
            detail_mask=detail_mask,
            clean_mask=clean_mask
        )
        style_label = "Tranh Vẽ Màu"

    return result_img, src_type_label, style_label