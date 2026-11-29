import numpy as np
from modules.image_io import to_grayscale
from modules.filters import apply_gaussian_blur, apply_sobel_edges


def compute_5_tone_shading(gray_u8):
    """
    Phân tách ảnh mức xám thành 5 tầng sắc độ chì mềm mại (Highlights, 2H, HB, 2B, 6B)
    bằng nội suy tuyến tính từng đoạn (np.interp) trên nền ảnh đã làm mịn khối.
    Giúp tạo chiều sâu sáng tối 5 bậc mà không bị gãy mảng (banding).
    """
    # Làm mịn bán kính rộng để lấy khối sáng tối tổng thể (tránh nhiễu hạt nhỏ)
    smooth_gray = apply_gaussian_blur(gray_u8, size=13, sigma=4.0).astype(np.float32)

    # 5 mốc ngưỡng đầu vào (từ tối sâu -> sáng mạnh)
    xp = [0.0, 55.0, 105.0, 155.0, 205.0, 255.0]
    # 5 dải sắc độ chì tương ứng (6B -> 2B -> HB -> 2H -> Trắng giấy)
    fp = [95.0, 145.0, 195.0, 232.0, 255.0, 255.0]

    tone_map = np.interp(smooth_gray, xp, fp)
    return tone_map


def create_pencil_sketch(
        img_np,
        blur_size=9,
        blur_sigma=2.5,
        stroke_darkness=1.8,
        edge_weight=0.35,
        shading_depth=0.25,
        clean_threshold=238,
        detail_mask=None,
        clean_mask=None
):
    """
    Chuyển ảnh thành tranh phác thảo chì kết hợp nét viền sắc & 5 tầng sắc độ đậm nhạt mềm mại.

    Tham số:
        shading_depth: Độ sâu bóng đổ 5 mức xám (0.0 = thuần nét viền, 0.25 = cân bằng, 0.5 = đậm khối).
    """
    gray = to_grayscale(img_np)
    gray_f = gray.astype(np.float32)

    # 1. Tạo lớp phác thảo nét mảnh gốc (Color Dodge)
    inverted = 255 - gray
    blurred = apply_gaussian_blur(inverted, size=blur_size, sigma=blur_sigma)
    denom = np.maximum(255.0 - blurred.astype(np.float32), 1.0)
    base_sketch = np.clip((gray_f * 256.0) / denom, 0, 255)

    # 2. Kết hợp nét biên Sobel mảnh
    if edge_weight > 0:
        edges = apply_sobel_edges(gray).astype(np.float32)
        edges = np.where(edges > 25, edges, 0)
        inv_edges = 255.0 - edges
        base_sketch = (base_sketch / 255.0) * (1.0 - edge_weight + edge_weight * (inv_edges / 255.0)) * 255.0

    # 3. Pha trộn lớp phân tầng 5 mức xám mềm mại (5-Tone Soft Shading)
    five_tone_layer = compute_5_tone_shading(gray) if shading_depth > 0 else None
    if shading_depth > 0:
        # Nhân trộn (Multiply Blend) theo tỉ lệ shading_depth để giữ nền trắng tinh và tạo khối 5 bậc
        shading_factor = (1.0 - shading_depth) + shading_depth * (five_tone_layer / 255.0)
        base_sketch = base_sketch * shading_factor

    # 4. Nếu có vùng khoanh "LÀM SẠCH" (clean_mask): Làm mịn hạt nhiễu nhưng vẫn giữ khối và bóng đổ
    if clean_mask is not None and np.any(clean_mask > 0):
        # Làm mịn bán kính vừa phải để xóa nhiễu hạt sỏi nhưng giữ nguyên vệt bóng nắng lớn
        smooth_gray = apply_gaussian_blur(gray, size=11, sigma=3.2)
        inv_smooth = 255 - smooth_gray
        blur_smooth = apply_gaussian_blur(inv_smooth, size=blur_size, sigma=blur_sigma)
        denom_s = np.maximum(255.0 - blur_smooth.astype(np.float32), 1.0)
        clean_sketch = np.clip((smooth_gray.astype(np.float32) * 256.0) / denom_s, 0, 255)

        # Nâng ngưỡng tẩy trắng lên 244 (chỉ tẩy nhiễu sáng li ti, không xóa trắng vùng xám trung tính)
        clean_sketch = np.where(clean_sketch > 244, 255.0, clean_sketch)

        # Giữ lại 70% cường độ bóng đổ 5 mức xám để vùng làm sạch hòa khớp liền mạch với vùng xung quanh
        if five_tone_layer is not None:
            clean_shading = (1.0 - shading_depth * 0.7) + (shading_depth * 0.7) * (five_tone_layer / 255.0)
            clean_sketch = clean_sketch * clean_shading

        base_sketch = base_sketch * (1.0 - clean_mask) + clean_sketch * clean_mask

    # 5. Làm sạch nền giấy trắng (vùng Highlight > clean_threshold ép về 255)
    base_sketch = np.where(base_sketch > clean_threshold, 255.0, base_sketch)

    # 6. Cân chỉnh độ đậm nét chì (Gamma)
    sketch_norm = np.clip(base_sketch / 255.0, 0, 1)
    sketch_final = 255.0 * np.power(sketch_norm, stroke_darkness)

    # 7. Nếu có vùng khoanh "LÀM RÕ" (detail_mask): Tăng độ sắc nét cục bộ
    if detail_mask is not None and np.any(detail_mask > 0):
        sharp_detail = 255.0 * np.power(sketch_norm, stroke_darkness * 1.45)
        sketch_final = sketch_final * (1.0 - detail_mask) + sharp_detail * detail_mask

    return np.clip(sketch_final, 0, 255).astype(np.uint8)