import numpy as np
from modules.sketch_effects import create_pencil_sketch

def edge_preserving_smooth(img_rgb, spatial_radius=4, color_sigma=45.0):
    """
    Bộ lọc làm mịn bảo toàn biên (Bilateral Filter) bằng NumPy thuần.
    Làm phẳng các chi tiết nhiễu nhỏ để tạo mảng màu nước/màu vẽ.
    """
    img_f = img_rgb.astype(np.float32)
    h, w, c = img_f.shape

    padded = np.pad(img_f, ((spatial_radius, spatial_radius), (spatial_radius, spatial_radius), (0, 0)), mode='edge')

    output = np.zeros_like(img_f)
    weight_sum = np.zeros((h, w, 1), dtype=np.float32)

    for dy in range(-spatial_radius, spatial_radius + 1):
        for dx in range(-spatial_radius, spatial_radius + 1):
            spatial_dist2 = dx**2 + dy**2
            w_spatial = np.exp(-spatial_dist2 / (2.0 * (spatial_radius**2)))

            shifted = padded[spatial_radius + dy : spatial_radius + dy + h,
            spatial_radius + dx : spatial_radius + dx + w, :]

            color_diff2 = np.sum((shifted - img_f)**2, axis=2, keepdims=True)
            w_range = np.exp(-color_diff2 / (2.0 * (color_sigma**2)))

            w_total = w_spatial * w_range
            output += shifted * w_total
            weight_sum += w_total

    smoothed = output / np.maximum(weight_sum, 1e-6)
    return np.clip(smoothed, 0, 255).astype(np.uint8)

def create_watercolor_wash(img_rgb, smooth_radius=4, color_sigma=45.0, color_levels=14, pastel_lift=0.22):
    """
    Biến mảng màu ảnh gốc thành lớp màu nước/màu chì nhẹ nhàng trên nền giấy sáng:
    - Làm mịn bảo toàn biên để gom mảng màu cọ vẽ.
    - Lượng tử hóa bậc màu để tạo ranh giới các lớp màu nước.
    - Pha sáng (pastel_lift) để màu thanh thoát như tô trên giấy trắng, không bị bệt đậm như ảnh gốc.
    """
    smoothed = edge_preserving_smooth(img_rgb, spatial_radius=smooth_radius, color_sigma=color_sigma)

    # Lượng tử hóa màu tạo các mảng loang màu nước
    step = 256.0 / color_levels
    quantized = np.floor(smoothed.astype(np.float32) / step) * step + (step / 2.0)
    wash = 0.55 * smoothed.astype(np.float32) + 0.45 * quantized

    # Nâng tông sáng pastel (pha với giấy trắng) để ra chất màu nước/chì màu
    wash = wash * (1.0 - pastel_lift) + 255.0 * pastel_lift
    return np.clip(wash, 0, 255)

def create_color_painting(
        img_np,
        smooth_radius=4,
        color_sigma=45.0,
        color_levels=14,
        stroke_darkness=1.7,
        edge_weight=0.35,
        detail_mask=None,
        clean_mask=None
):
    """
    Tạo Tranh vẽ màu kết hợp Phác thảo chì & Màu nước (Colored Pencil / Watercolor Sketch):
    1. Trích xuất khung nét phác thảo chì chuẩn từ Bước 3.
    2. Tạo lớp màu nước phẳng mịn bằng Bilateral Filter + Lượng tử hóa màu.
    3. Trộn lớp nét chì đè lên lớp màu nước (Multiply Blend) -> Vừa có nét chì sắc sảo, vừa có màu nghệ thuật.
    """
    # 1. Lấy chính bản phác thảo chì nét mảnh từ Bước 3 làm khung xương nét vẽ
    pencil_lines = create_pencil_sketch(
        img_np,
        blur_size=9,
        blur_sigma=2.5,
        stroke_darkness=stroke_darkness,
        edge_weight=edge_weight,
        clean_threshold=235,
        detail_mask=detail_mask,
        clean_mask=clean_mask
    ).astype(np.float32) / 255.0

    # 2. Tạo lớp nền màu nước (Watercolor Wash)
    color_wash = create_watercolor_wash(
        img_np,
        smooth_radius=smooth_radius,
        color_sigma=color_sigma,
        color_levels=color_levels,
        pastel_lift=0.22
    )

    # Nếu người dùng khoanh vùng "LÀM SẠCH" (clean_mask):
    # Làm màu loang phẳng và nhạt hơn ở vùng đó
    if clean_mask is not None and np.any(clean_mask > 0):
        clean_wash = create_watercolor_wash(
            img_np,
            smooth_radius=smooth_radius + 2,
            color_sigma=color_sigma * 1.4,
            color_levels=max(8, color_levels - 4),
            pastel_lift=0.35
        )
        mask_3d = clean_mask[:, :, np.newaxis]
        color_wash = color_wash * (1.0 - mask_3d) + clean_wash * mask_3d

    # 3. Hợp nhất lớp nét phác thảo chì lên trên lớp màu nước (Multiply Blend)
    # Chỗ nào là giấy trắng (pencil_lines = 1.0) -> giữ nguyên màu nước.
    # Chỗ nào là nét chì (pencil_lines < 1.0) -> in đậm nét chì lên trên mảng màu.
    colored_sketch = color_wash * pencil_lines[:, :, np.newaxis]

    return np.clip(colored_sketch, 0, 255).astype(np.uint8)