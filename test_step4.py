import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from modules.sketch_effects import create_pencil_sketch
from modules.color_effects import create_color_painting

pil_img = Image.open("test - RGB.jpg").convert("RGB")
pil_img.thumbnail((400, 400))
img_np = np.array(pil_img)

print("1. Đang tạo bản phác thảo chì...")
pencil = create_pencil_sketch(img_np)

print("2. Đang tô màu nước lên bản phác thảo chì...")
colored_sketch = create_color_painting(
    img_np,
    smooth_radius=4,
    color_sigma=45.0,
    color_levels=14,
    stroke_darkness=1.7,
    edge_weight=0.35
)

# Hiển thị 3 ảnh cạnh nhau: Ảnh gốc - Phác thảo chì - Tranh màu
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(img_np)
axes[0].set_title("1. Anh mau goc")
axes[0].axis("off")

axes[1].imshow(pencil, cmap="gray")
axes[1].set_title("2. Phac thao chi (Buoc 3)")
axes[1].axis("off")

axes[2].imshow(colored_sketch)
axes[2].set_title("3. Tranh ve mau nuoc + net chi (Buoc 4)")
axes[2].axis("off")

plt.tight_layout()
plt.show()