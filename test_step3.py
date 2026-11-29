import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from modules.image_io import is_grayscale_image
from modules.sketch_effects import create_pencil_sketch

test_files = ["test - Grayscale.jpg", "test - RGB.jpg"]

fig, axes = plt.subplots(len(test_files), 2, figsize=(10, 8))

for idx, file_name in enumerate(test_files):
    pil_img = Image.open(file_name).convert("RGB")
    pil_img.thumbnail((400, 400))
    img_np = np.array(pil_img)

    loai_anh = "Anh Den Trang (Grayscale)" if is_grayscale_image(img_np) else "Anh Mau (RGB)"
    print(f"Đang phác thảo nét chì [{file_name}] -> {loai_anh}")

    sketch = create_pencil_sketch(
        img_np,
        blur_size=9,
        blur_sigma=2.5,
        stroke_darkness=1.8,
        edge_weight=0.35
    )

    axes[idx, 0].imshow(img_np)
    axes[idx, 0].set_title(f"Goc: {file_name}\n({loai_anh})")
    axes[idx, 0].axis("off")

    axes[idx, 1].imshow(sketch, cmap="gray")
    axes[idx, 1].set_title("Tranh phac thao chi (Thuan net vien)")
    axes[idx, 1].axis("off")

plt.tight_layout()
plt.show()