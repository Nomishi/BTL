import numpy as np

def convolve2d(image, kernel):
    """
    Tích chập 2D tối ưu bằng kỹ thuật trượt lát cắt ma trận (Vectorized Slicing) của NumPy.
    Nhanh gấp ~50 lần vòng lặp pixel thông thường, giúp kéo thanh trượt mượt mà.
    """
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape

    pad_h = k_h // 2
    pad_w = k_w // 2

    padded_img = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge').astype(np.float32)
    output = np.zeros((img_h, img_w), dtype=np.float32)

    # Trượt theo kích thước kernel (ví dụ 3x3 = 9 lần cộng ma trận thay vì 250.000 lần lặp pixel)
    for ki in range(k_h):
        for kj in range(k_w):
            weight = kernel[ki, kj]
            if weight != 0:
                output += weight * padded_img[ki:ki + img_h, kj:kj + img_w]

    return output

def get_gaussian_kernel(size=5, sigma=1.4):
    k = size // 2
    y, x = np.mgrid[-k:k+1, -k:k+1]
    gaussian = np.exp(-(x**2 + y**2) / (2 * (sigma**2)))
    return gaussian / np.sum(gaussian)

def apply_gaussian_blur(image, size=5, sigma=1.4):
    kernel = get_gaussian_kernel(size, sigma)
    blurred = convolve2d(image, kernel)
    return np.clip(blurred, 0, 255).astype(np.uint8)

def apply_sobel_edges(image):
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    grad_x = convolve2d(image, sobel_x)
    grad_y = convolve2d(image, sobel_y)

    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    magnitude = (magnitude / magnitude.max()) * 255 if magnitude.max() > 0 else magnitude
    return np.clip(magnitude, 0, 255).astype(np.uint8)