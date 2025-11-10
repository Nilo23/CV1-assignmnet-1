

import os
import numpy as np
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.color import rgba2rgb, rgb2gray
from skimage.transform import integral_image, integrate


IMAGE_PATH = os.environ.get("ATTN_IMAGE", "./visual_attention_ds.png")


def load_gray_image(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Image '{path}' not found. Place 'visual_attention_ds.png' from Moodle next to this script "
            f"or set ATTN_IMAGE env var to its path."
        )
    img = imread(path)
    # Ensure RGB then grayscale
    if img.ndim == 3 and img.shape[2] == 4:
        img = rgba2rgb(img)
    gray = rgb2gray(img)  # float64 in [0,1]
    return gray


def surround_center_contrast(gray, center_size=11, surround_size=21):
    """
    Compute surround - center contrast map using integral image.
    Only positions where both windows fully fit are computed.
    Returns contrast map with the same shape as gray; invalid borders are zeros.
    """
    assert surround_size > center_size and surround_size % 2 == 1 and center_size % 2 == 1, \
        "Use odd sizes and surround_size > center_size"

    ii = integral_image(gray)  # summed area table

    h, w = gray.shape
    out = np.zeros_like(gray, dtype=np.float64)

    c_r = center_size // 2
    s_r = surround_size // 2

    # Iterate over valid centers
    for y in range(s_r, h - s_r):
        for x in range(s_r, w - s_r):
            # Center window coords
            y0c, x0c = y - c_r, x - c_r
            y1c, x1c = y + c_r, x + c_r

            # Surround window coords
            y0s, x0s = y - s_r, x - s_r
            y1s, x1s = y + s_r, x + s_r

            c_sum = integrate(ii, (y0c, x0c), (y1c, x1c))
            s_sum = integrate(ii, (y0s, x0s), (y1s, x1s))

            out[y, x] = s_sum - c_sum

    return out


def show_map(gray, contrast, title):
    fig = plt.figure()
    plt.imshow(contrast, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.show()


def main():
    print("=== Task 2: Surround-Center Contrast with Integral Images ===")
    gray = load_gray_image(IMAGE_PATH)

    # Baseline: center 11x11, surround 21x21
    c11s21 = surround_center_contrast(gray, 11, 21)
    show_map(gray, c11s21, "Surround-Center (11x11, 21x21)")

    # Smaller windows: 3x3 and 7x7
    c3s7 = surround_center_contrast(gray, 3, 7)
    show_map(gray, c3s7, "Surround-Center (3x3, 7x7)")

    # Larger windows: 31x31 and 51x51
    c31s51 = surround_center_contrast(gray, 31, 51)
    show_map(gray, c31s51, "Surround-Center (31x31, 51x51)")



if __name__ == "__main__":
    main()
