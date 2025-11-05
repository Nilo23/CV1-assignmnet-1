# -*- coding: utf-8 -*-
"""
Web demo: Surround-center contrast map (using integral image)
Run: python app.py
Then open http://127.0.0.1:5000 in your browser
"""

from flask import Flask, render_template
import base64
import io
import os
import numpy as np
from skimage import io as skio, color, img_as_float

# Important: backend without GUI before pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

# === integral image utilities ===
def integral_image(img: np.ndarray) -> np.ndarray:
    ii = np.cumsum(np.cumsum(img, axis=0), axis=1)
    ii_pad = np.zeros((img.shape[0] + 1, img.shape[1] + 1), dtype=ii.dtype)
    ii_pad[1:, 1:] = ii
    return ii_pad

def rect_sum(ii: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> float:
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]

def surround_center_contrast(gray: np.ndarray, center_size: int = 11, surround_size: int = 21) -> np.ndarray:
    """Center-surround map on the integral image."""
    H, W = gray.shape
    ii = integral_image(gray)
    hc, hs = center_size // 2, surround_size // 2
    res = np.full((H, W), np.nan, dtype=float)

    for r in range(hs, H - hs):
        for c in range(hs, W - hs):
            s = rect_sum(ii, r - hs, c - hs, r + hs + 1, c + hs + 1)
            csum = rect_sum(ii, r - hc, c - hc, r + hc + 1, c + hc + 1)
            res[r, c] = s - csum

    # Normalization (compatible with NumPy 2.0)
    mask = ~np.isnan(res)
    if np.any(mask):
        v = res[mask]
        rng = np.ptp(v)            # == v.max() - v.min()
        vmin = np.min(v)
        res[mask] = (v - vmin) / (rng + 1e-8)
    res[~mask] = 0.0
    return res

def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

@app.route("/")
def index():
    # Read the file from ./static (without duplicating 'static' in the path)
    img_path = os.path.join(app.static_folder, "visual_attention_ds.png")
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")
    img = skio.imread(img_path)

    # Convert to RGB and grayscale
    if img.ndim == 2:
        gray = img_as_float(img)
        rgb = np.dstack([gray, gray, gray])
    else:
        rgb = color.rgba2rgb(img) if img.shape[2] == 4 else img
        gray = img_as_float(color.rgb2gray(rgb))

    # Compute the map
    contrast = surround_center_contrast(gray, center_size=11, surround_size=21)

    # Draw the result
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(rgb);  ax[0].set_title("Original");  ax[0].axis("off")
    ax[1].imshow(contrast, cmap="gray");  ax[1].set_title("Surround-center contrast map");  ax[1].axis("off")
    img_str = fig_to_base64(fig)
    plt.close(fig)

    return render_template("index.html", img_data=img_str)

if __name__ == "__main__":
    app.run(debug=True)
