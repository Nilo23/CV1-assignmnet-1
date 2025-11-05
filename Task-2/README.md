Surround-Center Constrast Map -Flask Web Demo
This repo contains a tiny Flaask app that visualizes a surround-center constrast map computed efficientle with an itegral image. It reads from static/visual_attention_ds.png, computes the saliency-like map, and renders a side-by-side view in the browser.

What you get:
    One-file Flask app (app.py)
    Efficient integral‑image implementation (O(1) rectangle sums, overall ~O(HW))
    Clean grayscale normalization compatible with NumPy ≥ 2.0
    Minimal HTML template (templates/index.html)

Background (short theory)
    Surround–center contrast here is computed as rectangle sum over a bigger square (surround) minus the sum over a smaller square (center) at each pixel. Intuitively, high values indicate local neighborhoods where the center differs strongly from its surroundings.

    Complexity. Building the integral image is linear in pixels; each per‑pixel contrast uses O(1) work, so the full map is ≈ linear time.

Project structure
    app.py  #Flask app, image processing
    templates/indx.html # Minimal Jinja2 template
    static/visual_attention_ds.png #Input image

Requirements(requirements.tx)
    Python 3.9+ (tested on 3.10/3.11)
    Packages:Flask, numpy, scikit-image(skimage), matplotli(headles backend)

How it works (step‑by‑step)
1) Reading and preparing the image
    Loads static/visual_attention_ds.png.
    Converts to RGB if needed; converts to grayscale float in [0,1] with skimage.color.rgb2gray.
2) Integral image (padded)
    integral_image(img) builds cumulative sums along rows then cols.
    A zero‑padded array of shape (H+1, W+1) is used so rectangle queries are safe and fast at borders.
3) Rectangle sum utility
    rect_sum(ii, r0, c0, r1, c1) returns the sum over [r0:r1, c0:c1) using the 4‑corner formula.
4) Surround–center map
    For each pixel (r,c) where a full surround window fits, we compute:
        s = sum(surround square) with half‑size hs = surround_size//2
        csum = sum(center square) with hc = center_size//2
        res[r,c] = s - csum
    Other pixels are set to NaN first, then filled with 0 after normalization.
5) Normalization (NumPy 2‑ready)
    We avoid deprecated features by explicitly masking finite values:
        Extract valid v = res[mask]
        Normalize to [0,1] via (v - vmin) / (v.ptp() + 1e-8)
6) Rendering
    A Matplotlib figure with two subplots is saved to a PNG buffer and base64‑embedded into the HTML response.

Parameters & tips
    center_size and surround_size must be odd (e.g., 11 and 21).
    The code uses integer half‑sizes; odd dimensions ensure the center is symmetric around the pixel.

    Choose surround_size > center_size. Larger gaps highlight broader contrast; smaller gaps emphasize fine detail.

    Borders: the loop runs only where the full surround window fits, preventing index errors.

    If your image is very large, consider downscaling first for speed. 

Troubleshooting   
    FileNotFoundError: Image not found: static/visual_attention_ds.png
    Ensure the image exists at exactly that path. The code builds the path with app.static_folder.

    ImportError: cannot import name 'color' from skimage
    Install scikit-image (and verify the environment): pip show scikit-image.

    Matplotlib backend errors
    The code explicitly sets a non‑GUI backend: matplotlib.use("Agg"). This is safe for servers and headless environments.

    Blank page or broken image
    Check the server logs; ensure the base64 string is being generated and that your template uses {{ img_data }}.

Notes on deployment:
    app.run(debug=True) is great for local dev but do not use in production. Prefer a WSGI server like gunicorn or uwsgi behind nginx.
Example (development):
    gunicorn -w 2 -b 127.0.0.1:5000 app:app

Extending the demo
    Add more channels (e.g., DoG, Laplacian) and compare maps.
    Expose center_size / surround_size as URL query params or form inputs.
    Cache the integral image for dynamic interactive sliders.
    Add file upload to process arbitrary images (POST to /).
License
    Use, modify, and share freely. Add your preferred license file if needed.
Acknowledgments
    Integral images: Crow, Viola–Jones style rectangle sums.
    scikit‑image and matplotlib teams for the core imaging/plotting utilities.