import matplotlib

matplotlib.use('TkAgg')  # Must set backend before importing pyplot

import numpy as np
import matplotlib.pyplot as plt
import datetime
import os
import cv2
from image_source import get_image_frames
import tkinter as tk
from tkinter import simpledialog

SAVE_DIR = 'imgs'


# =========================
# Primitive Image Processing Functions
# =========================
def compute_threshold(gray: np.ndarray, method: str = 'percentile', percentile: float = 80, fixed: int = 128) -> float:
    """
    Compute threshold for binarization.
    - method='percentile': return threshold at given percentile (0~100)
    - method='fixed': return fixed threshold value
    """
    if method == 'percentile':
        return float(np.percentile(gray, percentile))
    elif method == 'fixed':
        return float(fixed)
    else:
        raise ValueError(f'Unknown threshold method: {method}')


def to_binary(gray: np.ndarray, thresh: float = 128) -> np.ndarray:
    """
    Convert grayscale image to binary (uint8, values {0,255})
    """
    return ((gray > thresh) * 255).astype(np.uint8)


def hist_equalize_u8(gray: np.ndarray) -> np.ndarray:
    """
    Histogram equalization (pure NumPy implementation).
    Input/Output: uint8 grayscale image.
    """
    hist, _ = np.histogram(gray.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_scaled = (cdf_masked - cdf_masked.min()) * 255.0 / (cdf_masked.max() - cdf_masked.min())
    lut = np.ma.filled(cdf_scaled, 0).astype(np.uint8)
    return lut[gray]


def rgb_to_gray_weighted(img_rgb: np.ndarray, w_r: float = 0.34, w_g: float = 0.33, w_b: float = 0.33) -> np.ndarray:
    """
    Convert RGB to grayscale with custom channel weights.
    Ensures w_r + w_g + w_b == 1.0
    """
    assert np.isclose(w_r + w_g + w_b, 1.0), "Sum of weights must be 1.0"
    grayf = (img_rgb[..., 0] * w_r + img_rgb[..., 1] * w_g + img_rgb[..., 2] * w_b)
    return np.clip(grayf, 0, 255).astype(np.uint8)


def stretch_gray(gray: np.ndarray) -> np.ndarray:
    """
    Linearly stretch grayscale image to [0,255]
    """
    g = gray.astype(np.float32)
    g_min, g_max = g.min(), g.max()
    if g_max > g_min:
        g = (g - g_min) * (255.0 / (g_max - g_min))
    return g.clip(0, 255).astype(np.uint8)


def apply_gamma_gray(gray: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """
    Apply gamma correction to grayscale.
    gamma < 1: brighter, gamma > 1: darker.
    """
    g = gray.astype(np.float32) / 255.0
    g = np.power(g, gamma)
    return (g * 255.0).clip(0, 255).astype(np.uint8)


def row_means_u8(gray: np.ndarray) -> np.ndarray:
    """
    Return mean value of each row: shape (H,), dtype=uint8
    """
    return gray.mean(axis=1).astype(np.uint8)


def scale_rows_by_mean_nonlinear(gray: np.ndarray, row_means: np.ndarray, a: float = 128,
                                 power: float = 6.0) -> np.ndarray:
    """
    Apply nonlinear row-wise scaling:
      For row mean rm:
        rm <= a : scale = (rm/a) ** power (default power=6, stronger suppression for low mean rows)
        rm >  a : scale = 1
    """
    g = gray.astype(np.float32)
    rm = row_means.astype(np.float32)
    a = float(max(a, 1e-6))  # avoid divide by zero
    t = np.clip(rm / a, 0.0, 1.0)
    coeffs = np.power(t, power)  # (H,)
    out = g * coeffs[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


# =========================
# Line Detection and Drawing
# =========================
def draw_lines_rgb(img: np.ndarray, lines, color=(255, 0, 0), thickness: int = 2,
                   antialias: bool = False) -> np.ndarray:
    """
    Draw lines on image (RGB color input).
    Supports grayscale, RGB, or RGBA input.
    """
    if isinstance(lines, tuple) and len(lines) == 4:
        lines = [lines]

    if img.ndim == 3 and img.shape[2] == 4:  # RGBA to RGB
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    if img.ndim == 2:
        out = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 3:
        out = img.copy()
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    if out.dtype != np.uint8:
        if out.dtype.kind == 'f' and out.max() <= 1.0:
            out = (out * 255.0).clip(0, 255).astype(np.uint8)
        else:
            out = out.clip(0, 255).astype(np.uint8)

    line_type = cv2.LINE_AA if antialias else cv2.LINE_8
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    col_bgr = (int(color[2]), int(color[1]), int(color[0]))
    for (x1, y1, x2, y2) in lines or []:
        cv2.line(bgr, (int(x1), int(y1)), (int(x2), int(y2)), col_bgr, int(thickness), lineType=line_type)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def detect_lines_lsd(img_gray_or_rgb: np.ndarray):
    """
    Detect line segments using OpenCV LSD.
    Returns list of (x1,y1,x2,y2)
    """
    if img_gray_or_rgb.ndim == 3:
        g = cv2.cvtColor(img_gray_or_rgb, cv2.COLOR_RGB2GRAY)
    else:
        g = img_gray_or_rgb
    try:
        lsd = cv2.createLineSegmentDetector(_refine=cv2.LSD_REFINE_STD)
    except TypeError:
        lsd = cv2.createLineSegmentDetector(refine=cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(g)
    segs = []
    if lines is not None:
        for L in lines:
            x1, y1, x2, y2 = L[0]
            segs.append((int(x1), int(y1), int(x2), int(y2)))
    return segs


import math


def fit_lines_by_components(skeleton: np.ndarray,
                            min_pixels: int = 15,
                            min_length: float = 0,
                            max_length: float = None,
                            slope_range: tuple = None):
    """
    Fit one straight line to each connected component in skeleton.
    Filter by length and slope (angle).

    Args:
        skeleton: binary skeleton image
        min_pixels: minimum number of pixels to fit a line
        min_length: minimum length of line segment in pixels
        max_length: maximum length of line segment (None = no limit)
        slope_range: (min_angle, max_angle) in degrees, keep if angle in range

    Returns:
        List of (x1, y1, x2, y2)
    """
    H, W = skeleton.shape
    num, labels = cv2.connectedComponents((skeleton > 0).astype(np.uint8), connectivity=8)
    lines = []

    for lab in range(1, num):
        ys, xs = np.where(labels == lab)
        if xs.size < min_pixels:
            continue

        pts = np.column_stack((xs, ys)).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()

        xmin, xmax = xs.min(), xs.max()
        ymin, ymax = ys.min(), ys.max()

        if abs(vx) > 1e-6:
            def y_at(x):
                return (vy / vx) * (x - x0) + y0

            x1, x2 = xmin, xmax
            y1, y2 = y_at(x1), y_at(x2)
            x1, x2 = int(np.clip(np.round(x1), 0, W - 1)), int(np.clip(np.round(x2), 0, W - 1))
            y1, y2 = int(np.clip(np.round(y1), 0, H - 1)), int(np.clip(np.round(y2), 0, H - 1))
        else:
            y1, y2 = ymin, ymax
            x_const = int(np.clip(np.round(x0), 0, W - 1))
            x1 = x2 = x_const
            y1, y2 = int(np.clip(np.round(y1), 0, H - 1)), int(np.clip(np.round(y2), 0, H - 1))

        # --- Length filter ---
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_length:
            continue
        if max_length is not None and length > max_length:
            continue

        # --- Slope/angle filter ---
        dx = x2 - x1
        dy = y2 - y1
        angle_deg = math.degrees(math.atan2(dy, dx))  # -180 to 180
        if slope_range is not None:
            min_a, max_a = slope_range
            if not (min_a <= angle_deg <= max_a):
                continue

        lines.append((x1, y1, x2, y2))

    return lines


def middle_line(line1, line2):
    """
    Return middle line between two lines (endpoints averaged).
    Assumes both lines have similar direction and aligned endpoints.
    """
    x1, y1, x2, y2 = line1
    X1, Y1, X2, Y2 = line2
    return (int(round((x1 + X1) / 2)),
            int(round((y1 + Y1) / 2)),
            int(round((x2 + X2) / 2)),
            int(round((y2 + Y2) / 2)))


# =========================
# Single Frame Processing Pipeline
# =========================
def process_frame(
        img_rgb: np.ndarray,
        percentile: float = 80,
        a: float = 224,
        power: float = 8.0,
        gauss_ksize: int = 9,
        morph_ksize: int = 8,
        morph_iters: int = 1
):
    """
    Process a single RGB frame and detect middle line if two fitted lines exist.

    Returns:
      result_rgb     : RGB image with middle line overlay
      overlay_rgb    : RGB image with LSD and fitted lines overlay
      binary_closed  : binary image after morphology closing
      lines_fit      : fitted lines from connected components
      mx_center      : middle line center X coordinate
      my_center      : middle line center Y coordinate
      angle_deg      : middle line angle in degrees
    """
    # 1) Convert to grayscale with custom weighting
    gray = rgb_to_gray_weighted(img_rgb)

    # 2) Histogram equalization
    gray = hist_equalize_u8(gray)

    # 3) Gamma correction
    gray = apply_gamma_gray(gray, gamma=0.5)

    # 4) Nonlinear row scaling
    rm = row_means_u8(gray)
    gray = scale_rows_by_mean_nonlinear(gray, rm, a=a, power=power)

    # 5) Linear stretch to [0,255]
    gray = stretch_gray(gray)

    # 6) Percentile thresholding to binary
    th = compute_threshold(gray, method='percentile', percentile=percentile)
    binary = to_binary(gray, th)

    # 7) Gaussian blur + re-binarize
    k = max(3, int(gauss_ksize) | 1)  # odd kernel size
    binary_blur = cv2.GaussianBlur(binary, (k, k), 0)
    _, binary_blur = cv2.threshold(binary_blur, 127, 255, cv2.THRESH_BINARY)

    # 8) Morphological closing (dilate -> erode)
    mk = max(3, int(morph_ksize) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (mk, mk))
    binary_closed = cv2.dilate(binary_blur, kernel, iterations=morph_iters)
    binary_closed = cv2.erode(binary_closed, kernel, iterations=morph_iters)

    # 9) Line detection
    lines_lsd = detect_lines_lsd(binary_closed)
    overlay_rgb = draw_lines_rgb(img_rgb, lines_lsd, color=(0, 255, 0), thickness=1)

    lines_fit = fit_lines_by_components(binary_closed, min_pixels=20, min_length=80, slope_range=(-5, 5))
    overlay_rgb = draw_lines_rgb(overlay_rgb, lines_fit, color=(255, 0, 0), thickness=1)

    # 10) Middle line calculation if exactly two fitted lines
    result_rgb = img_rgb.copy()
    mx_center = 0
    my_center = 0
    angle_deg = 0

    if len(lines_fit) == 2:
        mid = middle_line(lines_fit[0], lines_fit[1])

        # Middle line center point
        mx_center = (mid[0] + mid[2]) / 2.0
        my_center = (mid[1] + mid[3]) / 2.0

        # Slope and angle
        dx = mid[2] - mid[0]
        dy = mid[3] - mid[1]
        slope = float('inf') if abs(dx) < 1e-6 else dy / dx
        angle_deg = math.degrees(math.atan2(dy, dx))

        # Terminal output
        print(f"[MIDLINE] center=({mx_center:.2f}, {my_center:.2f}), angle={angle_deg:.2f}°")

        # Draw middle line
        result_rgb = draw_lines_rgb(result_rgb, mid, color=(0, 0, 255), thickness=3)

        # Annotate coordinates and angle on image
        text = f"x={mx_center:.1f}, y={my_center:.1f}, Angle={angle_deg:.1f}DEG"
        cv2.putText(result_rgb, text,
                    (int(mx_center) - 80, int(my_center) + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 0), 1, cv2.LINE_AA)

    return result_rgb, overlay_rgb, binary_closed, lines_fit, mx_center, my_center, angle_deg


# =========================
# Matplotlib UI Setup
# =========================
plt.ion()
fig1, ax1 = plt.subplots(figsize=(8, 6))
img_display1 = ax1.imshow(np.zeros((240, 320, 3), dtype=np.uint8))
ax1.axis('off')
ax1.set_title("Overlay (LSD + Fitted Lines)")

fig2, ax2 = plt.subplots(figsize=(8, 6))
img_display2 = ax2.imshow(np.zeros((240, 320), dtype=np.uint8),
                          cmap='gray', vmin=0, vmax=255)
ax2.axis('off')
ax2.set_title("Binary (Closed)")

fig3, ax3 = plt.subplots(figsize=(8, 6))
img_display3 = ax3.imshow(np.zeros((240, 320, 3), dtype=np.uint8))
ax3.axis('off')
ax3.set_title("Result (Middle Line)")

# Key event handler
save_flag = [False]


def on_key(event):
    if event.key == 's':
        print("[INFO] Save key pressed, will save current frame.")
        save_flag[0] = True
    if event.key == 'c':  # New key for creatinine input & save
        print("[INFO] Creatinine input key pressed.")
        save_flag[0] = "creatinine"
    if event.key == 'q':
        print("[INFO] Quit key pressed.")
        plt.close('all')


# Bind key events to all figures
fig1.canvas.mpl_connect('key_press_event', on_key)
fig2.canvas.mpl_connect('key_press_event', on_key)
fig3.canvas.mpl_connect('key_press_event', on_key)

# Create save directory
os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# Main Loop
# =========================
try:
    for img_rgb in get_image_frames():
        result_rgb, overlay_rgb, binary, lines_fit, mx_center, my_center, angle_deg = process_frame(
            img_rgb,
            percentile=82,
            a=224,
            power=8.0,
            gauss_ksize=9,
            morph_ksize=8,
            morph_iters=1
        )

        # Update displays
        img_display1.set_data(overlay_rgb)
        img_display2.set_data(binary)
        img_display3.set_data(result_rgb)

        fig1.canvas.draw();
        fig1.canvas.flush_events()
        fig2.canvas.draw();
        fig2.canvas.flush_events()
        fig3.canvas.draw();
        fig3.canvas.flush_events()

        # Auto-save when exactly two lines detected
        if len(lines_fit) == 2:
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            l1, l2 = lines_fit
            filename_raw = f"{ts}_{mx_center:.1f}_{my_center:.1f}_{angle_deg:.1f}_" \
                           f"{l1[0]}_{l1[1]}_{l1[2]}_{l1[3]}_" \
                           f"{l2[0]}_{l2[1]}_{l2[2]}_{l2[3]}_raw.png"
            filename_result = f"{ts}_{mx_center:.1f}_{my_center:.1f}_{angle_deg:.1f}_" \
                              f"{l1[0]}_{l1[1]}_{l1[2]}_{l1[3]}_" \
                              f"{l2[0]}_{l2[1]}_{l2[2]}_{l2[3]}_result.png"
            filepath_raw = os.path.join(SAVE_DIR, filename_raw)
            filepath_result = os.path.join(SAVE_DIR, filename_result)
            plt.imsave(filepath_raw, img_rgb)
            plt.imsave(filepath_result, result_rgb)
            print(f"[AUTO SAVE] Saved raw: {filepath_raw}")
            print(f"[AUTO SAVE] Saved result: {filepath_result}")
        else:
            print(f"[INFO] {len(lines_fit)} lines detected. Cannot calculate middle line.")

        # Creatinine save mode
        if save_flag[0] == "creatinine":
            # Create hidden Tkinter root window
            root = tk.Tk()
            root.withdraw()
            try:
                creat_val = simpledialog.askstring(
                    title="Creatinine Input",
                    prompt="Enter creatinine concentration:"
                )
                if creat_val is not None and creat_val.strip() != "":
                    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                    filename = f"{ts}_{creat_val}_creatinine.png"
                    filepath = os.path.join(SAVE_DIR, filename)
                    plt.imsave(filepath, img_rgb)
                    print(f"[CREATININE SAVE] Saved: {filepath}")
                else:
                    print("[CREATININE SAVE] Cancelled or empty input.")
            except Exception as e:
                print(f"[CREATININE SAVE] Exception: {e}")
            finally:
                root.destroy()
            save_flag[0] = False

        # Manual save via key press
        if save_flag[0]:
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            raw_path = os.path.join(SAVE_DIR, f"{ts}.png")
            bin_path = os.path.join(SAVE_DIR, f"{ts}_bin.png")
            over_path = os.path.join(SAVE_DIR, f"{ts}_overlay.png")
            res_path = os.path.join(SAVE_DIR, f"{ts}_result.png")

            plt.imsave(raw_path, img_rgb)
            plt.imsave(bin_path, binary, cmap='gray', vmin=0, vmax=255)
            plt.imsave(over_path, overlay_rgb)
            plt.imsave(res_path, result_rgb)

            print(f"[MANUAL SAVE]\n  raw: {raw_path}\n  bin: {bin_path}\n  overlay: {over_path}\n  result: {res_path}")
            save_flag[0] = False

        plt.pause(0.01)
        if not (plt.fignum_exists(fig1.number) and plt.fignum_exists(fig2.number) and plt.fignum_exists(fig3.number)):
            break

except Exception as e:
    print(f"[EXCEPTION] {e}")

finally:
    print("[INFO] Program exited.")
