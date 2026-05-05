"""
Masking pipeline — template mask building, ROI selection, mask placement.
"""

import cv2
import numpy as np

from .io import resize_for_display


# ------------------------------------------------------------------ #
# Template mask construction
# ------------------------------------------------------------------ #

def build_full_template_mask(
    template_path,
    threshold=200,
    dilate_iter=1,
    min_area=100,
    crop_margin=1,
    template_erode_iter=1,
    template_erode_kernel=3,
):
    """
    Build a filled binary mask from the two-figure template image.

    Strategy:
      1. Threshold the black outlines (dark pixels -> white foreground).
      2. Dilate slightly to close tiny gaps in the outline.
      3. Find outer contours and fill them to get solid silhouettes.
      4. Optionally erode the filled mask to tighten the boundary.
      5. Crop tightly around the result.

    Returns
    -------
    template_outline_crop : np.ndarray  — cropped binary outline image.
    template_filled_crop  : np.ndarray  — cropped binary filled mask.
    """
    gray = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(
            f"Could not load template image: {template_path}"
        )

    # Black lines -> white foreground
    _, template_outline = cv2.threshold(
        gray, threshold, 255, cv2.THRESH_BINARY_INV
    )

    # Small dilation to seal tiny breaks in the outline
    if dilate_iter > 0:
        kernel = np.ones((3, 3), np.uint8)
        thick = cv2.dilate(template_outline, kernel, iterations=dilate_iter)
    else:
        thick = template_outline.copy()

    # Find outer contours of both figures
    contours, _ = cv2.findContours(
        thick, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("No contours found in the template image.")

    large_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not large_contours:
        raise ValueError("Contours found, but all are too small.")

    # Fill the silhouettes
    template_filled = np.zeros_like(template_outline)
    cv2.drawContours(
        template_filled, large_contours, -1, 255, thickness=cv2.FILLED
    )

    # Tighten the filled mask slightly
    if template_erode_iter > 0:
        erode_kernel = np.ones(
            (template_erode_kernel, template_erode_kernel), np.uint8
        )
        template_filled = cv2.erode(
            template_filled, erode_kernel, iterations=template_erode_iter
        )

    # Union of filled + outline
    template_filled = np.maximum(template_filled, template_outline)

    # Tight crop
    ys, xs = np.where(template_filled > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Filled template mask ended up empty.")

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    H, W = template_filled.shape
    x0 = max(x0 - crop_margin, 0)
    y0 = max(y0 - crop_margin, 0)
    x1 = min(x1 + crop_margin, W - 1)
    y1 = min(y1 + crop_margin, H - 1)

    template_outline_crop = template_outline[y0 : y1 + 1, x0 : x1 + 1]
    template_filled_crop = template_filled[y0 : y1 + 1, x0 : x1 + 1]

    return template_outline_crop, template_filled_crop


# ------------------------------------------------------------------ #
# Interactive ROI selection (OpenCV windows)
# ------------------------------------------------------------------ #

def click_point_opencv_scaled(image_bgr, max_width=1200, max_height=900):
    """Let the user click a point on a scaled image. Returns (x, y) in original coords."""
    display_img, scale = resize_for_display(
        image_bgr, max_width=max_width, max_height=max_height
    )
    shown = display_img.copy()
    clicked_point = []

    window_name = "Click approximate center of BOTH figures, then press any key"

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_point.clear()
            clicked_point.append((x, y))
            temp = shown.copy()
            cv2.circle(temp, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow(window_name, temp)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, shown)
    cv2.setMouseCallback(window_name, mouse_callback)
    cv2.waitKey(0)
    cv2.destroyWindow(window_name)

    if not clicked_point:
        raise ValueError("No point selected.")

    x_disp, y_disp = clicked_point[0]
    x_orig = int(round(x_disp / scale))
    y_orig = int(round(y_disp / scale))
    return x_orig, y_orig


def select_local_roi_scaled(
    page_image_bgr, center_xy, crop_half_size=300,
    max_width=1000, max_height=800,
):
    """Crop around a center point, then let the user draw an ROI rectangle."""
    H, W = page_image_bgr.shape[:2]
    cx, cy = center_xy

    x1 = max(cx - crop_half_size, 0)
    y1 = max(cy - crop_half_size, 0)
    x2 = min(cx + crop_half_size, W)
    y2 = min(cy + crop_half_size, H)

    local_crop = page_image_bgr[y1:y2, x1:x2].copy()
    display_crop, scale = resize_for_display(
        local_crop, max_width=max_width, max_height=max_height
    )

    window_name = "Draw ROI around BOTH figures and press ENTER or SPACE"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    roi = cv2.selectROI(
        window_name, display_crop, showCrosshair=True, fromCenter=False
    )
    cv2.destroyWindow(window_name)

    rx, ry, rw, rh = roi
    if rw == 0 or rh == 0:
        raise ValueError("No ROI selected.")

    # Map back to original coordinates
    rx = int(round(rx / scale))
    ry = int(round(ry / scale))
    rw = int(round(rw / scale))
    rh = int(round(rh / scale))

    return x1 + rx, y1 + ry, rw, rh


def select_roi_two_step_opencv(
    page_image_bgr,
    click_max_width=1200, click_max_height=900,
    crop_half_size=300,
    roi_max_width=1000, roi_max_height=800,
):
    """
    Two-step interactive selection:
      1. Click approximate center on scaled full page.
      2. Draw ROI rectangle in zoomed local crop.
    Returns (x, y, w, h) in original image coordinates.
    """
    center = click_point_opencv_scaled(
        page_image_bgr,
        max_width=click_max_width,
        max_height=click_max_height,
    )
    roi = select_local_roi_scaled(
        page_image_bgr,
        center_xy=center,
        crop_half_size=crop_half_size,
        max_width=roi_max_width,
        max_height=roi_max_height,
    )
    return roi


# ------------------------------------------------------------------ #
# Mask placement and application
# ------------------------------------------------------------------ #

def place_mask_on_page(page_shape, mask_template, roi):
    """
    Resize the template mask into the ROI (aspect-ratio preserved),
    centered inside the ROI, and place it onto a full-page-sized canvas.

    Returns
    -------
    full_mask     : np.ndarray — full-page binary mask.
    resized_mask  : np.ndarray — the resized template mask.
    placed_roi    : tuple      — (x_offset, y_offset, new_w, new_h).
    """
    x, y, w, h = roi
    full_mask = np.zeros(page_shape[:2], dtype=np.uint8)

    th, tw = mask_template.shape[:2]
    scale = min(w / tw, h / th)
    new_w = max(1, int(round(tw * scale)))
    new_h = max(1, int(round(th * scale)))

    resized_mask = cv2.resize(
        mask_template, (new_w, new_h), interpolation=cv2.INTER_NEAREST
    )

    # Center inside ROI
    x_offset = x + (w - new_w) // 2
    y_offset = y + (h - new_h) // 2

    full_mask[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = (
        resized_mask
    )
    return full_mask, resized_mask, (x_offset, y_offset, new_w, new_h)


def apply_mask(image_bgr, mask):
    """
    Apply a binary mask to a BGR image.

    Returns
    -------
    masked_bgr : np.ndarray — BGR image with background zeroed.
    rgba       : np.ndarray — BGRA image with alpha from the mask.
    """
    masked = cv2.bitwise_and(image_bgr, image_bgr, mask=mask)

    b, g, r = cv2.split(image_bgr)
    rgba = cv2.merge([b, g, r, mask])

    return masked, rgba
