"""
Visualization utilities — overlays, debug plots, result display.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def create_overlay(page_bgr, mask, roi=None, color=(255, 0, 0), alpha=0.35):
    """
    Create a blended overlay showing the mask region highlighted on the page.

    Parameters
    ----------
    page_bgr : np.ndarray — original BGR image.
    mask     : np.ndarray — binary mask (same H x W).
    roi      : tuple or None — (x, y, w, h) to draw a green rectangle.
    color    : tuple — RGB color for the overlay.
    alpha    : float — overlay opacity.

    Returns
    -------
    blended : np.ndarray — RGB image with overlay applied.
    """
    page_rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
    overlay = page_rgb.copy()

    overlay[mask > 0] = color

    blended = np.where(
        mask[:, :, None] > 0,
        (alpha * overlay + (1 - alpha) * page_rgb).astype(np.uint8),
        page_rgb,
    )

    if roi is not None:
        x, y, w, h = roi
        cv2.rectangle(blended, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return blended


def show_masked_result(masked_bgr, mask=None, mode="black", figsize=(6, 8)):
    """
    Display only the masked result with the chosen background.

    Parameters
    ----------
    masked_bgr : np.ndarray — BGR image with background zeroed.
    mask       : np.ndarray or None — binary mask (needed for 'white'/'transparent').
    mode       : str — 'black', 'white', or 'transparent'.
    """
    img_rgb = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2RGB)

    if mode == "black" or mask is None:
        display_img = img_rgb
    elif mode == "white":
        white_bg = np.ones_like(img_rgb) * 255
        display_img = np.where(mask[:, :, None] > 0, img_rgb, white_bg)
    elif mode == "transparent":
        alpha_ch = (mask > 0).astype(np.uint8) * 255
        display_img = np.dstack([img_rgb, alpha_ch])
    else:
        raise ValueError("mode must be 'black', 'white', or 'transparent'")

    plt.figure(figsize=figsize)
    plt.imshow(display_img)
    plt.axis("off")
    plt.title(f"Masked result ({mode} background)")
    plt.show()


def visualize_pipeline(
    page_bgr, template_outline, template_mask, roi, full_mask, masked_bgr,
):
    """
    Six-panel summary of the full masking pipeline for debugging.
    """
    page_rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
    masked_rgb = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2RGB)
    overlay = create_overlay(page_bgr, full_mask, roi=roi)

    fig, axes = plt.subplots(2, 3, figsize=(14, 10))

    panels = [
        (page_rgb, "Rendered PDF page"),
        (template_outline, "Template outline"),
        (template_mask, "Filled two-figure mask"),
        (overlay, "Overlay on selected area"),
        (full_mask, "Full-page mask"),
        (masked_rgb, "Masked result"),
    ]

    for ax, (img, title) in zip(axes.flat, panels):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()
