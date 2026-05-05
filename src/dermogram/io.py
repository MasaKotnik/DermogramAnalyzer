"""
I/O utilities — PDF-to-image conversion and image loading.
"""

import fitz  # PyMuPDF
import cv2
import numpy as np
from pathlib import Path


def pdf_page_to_image(pdf_path, page_number=0, zoom=2.0):
    """
    Render a single PDF page to a BGR OpenCV image.

    Parameters
    ----------
    pdf_path : str or Path
        Path to the PDF file.
    page_number : int
        Zero-based page index.
    zoom : float
        Render resolution multiplier (2.0 = 144 DPI for a 72-DPI PDF).

    Returns
    -------
    img_bgr : np.ndarray
        HxWx3 BGR image.
    """
    doc = fitz.open(str(pdf_path))
    page = doc[page_number]
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    doc.close()
    return img_bgr


def resize_for_display(image, max_width=1200, max_height=900):
    """
    Scale an image down to fit within max dimensions, preserving aspect ratio.
    Returns (resized_image, scale_factor).
    """
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale
