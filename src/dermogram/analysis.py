"""
Analysis — color detection and affected-area quantification.

This module will be developed in Task 3, once the masking pipeline
is robust. Placeholder for now to establish the module structure.
"""

import cv2
import numpy as np


def detect_colored_pixels(image_bgr, mask, method="hsv_saturation", **kwargs):
    """
    Detect colored (affected) pixels within the masked dermogram region.

    Parameters
    ----------
    image_bgr : np.ndarray — full page or cropped BGR image.
    mask      : np.ndarray — binary mask of the valid dermogram area.
    method    : str        — detection method (to be implemented).

    Returns
    -------
    colored_mask : np.ndarray — binary mask of detected colored pixels.
    """
    # TODO: implement robust color detection
    raise NotImplementedError("Color detection pipeline not yet implemented.")


def compute_affected_percentage(colored_mask, dermogram_mask):
    """
    Compute the percentage of affected area within the dermogram region.

    Parameters
    ----------
    colored_mask   : np.ndarray — binary mask of colored/affected pixels.
    dermogram_mask : np.ndarray — binary mask of the total dermogram area.

    Returns
    -------
    percentage : float — affected_pixels / total_valid_pixels * 100.
    """
    total = np.count_nonzero(dermogram_mask)
    if total == 0:
        return 0.0
    affected = np.count_nonzero(colored_mask & (dermogram_mask > 0))
    return (affected / total) * 100.0
