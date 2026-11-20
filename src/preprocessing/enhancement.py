"""
Image Enhancement Module
=========================
Implements various image enhancement techniques:
- Histogram Equalization & CLAHE
- Contrast stretching
- Gamma correction
- White balance
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class ImageEnhancer:
    """Image enhancement and contrast improvement."""

    @staticmethod
    def histogram_equalization(image: np.ndarray) -> np.ndarray:
        """Apply global histogram equalization."""
        if len(image.shape) == 3:
            # Convert to YCrCb and equalize Y channel
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        return cv2.equalizeHist(image)

    @staticmethod
    def clahe(image: np.ndarray, clip_limit: float = 2.0,
              tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization."""
        clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return clahe_obj.apply(image)

    @staticmethod
    def gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """Apply gamma correction for brightness adjustment."""
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0, 256)
        ]).astype("uint8")
        return cv2.LUT(image, table)

    @staticmethod
    def contrast_stretch(image: np.ndarray, low_pct: float = 2, high_pct: float = 98) -> np.ndarray:
        """Apply percentile-based contrast stretching."""
        p_low = np.percentile(image, low_pct)
        p_high = np.percentile(image, high_pct)
        stretched = np.clip((image - p_low) * 255.0 / (p_high - p_low), 0, 255)
        return stretched.astype(np.uint8)

    @staticmethod
    def auto_white_balance(image: np.ndarray) -> np.ndarray:
        """Apply automatic white balance using gray world assumption."""
        result = image.copy().astype(np.float64)
        avg_b = np.mean(result[:, :, 0])
        avg_g = np.mean(result[:, :, 1])
        avg_r = np.mean(result[:, :, 2])
        avg = (avg_b + avg_g + avg_r) / 3

        result[:, :, 0] = np.clip(result[:, :, 0] * (avg / avg_b), 0, 255)
        result[:, :, 1] = np.clip(result[:, :, 1] * (avg / avg_g), 0, 255)
        result[:, :, 2] = np.clip(result[:, :, 2] * (avg / avg_r), 0, 255)
        return result.astype(np.uint8)
