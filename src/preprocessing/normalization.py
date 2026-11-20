"""
Image Normalization Module
===========================
Standard and custom normalization methods for image data.
"""

import numpy as np
import cv2
from typing import Tuple, Optional


class ImageNormalizer:
    """Image normalization utilities."""

    @staticmethod
    def min_max_normalize(image: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] range."""
        img_min = image.min()
        img_max = image.max()
        if img_max - img_min == 0:
            return np.zeros_like(image, dtype=np.float32)
        return ((image - img_min) / (img_max - img_min)).astype(np.float32)

    @staticmethod
    def z_score_normalize(image: np.ndarray) -> np.ndarray:
        """Apply z-score (zero mean, unit variance) normalization."""
        mean = image.mean()
        std = image.std()
        if std == 0:
            return np.zeros_like(image, dtype=np.float32)
        return ((image - mean) / std).astype(np.float32)

    @staticmethod
    def imagenet_normalize(image: np.ndarray) -> np.ndarray:
        """Normalize using ImageNet statistics (for pretrained models)."""
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        if image.max() > 1.0:
            image = image / 255.0

        normalized = (image - mean) / std
        return normalized.astype(np.float32)

    @staticmethod
    def denormalize_imagenet(image: np.ndarray) -> np.ndarray:
        """Reverse ImageNet normalization for visualization."""
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        denormalized = (image * std) + mean
        return np.clip(denormalized * 255, 0, 255).astype(np.uint8)
