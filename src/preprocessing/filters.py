"""
Spatial and Frequency Domain Filters
=====================================
Implements various image filtering techniques including:
- Gaussian, Median, Bilateral (Spatial)
- Low-pass, High-pass, Band-pass (Frequency / FFT)
- Custom kernel convolutions
"""

import cv2
import numpy as np
from scipy import ndimage
from typing import Tuple, Optional


class SpatialFilter:
    """Spatial domain filtering operations."""

    @staticmethod
    def gaussian_blur(image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
        """Apply Gaussian blur filter."""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

    @staticmethod
    def median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply median filter for salt-and-pepper noise removal."""
        return cv2.medianBlur(image, kernel_size)

    @staticmethod
    def bilateral_filter(image: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """Apply bilateral filter for edge-preserving smoothing."""
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

    @staticmethod
    def custom_kernel(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Apply custom convolution kernel."""
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def sharpen(image: np.ndarray) -> np.ndarray:
        """Apply sharpening kernel."""
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)


class FrequencyFilter:
    """Frequency domain filtering using FFT."""

    @staticmethod
    def compute_fft(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute 2D FFT and return magnitude spectrum."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = 20 * np.log(np.abs(f_shift) + 1)
        return f_shift, magnitude

    @staticmethod
    def ideal_lowpass(image: np.ndarray, cutoff: int = 30) -> np.ndarray:
        """Apply ideal low-pass filter in frequency domain."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        rows, cols = image.shape
        crow, ccol = rows // 2, cols // 2

        f_shift, _ = FrequencyFilter.compute_fft(image)
        mask = np.zeros((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), cutoff, 1, thickness=-1)

        filtered = f_shift * mask
        f_ishift = np.fft.ifftshift(filtered)
        result = np.fft.ifft2(f_ishift)
        return np.abs(result).astype(np.uint8)

    @staticmethod
    def ideal_highpass(image: np.ndarray, cutoff: int = 30) -> np.ndarray:
        """Apply ideal high-pass filter in frequency domain."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        rows, cols = image.shape
        crow, ccol = rows // 2, cols // 2

        f_shift, _ = FrequencyFilter.compute_fft(image)
        mask = np.ones((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), cutoff, 0, thickness=-1)

        filtered = f_shift * mask
        f_ishift = np.fft.ifftshift(filtered)
        result = np.fft.ifft2(f_ishift)
        return np.abs(result).astype(np.uint8)
