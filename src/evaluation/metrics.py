"""
Evaluation Metrics for Image Processing & Deep Learning
=========================================================
Implements academic publication-grade metrics:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- IoU / Jaccard Index
- Dice Coefficient / F1-Score
- Classification Metrics: Accuracy, Precision, Recall, F1, AUC-ROC
"""

import numpy as np
import torch
from typing import Dict, Any, Union
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


class ImageMetrics:
    """Standard image reconstruction and quality metrics."""

    @staticmethod
    def calculate_psnr(image_true: np.ndarray, image_pred: np.ndarray, data_range: float = 255.0) -> float:
        """Compute Peak Signal-to-Noise Ratio (PSNR)."""
        return float(peak_signal_noise_ratio(image_true, image_pred, data_range=data_range))

    @staticmethod
    def calculate_ssim(image_true: np.ndarray, image_pred: np.ndarray, channel_axis: int = -1) -> float:
        """Compute Structural Similarity Index Measure (SSIM)."""
        if len(image_true.shape) == 2:
            return float(structural_similarity(image_true, image_pred, data_range=image_true.max() - image_true.min()))
        return float(structural_similarity(image_true, image_pred, channel_axis=channel_axis, data_range=255))

    @staticmethod
    def calculate_iou(mask_true: np.ndarray, mask_pred: np.ndarray, smooth: float = 1e-6) -> float:
        """Compute Intersection over Union (IoU) for binary segmentation."""
        intersection = np.logical_and(mask_true, mask_pred).sum()
        union = np.logical_or(mask_true, mask_pred).sum()
        return float((intersection + smooth) / (union + smooth))

    @staticmethod
    def calculate_dice(mask_true: np.ndarray, mask_pred: np.ndarray, smooth: float = 1e-6) -> float:
        """Compute Dice similarity score (F1) for segmentation masks."""
        intersection = np.logical_and(mask_true, mask_pred).sum()
        total_sum = mask_true.sum() + mask_pred.sum()
        return float((2.0 * intersection + smooth) / (total_sum + smooth))


class ClassificationMetrics:
    """Classification metrics benchmark evaluator."""

    @staticmethod
    def evaluate(y_true: Union[np.ndarray, list], y_pred: Union[np.ndarray, list], y_prob: np.ndarray = None) -> Dict[str, float]:
        """Compute Accuracy, Precision, Recall, F1-Score, and AUC (if probabilities are given)."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)

        results = {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
        }

        if y_prob is not None:
            try:
                if len(np.unique(y_true)) == 2:
                    results["auc_roc"] = float(roc_auc_score(y_true, y_prob[:, 1] if y_prob.ndim > 1 else y_prob))
                else:
                    results["auc_roc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
            except Exception:
                pass

        return results
