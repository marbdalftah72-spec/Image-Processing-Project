"""
Visual Evaluation and Qualitative Comparison Utilities
======================================================
Produces publication-grade figures, side-by-side comparative matrices,
confusion matrices, and error distribution maps.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from typing import List, Optional


class Visualizer:
    """Utility class to plot and save publication-grade visual artifacts."""

    @staticmethod
    def plot_side_by_side(
        original: np.ndarray,
        ground_truth: np.ndarray,
        baseline_pred: np.ndarray,
        proposed_pred: np.ndarray,
        save_path: Optional[str] = None,
        title: str = "Comparative Evaluation"
    ):
        """Side-by-side qualitative visual inspection."""
        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        titles = ["Original Input", "Ground Truth", "Baseline Model", "Proposed Architecture"]
        images = [original, ground_truth, baseline_pred, proposed_pred]

        for ax, img, t in zip(axes, images, titles):
            if len(img.shape) == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img)
            ax.set_title(t, fontsize=12, fontweight="bold")
            ax.axis("off")

        plt.suptitle(title, fontsize=14, fontweight="heavy")
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], save_path: Optional[str] = None):
        """Generates heatmap confusion matrix styled for paper submissions."""
        plt.figure(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
        plt.xlabel("Predicted Label", fontweight="bold")
        plt.ylabel("Ground Truth", fontweight="bold")
        plt.title("Confusion Matrix", fontweight="heavy")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
