"""
Pretrained Model Wrappers
==========================
Transfer learning utilities for loading and adapting pretrained models.
Supports models from torchvision and timm.
"""

import torch
import torch.nn as nn
import timm
from torchvision import models
from typing import Optional, List


class PretrainedWrapper:
    """Utility class for working with pretrained models."""

    SUPPORTED_MODELS = {
        "classification": [
            "resnet18", "resnet34", "resnet50", "resnet101",
            "efficientnet_b0", "efficientnet_b4", "efficientnet_b7",
            "vit_base_patch16_224", "vit_small_patch16_224",
            "convnext_tiny", "convnext_small", "convnext_base",
            "mobilenetv3_large_100", "mobilenetv3_small_100",
            "swin_tiny_patch4_window7_224", "swin_small_patch4_window7_224",
        ],
        "segmentation": [
            "unet", "unetplusplus", "deeplabv3+", "fpn", "pspnet", "manet"
        ]
    }

    @staticmethod
    def load_classification_model(
        model_name: str,
        num_classes: int,
        pretrained: bool = True
    ) -> nn.Module:
        """Load a pretrained classification model."""
        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        return model

    @staticmethod
    def load_segmentation_model(
        architecture: str = "unet",
        backbone: str = "resnet50",
        num_classes: int = 2,
        in_channels: int = 3
    ) -> nn.Module:
        """Load a pretrained segmentation model using segmentation_models_pytorch."""
        import segmentation_models_pytorch as smp

        architectures = {
            "unet": smp.Unet,
            "unetplusplus": smp.UnetPlusPlus,
            "deeplabv3+": smp.DeepLabV3Plus,
            "fpn": smp.FPN,
            "pspnet": smp.PSPNet,
            "manet": smp.MAnet,
        }

        if architecture.lower() not in architectures:
            raise ValueError(f"Unsupported architecture: {architecture}")

        model = architectures[architecture.lower()](
            encoder_name=backbone,
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=num_classes,
        )
        return model

    @staticmethod
    def list_available_models(task: str = "classification") -> List[str]:
        """List available pretrained models for a task."""
        if task == "classification":
            return timm.list_models(pretrained=True)
        return PretrainedWrapper.SUPPORTED_MODELS.get(task, [])
