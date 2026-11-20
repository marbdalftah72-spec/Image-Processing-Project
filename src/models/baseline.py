"""
Baseline Model
===============
Standard pretrained model for establishing performance baseline.
Supports ResNet, VGG, EfficientNet from torchvision/timm.
"""

import torch
import torch.nn as nn
import timm
from typing import Optional


class BaselineModel(nn.Module):
    """Baseline classification/segmentation model using pretrained backbone."""

    def __init__(
        self,
        model_name: str = "resnet50",
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        # Load pretrained model from timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze backbone parameters for transfer learning."""
        for name, param in self.backbone.named_parameters():
            if "head" not in name and "fc" not in name and "classifier" not in name:
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def unfreeze(self):
        """Unfreeze all parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_num_params(self) -> dict:
        """Get parameter count statistics."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable
        }


def build_baseline(config: dict) -> BaselineModel:
    """Factory function to build baseline model from config."""
    return BaselineModel(
        model_name=config.get("name", "resnet50"),
        num_classes=config.get("num_classes", 2),
        pretrained=config.get("pretrained", True),
        freeze_backbone=config.get("freeze_backbone", False)
    )
