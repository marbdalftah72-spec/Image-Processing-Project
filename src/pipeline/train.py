"""
Pipeline Training Loop
=======================
Standard reproducible training loop supporting early stopping,
learning rate scheduling, checkpointing, and metric logging.
"""

import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Any


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    """Train model for a single epoch."""
    model.train()
    running_loss = 0.0

    for inputs, labels in tqdm(loader, desc="Training Batch", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    return running_loss / len(loader.dataset)


def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Validate model and compute loss."""
    model.eval()
    running_loss = 0.0
    correct = 0

    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Validation Batch", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct / len(loader.dataset)
    return epoch_loss, epoch_acc


def main():
    print("Pipeline training entry point. Load configuration via configs/config.yaml.")


if __name__ == "__main__":
    main()
