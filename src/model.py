"""
model.py — Multi-Architecture Model Factory for Leaf Count Regression
======================================================================
Creates, saves, and loads neural networks for predicting leaf counts.

Supported architectures:
    • ResNet-18      — Lightweight baseline, fast training
    • ResNet-50      — Deeper backbone, higher capacity
    • EfficientNet-B0 — Efficient compound scaling
    • MobileNet-V3-Small — Optimised for mobile / edge deployment
    • ConvNeXt-Tiny  — Modern pure-CNN architecture (2022)

Architecture overview:
    Each model is loaded with pretrained ImageNet weights and its final
    classification head is replaced with a single-output neuron for
    regression (leaf count prediction).

Why this file exists:
    The original notebook defined the model architecture 4+ times.
    This module provides one clean factory function that handles every
    supported architecture and checkpoint saving / loading — so you
    never have to remember which layers to modify again.
"""

import os
import logging
from typing import Optional

import torch
import torch.nn as nn
from torchvision import models

from src import config


# ============================================================
# MODEL FACTORY — Creates any supported architecture
# ============================================================

def create_model(
    model_name: str = None,
    pretrained: bool = None,
    device: torch.device = None,
) -> nn.Module:
    """Create a pretrained model configured for leaf count regression.

    Loads the requested backbone with ImageNet weights and replaces the
    final classification layer with a single-output linear layer for
    regression.

    Each architecture family has a different head anatomy:
        • ResNet:       model.fc             (nn.Linear)
        • EfficientNet: model.classifier[-1] (nn.Linear inside Sequential)
        • MobileNet:    model.classifier[-1] (nn.Linear inside Sequential)
        • ConvNeXt:     model.classifier[-1] (nn.Linear inside Sequential)

    Args:
        model_name: One of config.SUPPORTED_MODELS.  Defaults to config.MODEL_NAME.
        pretrained: Whether to load ImageNet weights.  Defaults to config.PRETRAINED.
        device:     Target device (CPU / CUDA).  Defaults to config.DEVICE.

    Returns:
        A PyTorch nn.Module ready for training or inference.

    Raises:
        ValueError: If model_name is not in the supported registry.
    """
    model_name = model_name or config.MODEL_NAME
    pretrained = pretrained if pretrained is not None else config.PRETRAINED
    device = device or config.DEVICE

    if model_name not in config.SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: '{model_name}'.  "
            f"Choose from: {config.SUPPORTED_MODELS}"
        )

    # ------------------------------------------------------------------
    # ResNet Family — Replace model.fc (final fully-connected layer)
    # ------------------------------------------------------------------
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, 1)

    elif model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, 1)

    # ------------------------------------------------------------------
    # EfficientNet Family — Replace model.classifier[-1]
    # The classifier is a Sequential: [Dropout, Linear(1280, 1000)]
    # We replace the Linear with Linear(1280, 1).
    # ------------------------------------------------------------------
    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, 1)

    # ------------------------------------------------------------------
    # MobileNet Family — Replace model.classifier[-1]
    # The classifier is a Sequential ending with Linear(1024, 1000).
    # ------------------------------------------------------------------
    elif model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, 1)

    # ------------------------------------------------------------------
    # ConvNeXt Family — Replace model.classifier[-1]
    # The classifier is a Sequential: [LayerNorm, Flatten, Linear(768, 1000)]
    # We replace the final Linear.
    # ------------------------------------------------------------------
    elif model_name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        num_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(num_features, 1)

    # Move to device
    model = model.to(device)

    logging.info(
        f"🏗️  Created {model_name} (pretrained={pretrained})  |  "
        f"Output: 1 neuron (regression)  |  Device: {device}"
    )
    return model


# ============================================================
# CHECKPOINT SAVE (backward-compatible wrapper)
# ============================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    path: str = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    best_val_loss: Optional[float] = None,
) -> None:
    """Save a full training checkpoint (model + optimizer + metadata).

    This is a backward-compatible wrapper that delegates to
    :mod:`src.checkpoint_manager`.  Existing callers that pass only
    (model, optimizer, epoch, val_loss) continue to work unchanged.

    Args:
        model:         The model to save.
        optimizer:     The optimizer to save.
        epoch:         Current epoch number.
        val_loss:      Validation loss at this epoch.
        path:          File path for the checkpoint.  Defaults to config.BEST_MODEL_PATH.
        scheduler:     (Optional) LR scheduler whose state should be persisted.
        best_val_loss: (Optional) Global best val loss.  Defaults to ``val_loss``.
    """
    from src.checkpoint_manager import save_best_checkpoint

    save_best_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        val_loss=val_loss,
        best_val_loss=best_val_loss if best_val_loss is not None else val_loss,
        path=path or config.BEST_MODEL_PATH,
    )


# ============================================================
# CHECKPOINT LOAD
# ============================================================

def load_checkpoint(
    path: str = None,
    device: torch.device = None,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict:
    """Load a training checkpoint from disk.

    If `model` and/or `optimizer` are provided, their state dicts are
    loaded in-place.  Otherwise only the raw checkpoint dict is returned.

    Args:
        path:      Checkpoint file path.  Defaults to config.BEST_MODEL_PATH.
        device:    Device to map tensors to.  Defaults to config.DEVICE.
        model:     (Optional) Model to load weights into.
        optimizer: (Optional) Optimizer to load state into.

    Returns:
        The full checkpoint dictionary (epoch, val_loss, etc.).

    Raises:
        FileNotFoundError: If the checkpoint file doesn't exist.
    """
    path = path or config.BEST_MODEL_PATH
    device = device or config.DEVICE

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        logging.info(f"✅ Model weights loaded from {path}")

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logging.info("✅ Optimizer state restored.")

    epoch = checkpoint.get("epoch", 0)
    val_loss = checkpoint.get("val_loss", float("inf"))
    logging.info(f"   └── Checkpoint from epoch {epoch}, val_loss={val_loss:.4f}")

    return checkpoint
