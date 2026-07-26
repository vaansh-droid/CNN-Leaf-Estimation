"""
checkpoint_manager.py — Professional Checkpoint Management
============================================================
Centralised checkpoint save / load / resume utilities.

This module provides:
    • Rich checkpoint dicts (model + optimizer + scheduler + config + timestamp)
    • Three-tier saving: best_model.pth, last_model.pth, versioned history
    • Resume-from-latest logic with graceful fallback
    • Legacy path fallback for backward compatibility
    • Utility helpers for building and inspecting checkpoints

Why this file exists:
    Checkpoint logic was previously inlined in model.py and train.py.
    Extracting it here keeps both files focused and makes the resume
    feature easy to test and extend independently.

Multi-architecture note:
    All path defaults come from config.py which is now model-aware.
    When ``config.MODEL_NAME`` changes, the paths automatically point
    to the correct model-specific directory.  The ``find_latest_checkpoint()``
    function also checks legacy flat paths for backward compatibility.
"""

import os
import logging
from datetime import datetime
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from src import config


# ============================================================
# CHECKPOINT DICT BUILDER
# ============================================================

def build_checkpoint_dict(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    epoch: int,
    val_loss: float,
    best_val_loss: float,
) -> Dict:
    """Build a rich checkpoint dictionary with full training state.

    Includes everything needed to resume training or reproduce results:
    model weights, optimizer momentum, scheduler state, hyperparameters,
    and a human-readable timestamp.

    Args:
        model:         The neural network.
        optimizer:     Current optimizer (Adam, etc.).
        scheduler:     LR scheduler (may be None).
        epoch:         Current epoch number (1-indexed).
        val_loss:      Validation loss at this epoch.
        best_val_loss: Global best validation loss seen so far.

    Returns:
        Dictionary ready for ``torch.save()``.
    """
    checkpoint: Dict = {
        # --- Core state ---
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "model_name": config.MODEL_NAME,
        # --- Timestamp ---
        "timestamp": datetime.now().isoformat(),
        # --- Training config snapshot ---
        "training_config": {
            "learning_rate": config.LEARNING_RATE,
            "batch_size": config.BATCH_SIZE,
            "weight_decay": config.WEIGHT_DECAY,
            "num_epochs": config.NUM_EPOCHS,
            "image_size": config.IMAGE_SIZE,
            "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
            "lr_scheduler_patience": config.LR_SCHEDULER_PATIENCE,
            "lr_scheduler_factor": config.LR_SCHEDULER_FACTOR,
        },
    }

    # Scheduler state (if available)
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    return checkpoint


# ============================================================
# SAVE HELPERS
# ============================================================

def save_best_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    epoch: int,
    val_loss: float,
    best_val_loss: float,
    path: Optional[str] = None,
) -> str:
    """Save the best-performing model checkpoint.

    Called only when validation loss improves.  Overwrites the previous
    best checkpoint at ``saved_models/<model_name>/best_model.pth``.

    Returns:
        The path where the checkpoint was saved.
    """
    path = path or config.BEST_MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = build_checkpoint_dict(
        model, optimizer, scheduler, epoch, val_loss, best_val_loss
    )
    torch.save(checkpoint, path)
    logging.info(
        f"💾 Best checkpoint saved: {path}  "
        f"(epoch {epoch}, val_loss={val_loss:.4f})"
    )
    return path


def save_last_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    epoch: int,
    val_loss: float,
    best_val_loss: float,
    path: Optional[str] = None,
) -> str:
    """Save the latest epoch checkpoint (overwritten every epoch).

    This is the primary checkpoint used for resume training, because it
    captures the most recent state regardless of whether it was the best.

    Returns:
        The path where the checkpoint was saved.
    """
    path = path or config.LAST_MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = build_checkpoint_dict(
        model, optimizer, scheduler, epoch, val_loss, best_val_loss
    )
    torch.save(checkpoint, path)
    logging.info(f"💾 Last checkpoint saved: {path}  (epoch {epoch})")
    return path


def save_versioned_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    epoch: int,
    val_loss: float,
    best_val_loss: float,
    checkpoints_dir: Optional[str] = None,
) -> str:
    """Save a timestamped, versioned checkpoint (never overwritten).

    File naming convention:
        ``<model_name>_<YYYYMMDD_HHMMSS>_epoch<N>_val<loss>.pth``

    These accumulate in ``saved_models/<model_name>/checkpoints/`` and
    serve as a historical record of all improvements during training.

    Returns:
        The path where the checkpoint was saved.
    """
    checkpoints_dir = checkpoints_dir or config.CHECKPOINTS_DIR
    os.makedirs(checkpoints_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        f"{config.MODEL_NAME}_{timestamp}_epoch{epoch}_val{val_loss:.4f}.pth"
    )
    path = os.path.join(checkpoints_dir, filename)

    checkpoint = build_checkpoint_dict(
        model, optimizer, scheduler, epoch, val_loss, best_val_loss
    )
    torch.save(checkpoint, path)
    logging.info(f"💾 Versioned checkpoint saved: {path}")
    return path


# ============================================================
# LEGACY PATH HELPERS (backward compatibility)
# ============================================================

def _get_legacy_paths() -> list:
    """Return the old flat-directory checkpoint paths for fallback.

    Before the multi-architecture refactoring, checkpoints lived at:
        saved_models/last_model.pth
        saved_models/best_model.pth

    This function returns those paths so that ``find_latest_checkpoint()``
    can fall back to them when no model-specific checkpoint exists yet.
    """
    legacy_dir = os.path.join(config.PROJECT_ROOT, "saved_models")
    return [
        os.path.join(legacy_dir, "last_model.pth"),
        os.path.join(legacy_dir, "best_model.pth"),
    ]


# ============================================================
# FIND / LOAD FOR RESUME
# ============================================================

def find_latest_checkpoint() -> Optional[str]:
    """Locate the most recent checkpoint for resume training.

    Search order (first match wins):
        1. ``saved_models/<model_name>/last_model.pth``  (model-specific, most recent epoch)
        2. ``saved_models/<model_name>/best_model.pth``  (model-specific, best epoch)
        3. ``saved_models/last_model.pth``               (legacy flat path — backward compat)
        4. ``saved_models/best_model.pth``               (legacy flat path — backward compat)

    Returns:
        Absolute path to the checkpoint, or ``None`` if nothing found.
    """
    # Model-specific paths (new structure)
    candidates = [config.LAST_MODEL_PATH, config.BEST_MODEL_PATH]

    # Legacy flat paths (backward compatibility)
    candidates.extend(_get_legacy_paths())

    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def load_checkpoint_for_resume(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    device: torch.device = None,
) -> Tuple[int, float]:
    """Restore full training state from the latest checkpoint.

    Loads model weights, optimizer state, scheduler state, and returns
    the epoch to resume from and the best validation loss achieved so far.

    Logs clearly:
        • Which checkpoint was loaded
        • Which epoch training will resume from
        • The previous best validation loss

    Args:
        model:     Model to load weights into (in-place).
        optimizer: Optimizer to restore momentum/state into (in-place).
        scheduler: LR scheduler to restore state into (in-place, may be None).
        device:    Device to map tensors to.

    Returns:
        ``(start_epoch, best_val_loss)`` — training should resume from
        ``start_epoch + 1``.

    Raises:
        FileNotFoundError: If no checkpoint is found anywhere.
    """
    device = device or config.DEVICE

    checkpoint_path = find_latest_checkpoint()
    if checkpoint_path is None:
        raise FileNotFoundError(
            "No checkpoint found for resume.  "
            f"Searched: {config.LAST_MODEL_PATH}, {config.BEST_MODEL_PATH}, "
            f"and legacy paths."
        )

    logging.info("=" * 60)
    logging.info("🔄 RESUMING TRAINING FROM CHECKPOINT")
    logging.info(f"   Checkpoint path : {checkpoint_path}")

    # Warn if loading from legacy path
    legacy_paths = _get_legacy_paths()
    if checkpoint_path in legacy_paths:
        logging.info(
            "   ⚠️  Loaded from LEGACY flat path.  Future checkpoints will be "
            "saved to the new model-specific directory."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # --- Restore model ---
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    logging.info("   ✅ Model weights restored.")

    # --- Restore optimizer ---
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logging.info("   ✅ Optimizer state restored.")

    # --- Restore scheduler ---
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        logging.info("   ✅ Scheduler state restored.")

    # --- Extract resume metadata ---
    start_epoch = checkpoint.get("epoch", 0)
    best_val_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))

    logging.info(f"   Resumed epoch       : {start_epoch}")
    logging.info(f"   Previous best val   : {best_val_loss:.4f}")

    # Log training config from checkpoint if available
    saved_config = checkpoint.get("training_config")
    if saved_config:
        logging.info(f"   Saved LR            : {saved_config.get('learning_rate', 'N/A')}")
        logging.info(f"   Saved batch size    : {saved_config.get('batch_size', 'N/A')}")

    logging.info("=" * 60)

    return start_epoch, best_val_loss
