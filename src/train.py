"""
train.py — Training & Validation Pipeline
============================================
Contains the full training loop with:
    • Per-epoch training and validation passes
    • tqdm progress bars for real-time feedback
    • Early stopping to prevent overfitting
    • Learning rate scheduling (ReduceLROnPlateau)
    • Best-model checkpointing

Why this file exists:
    The original notebook had 3 separate training loops with different
    hyperparameters.  This module provides one battle-tested function
    that handles everything — just call `train_model()`.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.checkpoint_manager import (
    save_best_checkpoint,
    save_last_checkpoint,
    save_versioned_checkpoint,
    load_checkpoint_for_resume,
)
from src.metrics import plot_training_history


# ============================================================
# SINGLE-EPOCH TRAINING PASS
# ============================================================

def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    """Run one training epoch.

    Args:
        model:        The neural network.
        data_loader:  Training DataLoader.
        criterion:    Loss function (e.g. L1Loss for MAE).
        optimizer:    Optimiser (e.g. Adam).
        device:       CPU or CUDA device.
        epoch:        Current epoch number (1-indexed, for display).
        total_epochs: Total number of epochs (for progress bar).

    Returns:
        Average training loss for this epoch.
    """
    model.train()
    running_loss = 0.0
    num_batches = 0

    # tqdm progress bar with epoch info
    progress_bar = tqdm(
        data_loader,
        desc=f"Epoch {epoch}/{total_epochs} [Train]",
        leave=True,
        ncols=100,
    )

    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        # --- Forward pass ---
        optimizer.zero_grad()
        outputs = model(images).squeeze()  # shape: (batch,)
        loss = criterion(outputs, labels)

        # --- Backward pass ---
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

        # Update progress bar with current loss
        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = running_loss / max(num_batches, 1)
    return avg_loss


# ============================================================
# VALIDATION PASS
# ============================================================

def validate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run a validation pass (no gradient computation).

    Args:
        model:       The neural network.
        data_loader: Validation DataLoader.
        criterion:   Loss function.
        device:      CPU or CUDA device.

    Returns:
        Average validation loss.
    """
    model.eval()
    running_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(
        data_loader,
        desc="          [Valid]",
        leave=True,
        ncols=100,
    )

    with torch.no_grad():
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images).squeeze()
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            num_batches += 1

            progress_bar.set_postfix({"val_loss": f"{loss.item():.4f}"})

    avg_loss = running_loss / max(num_batches, 1)
    return avg_loss


# ============================================================
# FULL TRAINING PIPELINE
# ============================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = None,
    learning_rate: float = None,
    device: torch.device = None,
    patience: int = None,
    save_path: str = None,
    resume: bool = False,
) -> dict:
    """Complete training pipeline with early stopping, LR scheduling, and resume support.

    This is the main function you call to train the model.  It handles:
        1. Optimizer & scheduler setup
        2. (Optional) Resume from latest checkpoint
        3. Training & validation each epoch
        4. Early stopping when val loss stops improving
        5. Saving best, last, and versioned checkpoints
        6. Plotting the loss history

    Args:
        model:         The neural network to train.
        train_loader:  Training DataLoader.
        val_loader:    Validation DataLoader.
        num_epochs:    Maximum epochs.  Defaults to config.NUM_EPOCHS.
        learning_rate: Initial learning rate.  Defaults to config.LEARNING_RATE.
        device:        CPU or CUDA.  Defaults to config.DEVICE.
        patience:      Early stopping patience.  Defaults to config.EARLY_STOPPING_PATIENCE.
        save_path:     Where to save the best model.  Defaults to config.BEST_MODEL_PATH.
        resume:        If True, resume training from the latest checkpoint.

    Returns:
        Dictionary with training history:
            {
                "train_losses": [...],
                "val_losses": [...],
                "best_epoch": int,
                "best_val_loss": float,
            }
    """
    # --- Defaults ---
    num_epochs = num_epochs or config.NUM_EPOCHS
    learning_rate = learning_rate or config.LEARNING_RATE
    device = device or config.DEVICE
    patience = patience or config.EARLY_STOPPING_PATIENCE
    save_path = save_path or config.BEST_MODEL_PATH

    # --- Loss function (L1Loss = MAE, same as original notebook) ---
    criterion = nn.L1Loss()

    # --- Optimizer ---
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=config.WEIGHT_DECAY,
    )

    # --- Learning rate scheduler ---
    # Reduces LR when validation loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
    )

    # --- Training state defaults ---
    start_epoch = 0
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    # --- Resume from checkpoint (if requested) ---
    if resume:
        try:
            start_epoch, best_val_loss = load_checkpoint_for_resume(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
            )
            best_epoch = start_epoch
        except FileNotFoundError as e:
            logging.warning(
                f"⚠️  Resume requested but no checkpoint found: {e}\n"
                f"   Starting training from scratch."
            )
            start_epoch = 0

    logging.info("=" * 60)
    logging.info("🚀 STARTING TRAINING")
    logging.info(f"   Epochs: {start_epoch + 1}→{num_epochs} | LR: {learning_rate} | "
                 f"Batch: {config.BATCH_SIZE} | Device: {device}")
    logging.info(f"   Early stopping patience: {patience}")
    if resume and start_epoch > 0:
        logging.info(f"   Resumed from epoch: {start_epoch} | Best val loss: {best_val_loss:.4f}")
    logging.info("=" * 60)

    for epoch in range(start_epoch + 1, num_epochs + 1):
        # --- Train ---
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, num_epochs
        )
        train_losses.append(train_loss)

        # --- Validate ---
        val_loss = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)

        # --- Update learning rate scheduler ---
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr < current_lr:
            logging.info(f"   📉 LR reduced: {current_lr:.6f} → {new_lr:.6f}")

        # --- Log epoch summary ---
        logging.info(
            f"   Epoch {epoch}/{num_epochs}  |  "
            f"Train Loss: {train_loss:.4f}  |  "
            f"Val Loss: {val_loss:.4f}  |  "
            f"LR: {new_lr:.6f}"
        )

        # --- Save last checkpoint every epoch ---
        save_last_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
        )

        # --- Check for improvement ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            # Save best model
            save_best_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                val_loss=val_loss,
                best_val_loss=best_val_loss,
                path=save_path,
            )

            # Save versioned checkpoint (never overwritten)
            save_versioned_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                val_loss=val_loss,
                best_val_loss=best_val_loss,
            )
        else:
            epochs_without_improvement += 1
            logging.info(
                f"   ⏳ No improvement for {epochs_without_improvement}/{patience} epochs."
            )

        # --- Early stopping ---
        if epochs_without_improvement >= patience:
            logging.info(
                f"\n🛑 Early stopping triggered at epoch {epoch}!  "
                f"Best val loss: {best_val_loss:.4f} at epoch {best_epoch}."
            )
            break

    # --- Plot training history ---
    plot_training_history(train_losses, val_losses)

    # --- Final summary ---
    logging.info("=" * 60)
    logging.info("🏁 TRAINING COMPLETE")
    logging.info(f"   Best epoch: {best_epoch}  |  Best val loss: {best_val_loss:.4f}")
    logging.info(f"   Model saved to: {save_path}")
    logging.info("=" * 60)

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }

