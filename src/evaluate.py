"""
evaluate.py — Model Evaluation
================================
Evaluates a trained model on the validation set, computes metrics,
and generates diagnostic plots.

Why this file exists:
    Separating evaluation from training makes it easy to:
    • Re-evaluate a saved model without retraining.
    • Compare different checkpoints.
    • Generate plots and metrics independently.

Multi-architecture note:
    After computing metrics, this module automatically saves experiment
    metadata via ``experiment_tracker`` and updates the cross-model
    summary.  All plots and logs are saved to model-specific directories.
"""

import os
import logging
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.metrics import print_metrics_summary, plot_predictions_scatter, plot_error_distribution
from src.experiment_tracker import save_experiment_metadata, update_experiment_summary


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device = None,
) -> Tuple[List[float], List[float]]:
    """Run inference on a labelled dataset and return predictions + targets.

    This is used for VALIDATION data where we have ground-truth labels
    and want to measure how well the model is doing.

    Args:
        model:       Trained model (must already be on the right device).
        data_loader: DataLoader for labelled data (returns (image, label)).
        device:      CPU or CUDA.  Defaults to config.DEVICE.

    Returns:
        (all_predictions, all_targets) — both are lists of floats.
    """
    device = device or config.DEVICE
    model.eval()

    all_predictions: List[float] = []
    all_targets: List[float] = []

    progress_bar = tqdm(data_loader, desc="Evaluating", ncols=100)

    with torch.no_grad():
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images).squeeze()

            # Convert to Python lists
            if outputs.dim() == 0:
                # Single item in batch
                all_predictions.append(outputs.item())
                all_targets.append(labels.item())
            else:
                all_predictions.extend(outputs.cpu().tolist())
                all_targets.extend(labels.cpu().tolist())

    return all_predictions, all_targets


def run_full_evaluation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device = None,
    checkpoint_path: str = None,
) -> dict:
    """Evaluate the model AND generate all reports (metrics + plots + metadata).

    This is the high-level function called by main.py.  After computing
    metrics and generating plots, it automatically:
        1. Saves experiment metadata to ``experiments/<model>_experiment.json``
        2. Updates the cross-model comparison summary

    Args:
        model:           Trained model.
        val_loader:      Validation DataLoader.
        device:          CPU or CUDA.
        checkpoint_path: Path to the checkpoint being evaluated (for metadata).

    Returns:
        Dictionary with metrics ('mae', 'rmse', 'r2').
    """
    device = device or config.DEVICE
    checkpoint_path = checkpoint_path or config.BEST_MODEL_PATH

    logging.info("=" * 60)
    logging.info(f"🔍 RUNNING EVALUATION  |  Model: {config.MODEL_NAME}")
    logging.info("=" * 60)

    # Get predictions and ground truth
    predictions, targets = evaluate_model(model, val_loader, device)

    # Compute and print metrics
    metrics = print_metrics_summary(predictions, targets)

    # Generate diagnostic plots (saved to model-specific plots dir)
    plot_predictions_scatter(predictions, targets)
    plot_error_distribution(predictions, targets)

    # --- Save experiment metadata & update summary ---
    # Try to extract epoch info from the checkpoint
    epochs_trained = None
    best_epoch = None
    try:
        if os.path.isfile(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            epochs_trained = ckpt.get("epoch")
            best_epoch = ckpt.get("epoch")
    except Exception:
        pass  # If we can't read the checkpoint, just skip epoch info

    save_experiment_metadata(
        model_name=config.MODEL_NAME,
        metrics=metrics,
        epochs_trained=epochs_trained,
        best_epoch=best_epoch,
        checkpoint_path=checkpoint_path,
    )
    update_experiment_summary()

    logging.info(
        f"✅ Evaluation complete for '{config.MODEL_NAME}'.  "
        f"Check outputs/{config.MODEL_NAME}/plots/ for visualisations."
    )

    return metrics

