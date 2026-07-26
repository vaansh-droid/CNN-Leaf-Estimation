"""
metrics.py — Evaluation Metrics & Visualisation
=================================================
Functions for computing regression metrics and generating publication-
quality plots.

Why this file exists:
    Metrics and plotting code tends to get scattered across notebooks.
    Keeping it here means every evaluation — whether from train.py,
    evaluate.py, or the notebook — produces consistent results.
"""

import os
import logging
from typing import List

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


# ============================================================
# NUMERICAL METRICS
# ============================================================

def calculate_mae(predictions: List[float], targets: List[float]) -> float:
    """Mean Absolute Error — average absolute difference between predicted
    and actual leaf counts.

    Lower is better.  An MAE of 0.75 means predictions are off by
    ~0.75 leaves on average.
    """
    return mean_absolute_error(targets, predictions)


def calculate_rmse(predictions: List[float], targets: List[float]) -> float:
    """Root Mean Square Error — penalises large errors more than MAE.

    Lower is better.
    """
    return np.sqrt(mean_squared_error(targets, predictions))


def calculate_r2(predictions: List[float], targets: List[float]) -> float:
    """R² Score — proportion of variance explained by the model.

    1.0 is perfect, 0.0 means the model is as good as predicting the mean.
    """
    return r2_score(targets, predictions)


def print_metrics_summary(predictions: List[float], targets: List[float]) -> dict:
    """Calculate and print all metrics in a formatted summary.

    Args:
        predictions: Model predictions (list or numpy array).
        targets:     Ground-truth values (list or numpy array).

    Returns:
        Dictionary with keys 'mae', 'rmse', 'r2'.
    """
    mae = calculate_mae(predictions, targets)
    rmse = calculate_rmse(predictions, targets)
    r2 = calculate_r2(predictions, targets)

    summary = {"mae": mae, "rmse": rmse, "r2": r2}

    logging.info("=" * 50)
    logging.info("📊 EVALUATION METRICS")
    logging.info("=" * 50)
    logging.info(f"   MAE  (Mean Absolute Error)  : {mae:.4f}")
    logging.info(f"   RMSE (Root Mean Square Error): {rmse:.4f}")
    logging.info(f"   R²   (Coefficient of Determ.): {r2:.4f}")
    logging.info("=" * 50)

    return summary


# ============================================================
# VISUALISATION / PLOTS
# ============================================================

def plot_training_history(
    train_losses: List[float],
    val_losses: List[float],
    save_path: str = None,
) -> None:
    """Plot training and validation loss curves over epochs.

    Args:
        train_losses: List of per-epoch training losses.
        val_losses:   List of per-epoch validation losses.
        save_path:    Where to save the figure.  Defaults to outputs/plots/.
    """
    save_path = save_path or os.path.join(config.PLOT_DIR, "training_history.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, "b-o", label="Training Loss", linewidth=2, markersize=5)
    plt.plot(epochs, val_losses, "r-o", label="Validation Loss", linewidth=2, markersize=5)
    plt.xlabel("Epoch", fontsize=13)
    plt.ylabel("Loss (MAE)", fontsize=13)
    plt.title("Training & Validation Loss", fontsize=15, fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    logging.info(f"📈 Training history plot saved: {save_path}")


def plot_predictions_scatter(
    predictions: List[float],
    targets: List[float],
    save_path: str = None,
) -> None:
    """Scatter plot of predicted vs actual leaf counts.

    A perfect model would place all points on the y = x diagonal.

    Args:
        predictions: Model predictions.
        targets:     Ground-truth values.
        save_path:   Where to save the figure.
    """
    save_path = save_path or os.path.join(config.PLOT_DIR, "predictions_scatter.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    predictions = np.array(predictions)
    targets = np.array(targets)

    plt.figure(figsize=(8, 8))
    plt.scatter(targets, predictions, alpha=0.5, edgecolors="k", linewidths=0.5, s=40)

    # Draw the perfect-prediction diagonal
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect prediction")

    plt.xlabel("Actual Leaf Count", fontsize=13)
    plt.ylabel("Predicted Leaf Count", fontsize=13)
    plt.title("Predicted vs Actual Leaf Count", fontsize=15, fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    logging.info(f"📊 Scatter plot saved: {save_path}")


def plot_error_distribution(
    predictions: List[float],
    targets: List[float],
    save_path: str = None,
) -> None:
    """Histogram showing the distribution of prediction errors.

    A well-trained model should have a narrow distribution centred at 0.

    Args:
        predictions: Model predictions.
        targets:     Ground-truth values.
        save_path:   Where to save the figure.
    """
    save_path = save_path or os.path.join(config.PLOT_DIR, "error_distribution.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    errors = np.array(predictions) - np.array(targets)

    plt.figure(figsize=(10, 6))
    sns.histplot(errors, bins=30, kde=True, color="steelblue", edgecolor="white")
    plt.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Zero error")
    plt.xlabel("Prediction Error (Predicted − Actual)", fontsize=13)
    plt.ylabel("Count", fontsize=13)
    plt.title("Distribution of Prediction Errors", fontsize=15, fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    logging.info(f"📊 Error distribution plot saved: {save_path}")
