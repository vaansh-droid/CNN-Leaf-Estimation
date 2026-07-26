"""
experiment_tracker.py — Experiment Metadata & Comparison
=========================================================
Automatically records experiment results after each evaluation run and
maintains a cross-model summary for easy comparison.

This module provides:
    • ``save_experiment_metadata()`` — writes a per-model JSON with metrics,
      hyperparameters, and timestamps.
    • ``update_experiment_summary()`` — aggregates all per-model results
      into a single JSON + CSV for quick side-by-side comparison.
    • ``print_experiment_comparison()`` — pretty-prints the comparison
      table to the console.

Why this file exists:
    When experimenting with multiple architectures, it's easy to lose
    track of which model achieved what metrics with which settings.
    This module automates that bookkeeping so you never have to grep
    through log files to compare experiments.

File structure created:
    experiments/
    ├── resnet18_experiment.json      ← per-model metadata
    ├── efficientnet_b0_experiment.json
    ├── experiment_summary.json       ← aggregated comparison
    └── experiment_summary.csv        ← spreadsheet-friendly comparison
"""

import os
import json
import csv
import logging
from datetime import datetime
from typing import Dict, Optional

from src import config


# ============================================================
# SAVE PER-MODEL EXPERIMENT METADATA
# ============================================================

def save_experiment_metadata(
    model_name: str = None,
    metrics: Dict[str, float] = None,
    epochs_trained: int = None,
    best_epoch: int = None,
    checkpoint_path: str = None,
    extra_info: Optional[Dict] = None,
) -> str:
    """Save experiment metadata for a specific model to a JSON file.

    Called automatically after evaluation.  Each model gets its own
    JSON file in ``experiments/<model_name>_experiment.json``.

    Args:
        model_name:      Architecture name (e.g. "resnet18").
        metrics:         Dict with "mae", "rmse", "r2" keys.
        epochs_trained:  Total epochs the model was trained for.
        best_epoch:      Epoch at which the best checkpoint was saved.
        checkpoint_path: Path to the best model checkpoint.
        extra_info:      Any additional metadata to include.

    Returns:
        Path to the saved metadata JSON file.
    """
    model_name = model_name or config.MODEL_NAME
    experiments_dir = config.EXPERIMENTS_DIR
    os.makedirs(experiments_dir, exist_ok=True)

    metadata = {
        "model_name": model_name,
        "model_description": config.MODEL_REGISTRY.get(model_name, {}).get(
            "description", "Unknown"
        ),
        "timestamp": datetime.now().isoformat(),
        # --- Metrics ---
        "metrics": metrics or {},
        # --- Training info ---
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "checkpoint_path": checkpoint_path or config.BEST_MODEL_PATH,
        # --- Hyperparameters snapshot ---
        "hyperparameters": {
            "learning_rate": config.LEARNING_RATE,
            "batch_size": config.BATCH_SIZE,
            "weight_decay": config.WEIGHT_DECAY,
            "num_epochs": config.NUM_EPOCHS,
            "image_size": config.IMAGE_SIZE,
            "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
            "lr_scheduler_patience": config.LR_SCHEDULER_PATIENCE,
            "lr_scheduler_factor": config.LR_SCHEDULER_FACTOR,
            "pretrained": config.PRETRAINED,
            "val_split": config.VAL_SPLIT,
        },
        # --- Environment ---
        "device": str(config.DEVICE),
    }

    # Merge any extra info
    if extra_info:
        metadata["extra"] = extra_info

    # Save to per-model JSON file
    output_path = os.path.join(experiments_dir, f"{model_name}_experiment.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logging.info(f"📋 Experiment metadata saved: {output_path}")
    return output_path


# ============================================================
# AGGREGATE EXPERIMENT SUMMARY
# ============================================================

def update_experiment_summary() -> str:
    """Read all per-model experiment JSONs and produce a unified summary.

    Creates two files in ``experiments/``:
        • ``experiment_summary.json`` — full JSON array of all experiments
        • ``experiment_summary.csv``  — lightweight CSV for quick comparison

    Returns:
        Path to the summary JSON file.
    """
    experiments_dir = config.EXPERIMENTS_DIR
    if not os.path.isdir(experiments_dir):
        logging.warning("⚠️  No experiments directory found.  Nothing to summarise.")
        return ""

    # Collect all *_experiment.json files
    all_experiments = []
    for filename in sorted(os.listdir(experiments_dir)):
        if filename.endswith("_experiment.json"):
            filepath = os.path.join(experiments_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                all_experiments.append(data)
            except (json.JSONDecodeError, IOError) as e:
                logging.warning(f"⚠️  Could not read {filepath}: {e}")

    if not all_experiments:
        logging.info("ℹ️  No experiment metadata files found.  Run evaluation first.")
        return ""

    # --- Write summary JSON ---
    summary_json_path = os.path.join(experiments_dir, "experiment_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "last_updated": datetime.now().isoformat(),
                "total_experiments": len(all_experiments),
                "experiments": all_experiments,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --- Write summary CSV ---
    summary_csv_path = os.path.join(experiments_dir, "experiment_summary.csv")
    csv_columns = [
        "model_name", "mae", "rmse", "r2",
        "epochs_trained", "best_epoch", "timestamp",
        "learning_rate", "batch_size",
    ]
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for exp in all_experiments:
            metrics = exp.get("metrics", {})
            hp = exp.get("hyperparameters", {})
            writer.writerow({
                "model_name": exp.get("model_name", ""),
                "mae": metrics.get("mae", ""),
                "rmse": metrics.get("rmse", ""),
                "r2": metrics.get("r2", ""),
                "epochs_trained": exp.get("epochs_trained", ""),
                "best_epoch": exp.get("best_epoch", ""),
                "timestamp": exp.get("timestamp", ""),
                "learning_rate": hp.get("learning_rate", ""),
                "batch_size": hp.get("batch_size", ""),
            })

    logging.info(
        f"📊 Experiment summary updated: {summary_json_path}  "
        f"({len(all_experiments)} experiments)"
    )
    return summary_json_path


# ============================================================
# PRETTY-PRINT COMPARISON TABLE
# ============================================================

def print_experiment_comparison() -> None:
    """Print a formatted comparison table of all experiments to the console.

    Reads from ``experiments/experiment_summary.json`` and displays a
    clean table showing each model's key metrics side-by-side.
    """
    summary_path = os.path.join(config.EXPERIMENTS_DIR, "experiment_summary.json")

    if not os.path.isfile(summary_path):
        # Try to generate it first
        update_experiment_summary()
        if not os.path.isfile(summary_path):
            print("\n❌ No experiment data found.  Run evaluation for at least one model first.")
            return

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    experiments = summary.get("experiments", [])
    if not experiments:
        print("\n❌ No experiments recorded yet.")
        return

    # --- Print header ---
    print("\n" + "=" * 80)
    print("📊 EXPERIMENT COMPARISON")
    print("=" * 80)
    print(
        f"{'Model':<22} {'MAE':>8} {'RMSE':>8} {'R²':>8} "
        f"{'Epochs':>8} {'Best':>6} {'LR':>10} {'Batch':>6}"
    )
    print("-" * 80)

    # --- Sort by MAE (best first) ---
    sorted_exps = sorted(
        experiments,
        key=lambda x: x.get("metrics", {}).get("mae", float("inf")),
    )

    for exp in sorted_exps:
        m = exp.get("metrics", {})
        hp = exp.get("hyperparameters", {})
        print(
            f"{exp.get('model_name', '???'):<22} "
            f"{m.get('mae', 0):>8.4f} "
            f"{m.get('rmse', 0):>8.4f} "
            f"{m.get('r2', 0):>8.4f} "
            f"{exp.get('epochs_trained', '?'):>8} "
            f"{exp.get('best_epoch', '?'):>6} "
            f"{hp.get('learning_rate', '?'):>10} "
            f"{hp.get('batch_size', '?'):>6}"
        )

    print("=" * 80)
    print(f"   Total experiments: {len(experiments)}")
    print(f"   Summary file: {summary_path}")
    print("=" * 80 + "\n")
