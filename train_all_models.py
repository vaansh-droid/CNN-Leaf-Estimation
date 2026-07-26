"""
train_all_models.py — Train all supported architectures sequentially
=====================================================================
Trains ResNet-18, ResNet-50, EfficientNet-B0, MobileNet-V3-Small, and
ConvNeXt-Tiny one after another, then prints a comparison table.

Usage:
    python train_all_models.py
    python train_all_models.py --epochs 25 --batch_size 32
"""

import subprocess
import sys
import os
import time

# Path to the Python executable in the venv
PYTHON = sys.executable
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MAIN_SCRIPT = os.path.join(PROJECT_ROOT, "main.py")

# Architectures to train sequentially.
# Add or remove entries to control which models are included.
MODELS = [
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "mobilenet_v3_small",
    "convnext_tiny",
]

# Default training settings (can be overridden via CLI)
DEFAULT_EPOCHS = 25
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 0.0005
DEFAULT_PATIENCE = 7


def train_model(model_name, epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE,
                lr=DEFAULT_LR, patience=DEFAULT_PATIENCE):
    """Train a single model architecture."""
    print("\n" + "=" * 70)
    print(f"  TRAINING: {model_name.upper()}")
    print(f"  Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr} | Patience: {patience}")
    print("=" * 70 + "\n")

    cmd = [
        PYTHON, MAIN_SCRIPT,
        "--mode", "train",
        "--model_name", model_name,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
        "--patience", str(patience),
    ]

    start_time = time.time()
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    elapsed = time.time() - start_time

    status = "SUCCESS" if result.returncode == 0 else "FAILED"
    print(f"\n{'=' * 70}")
    print(f"  {model_name}: {status} in {elapsed/60:.1f} minutes")
    print(f"{'=' * 70}\n")

    return result.returncode == 0, elapsed


def compare_models():
    """Run the compare mode to show all results side-by-side."""
    print("\n" + "=" * 70)
    print("  COMPARING ALL TRAINED MODELS")
    print("=" * 70 + "\n")

    cmd = [PYTHON, MAIN_SCRIPT, "--mode", "compare"]
    subprocess.run(cmd, cwd=PROJECT_ROOT)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train all model architectures")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    args = parser.parse_args()

    total_start = time.time()
    results = {}

    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#   SEQUENTIAL MULTI-ARCHITECTURE TRAINING PIPELINE" + " " * 17 + "#")
    print(f"#   Models: {', '.join(MODELS)}" + " " * (57 - len(', '.join(MODELS))) + "#")
    print(f"#   Epochs per model: {args.epochs}" + " " * (47 - len(str(args.epochs))) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70 + "\n")

    for i, model_name in enumerate(MODELS, 1):
        print(f"\n>>> [{i}/{len(MODELS)}] Starting {model_name}...")
        success, elapsed = train_model(
            model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
        )
        results[model_name] = {"success": success, "time_minutes": elapsed / 60}

    # Final comparison
    compare_models()

    # Summary
    total_elapsed = (time.time() - total_start) / 60
    print("\n" + "#" * 70)
    print("  TRAINING SUMMARY")
    print("#" * 70)
    for model_name, info in results.items():
        status = "✅" if info["success"] else "❌"
        print(f"  {status} {model_name:<25} {info['time_minutes']:.1f} min")
    print(f"\n  Total time: {total_elapsed:.1f} minutes")
    print("#" * 70 + "\n")


if __name__ == "__main__":
    main()
