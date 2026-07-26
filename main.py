"""
main.py — CLI Entry Point
===========================
Run the entire leaf estimation pipeline from the command line:

    python main.py --mode train --model_name resnet18
    python main.py --mode train --model_name efficientnet_b0 --epochs 30
    python main.py --mode evaluate --model_name resnet18
    python main.py --mode predict --model_name resnet18
    python main.py --mode predict_single --model_name resnet18 --image path/to/leaf.png
    python main.py --mode compare

All hyperparameters can be overridden via CLI flags:

    python main.py --mode train --model_name resnet50 --epochs 30 --lr 0.001 --batch_size 64

Multi-architecture workflow:
    The --model_name flag controls which architecture is trained or
    evaluated.  All outputs (checkpoints, logs, plots, predictions)
    are automatically saved to model-specific subdirectories, so
    experiments never overwrite each other.

Why this file exists:
    It ties every module together into one executable script so you
    can run the whole project with `python main.py` instead of
    clicking through notebook cells.
"""

import argparse
import logging
import sys
import os

# --- Make sure the project root is on the Python path ---
# This allows `from src import ...` to work when running from any directory.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import config
from src.utils import setup_directories, setup_logging, set_seed, get_device
from src.dataset import get_data_loaders, get_test_loader
from src.model import create_model, load_checkpoint
from src.train import train_model
from src.evaluate import run_full_evaluation
from src.predict import predict_single_image, generate_submission
from src.experiment_tracker import print_experiment_comparison


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="🌿 Leaf Count Estimation — Multi-Architecture Regression Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # --- Mode selection ---
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "evaluate", "predict", "predict_single", "compare"],
        help=(
            "Pipeline mode:\n"
            "  train          — Train a model from scratch (or resume)\n"
            "  evaluate       — Evaluate saved model on validation set\n"
            "  predict        — Generate submission CSV for test set\n"
            "  predict_single — Predict leaf count for a single image\n"
            "  compare        — Compare metrics across all trained models"
        ),
    )

    # --- Model architecture ---
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        choices=config.SUPPORTED_MODELS,
        help=(
            f"Model architecture (default: {config.MODEL_NAME})\n"
            f"Supported: {', '.join(config.SUPPORTED_MODELS)}"
        ),
    )

    # --- Hyperparameters (override config.py defaults) ---
    parser.add_argument("--epochs", type=int, default=None, help=f"Number of training epochs (default: {config.NUM_EPOCHS})")
    parser.add_argument("--lr", type=float, default=None, help=f"Learning rate (default: {config.LEARNING_RATE})")
    parser.add_argument("--batch_size", type=int, default=None, help=f"Batch size (default: {config.BATCH_SIZE})")
    parser.add_argument("--patience", type=int, default=None, help=f"Early stopping patience (default: {config.EARLY_STOPPING_PATIENCE})")
    parser.add_argument("--resume",action="store_true",help="Resume training from saved checkpoint")

    # --- Paths ---
    parser.add_argument("--image", type=str, default=None, help="Path to a single image (for predict_single mode)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (overrides default)")
    parser.add_argument("--data_path", type=str, default=None, help=f"Dataset root path (default: {config.DATASET_PATH})")

    return parser.parse_args()


def apply_overrides(args: argparse.Namespace) -> None:
    """Override config.py values with any CLI arguments provided.

    IMPORTANT: The model_name override must be applied FIRST, because
    ``update_model_paths()`` recomputes all output paths based on
    ``config.MODEL_NAME``.  This ensures that every subsequent path
    reference (checkpoints, logs, plots) points to the correct
    model-specific directory.
    """
    # --- Model name must be set before updating paths ---
    if args.model_name is not None:
        config.MODEL_NAME = args.model_name

    # --- Recompute all model-specific paths ---
    # This is the key call that makes the entire pipeline model-aware.
    # After this, config.BEST_MODEL_PATH, config.PLOT_DIR, etc. all
    # point to <model_name>-specific subdirectories.
    config.update_model_paths()

    # --- Hyperparameter overrides ---
    if args.epochs is not None:
        config.NUM_EPOCHS = args.epochs
    if args.lr is not None:
        config.LEARNING_RATE = args.lr
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.patience is not None:
        config.EARLY_STOPPING_PATIENCE = args.patience
    if args.data_path is not None:
        config.DATASET_PATH = args.data_path
        config.TRAIN_CSV = os.path.join(args.data_path, "train.csv")
        config.TEST_CSV = os.path.join(args.data_path, "test.csv")
        config.TRAIN_IMAGE_DIR = os.path.join(args.data_path, "train")
        config.TEST_IMAGE_DIR = args.data_path


# ============================================================
# MODE: TRAIN
# ============================================================

def run_train(args: argparse.Namespace) -> None:
    """Train a model from scratch."""
    device = get_device()

    # Create data loaders
    train_loader, val_loader, train_df, val_df = get_data_loaders()

    # Create model
    model = create_model(device=device)

    # Train
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        resume=args.resume,
    )

    # Evaluate best model on validation set
    logging.info("\n📊 Evaluating the best saved model…")
    checkpoint_path = args.checkpoint or config.BEST_MODEL_PATH
    load_checkpoint(path=checkpoint_path, device=device, model=model)
    run_full_evaluation(model, val_loader, device, checkpoint_path=checkpoint_path)


# ============================================================
# MODE: EVALUATE
# ============================================================

def run_evaluate(args: argparse.Namespace) -> None:
    """Load a saved model and evaluate on the validation set."""
    device = get_device()

    # Create data loaders (we only need val_loader)
    _, val_loader, _, _ = get_data_loaders()

    # Load model
    checkpoint_path = args.checkpoint or config.BEST_MODEL_PATH
    model = create_model(device=device)
    load_checkpoint(path=checkpoint_path, device=device, model=model)

    # Evaluate
    run_full_evaluation(model, val_loader, device, checkpoint_path=checkpoint_path)


# ============================================================
# MODE: PREDICT (test set → submission CSV)
# ============================================================

def run_predict(args: argparse.Namespace) -> None:
    """Generate predictions for the test set and save as CSV."""
    device = get_device()

    # Load test data
    test_loader, test_df = get_test_loader()

    # Load model
    checkpoint_path = args.checkpoint or config.BEST_MODEL_PATH
    model = create_model(device=device)
    load_checkpoint(path=checkpoint_path, device=device, model=model)

    # Generate submission
    output_path = generate_submission(model, test_loader, device=device)
    logging.info(f"\n🎉 Done!  Submission saved to: {output_path}")


# ============================================================
# MODE: PREDICT SINGLE IMAGE
# ============================================================

def run_predict_single(args: argparse.Namespace) -> None:
    """Predict leaf count for a single image."""
    if not args.image:
        logging.error("❌ Please provide --image <path> for predict_single mode.")
        sys.exit(1)

    device = get_device()

    # Load model
    checkpoint_path = args.checkpoint or config.BEST_MODEL_PATH
    model = create_model(device=device)
    load_checkpoint(path=checkpoint_path, device=device, model=model)

    # Predict
    prediction = predict_single_image(model, args.image, device=device)
    print(f"\n🌿 Predicted leaf count: {round(prediction)}")


# ============================================================
# MODE: COMPARE — Show metrics across all trained models
# ============================================================

def run_compare(args: argparse.Namespace) -> None:
    """Print a comparison table of all evaluated models."""
    print_experiment_comparison()


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    """Main function — parses args and dispatches to the correct mode."""
    args = parse_args()

    # Apply overrides FIRST (this sets MODEL_NAME and recomputes all paths)
    apply_overrides(args)

    # Setup directories and logging for the selected model
    setup_directories()
    setup_logging()
    set_seed()

    logging.info(f"🌿 Leaf Estimation Project  |  Mode: {args.mode}")
    logging.info(f"   Model: {config.MODEL_NAME}  |  Device: {config.DEVICE}")
    logging.info(f"   Outputs: outputs/{config.MODEL_NAME}/")
    logging.info(f"   Checkpoints: saved_models/{config.MODEL_NAME}/")

    # Dispatch to the correct mode
    mode_handlers = {
        "train": run_train,
        "evaluate": run_evaluate,
        "predict": run_predict,
        "predict_single": run_predict_single,
        "compare": run_compare,
    }

    handler = mode_handlers[args.mode]
    handler(args)


if __name__ == "__main__":
    main()
