"""
config.py — Central Configuration
===================================
This file is the SINGLE SOURCE OF TRUTH for every tunable setting in the
project.  Instead of hardcoding values like learning rate or batch size
throughout the codebase, we define them here once and import them wherever
needed.

Why this file exists:
    • Makes it trivial to run experiments with different settings.
    • Prevents bugs caused by mismatched values across files.
    • Keeps Google Colab and local paths in one place.

Multi-architecture support:
    All output paths (checkpoints, logs, plots, predictions) are now
    automatically namespaced by MODEL_NAME.  When MODEL_NAME is changed
    (e.g. via CLI --model_name), call ``update_model_paths()`` to
    recompute every derived path constant in this module.
"""

import os
import torch


# ============================================================
# 1. DEVICE CONFIGURATION — Automatically picks GPU if available
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. ENVIRONMENT DETECTION — Are we running inside Google Colab?
# ============================================================
def is_colab() -> bool:
    """Return True when running inside Google Colab."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


IN_COLAB = is_colab()


# ============================================================
# 3. SUPPORTED MODEL ARCHITECTURES
#    Registry of all architectures the pipeline can train.
#    Each entry maps a CLI-friendly name to metadata used by
#    model.py and transforms.py.
# ============================================================

MODEL_REGISTRY = {
    "resnet18": {
        "family": "resnet",
        "description": "ResNet-18 — lightweight, fast baseline",
        "default_image_size": 224,
    },
    "resnet50": {
        "family": "resnet",
        "description": "ResNet-50 — deeper, higher capacity",
        "default_image_size": 224,
    },
    "efficientnet_b0": {
        "family": "efficientnet",
        "description": "EfficientNet-B0 — efficient scaling",
        "default_image_size": 224,
    },
    "mobilenet_v3_small": {
        "family": "mobilenet",
        "description": "MobileNet-V3-Small — mobile-friendly",
        "default_image_size": 224,
    },
    "convnext_tiny": {
        "family": "convnext",
        "description": "ConvNeXt-Tiny — modern CNN architecture",
        "default_image_size": 224,
    },
}

SUPPORTED_MODELS = list(MODEL_REGISTRY.keys())


# ============================================================
# 4. PATH CONFIGURATION
#    Paths change depending on whether we're on Colab or local.
# ============================================================

# --- Project root (this file lives in  <project_root>/src/) ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if IN_COLAB:
    # On Colab: dataset is extracted to /content/
    DATASET_PATH = "/content/leaf_estimation_dataset"
    ZIP_PATH = "/content/drive/MyDrive/leaf_estimation_dataset.zip"
else:
    # Locally: dataset lives inside the project's data/ folder
    DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "leaf_estimation_dataset")
    ZIP_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "leaf_estimation_dataset.zip")

# CSV file locations (inside the extracted dataset)
TRAIN_CSV = os.path.join(DATASET_PATH, "train.csv")
TEST_CSV = os.path.join(DATASET_PATH, "test.csv")

# Image directories
TRAIN_IMAGE_DIR = os.path.join(DATASET_PATH, "train")
TEST_IMAGE_DIR = DATASET_PATH  # test images referenced relative to dataset root


# ============================================================
# 5. HYPERPARAMETERS — Tune these for experiments
# ============================================================

# Model architecture — must be a key in MODEL_REGISTRY
MODEL_NAME: str = "resnet18"

# Use pretrained ImageNet weights for transfer learning
PRETRAINED: bool = True

# Input image size (all supported architectures work well at 224×224)
IMAGE_SIZE: int = 224

# Training hyperparameters
BATCH_SIZE: int = 32
LEARNING_RATE: float = 0.0005
NUM_EPOCHS: int = 20
WEIGHT_DECAY: float = 1e-4          # L2 regularisation

# Train / Validation split ratio
VAL_SPLIT: float = 0.2              # 20 % of training data for validation

# Data loading
NUM_WORKERS: int = 2
PIN_MEMORY: bool = torch.cuda.is_available()

# Early stopping — stop training if val loss doesn't improve
EARLY_STOPPING_PATIENCE: int = 5

# Learning-rate scheduler — reduce LR when val loss plateaus
LR_SCHEDULER_PATIENCE: int = 3
LR_SCHEDULER_FACTOR: float = 0.5    # multiply LR by this on plateau

# Reproducibility
RANDOM_SEED: int = 42


# ============================================================
# 6. IMAGENET NORMALISATION VALUES
#    These are REQUIRED when using pretrained weights.
# ============================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 7. MODEL-AWARE OUTPUT PATHS
#    All output directories are namespaced by MODEL_NAME so that
#    experiments for different architectures never overwrite each
#    other.  Call ``update_model_paths()`` after changing MODEL_NAME.
# ============================================================

def get_model_paths(model_name: str) -> dict:
    """Return a dict of all output paths for a given model architecture.

    This is the single source of truth for where checkpoints, logs,
    plots, and predictions are stored.  Every path is scoped under
    a model-specific subdirectory.

    Args:
        model_name: Architecture key (e.g. "resnet18", "efficientnet_b0").

    Returns:
        Dictionary with keys:
            saved_models_dir, best_model, last_model, checkpoints_dir,
            outputs_dir, log_dir, plot_dir, predictions_dir, experiments_dir
    """
    return {
        # --- Model checkpoints ---
        "saved_models_dir": os.path.join(PROJECT_ROOT, "saved_models", model_name),
        "best_model":       os.path.join(PROJECT_ROOT, "saved_models", model_name, "best_model.pth"),
        "last_model":       os.path.join(PROJECT_ROOT, "saved_models", model_name, "last_model.pth"),
        "checkpoints_dir":  os.path.join(PROJECT_ROOT, "saved_models", model_name, "checkpoints"),
        # --- Outputs (logs, plots, predictions) ---
        "outputs_dir":      os.path.join(PROJECT_ROOT, "outputs", model_name),
        "log_dir":          os.path.join(PROJECT_ROOT, "outputs", model_name, "logs"),
        "plot_dir":         os.path.join(PROJECT_ROOT, "outputs", model_name, "plots"),
        "predictions_dir":  os.path.join(PROJECT_ROOT, "outputs", model_name, "predictions"),
        # --- Experiment tracking ---
        "experiments_dir":  os.path.join(PROJECT_ROOT, "experiments"),
    }


def update_model_paths() -> None:
    """Recompute all module-level path constants from the current MODEL_NAME.

    Call this after changing ``config.MODEL_NAME`` (e.g. via CLI override)
    so that every module that reads ``config.BEST_MODEL_PATH``,
    ``config.PLOT_DIR``, etc. gets the correct model-specific path.

    This is the key mechanism that makes the entire codebase model-aware
    without touching individual modules — they all read config constants
    which are recomputed here.
    """
    global SAVED_MODELS_DIR, BEST_MODEL_PATH, LAST_MODEL_PATH, CHECKPOINTS_DIR
    global OUTPUTS_DIR, PREDICTIONS_DIR, LOG_DIR, PLOT_DIR, EXPERIMENTS_DIR

    paths = get_model_paths(MODEL_NAME)

    SAVED_MODELS_DIR = paths["saved_models_dir"]
    BEST_MODEL_PATH  = paths["best_model"]
    LAST_MODEL_PATH  = paths["last_model"]
    CHECKPOINTS_DIR  = paths["checkpoints_dir"]
    OUTPUTS_DIR      = paths["outputs_dir"]
    LOG_DIR          = paths["log_dir"]
    PLOT_DIR         = paths["plot_dir"]
    PREDICTIONS_DIR  = paths["predictions_dir"]
    EXPERIMENTS_DIR  = paths["experiments_dir"]


# --- Initialise paths for the default MODEL_NAME ---
# These module-level constants are what every other module imports.
# They are recomputed by update_model_paths() when MODEL_NAME changes.
_default_paths = get_model_paths(MODEL_NAME)

SAVED_MODELS_DIR = _default_paths["saved_models_dir"]
BEST_MODEL_PATH  = _default_paths["best_model"]
LAST_MODEL_PATH  = _default_paths["last_model"]
CHECKPOINTS_DIR  = _default_paths["checkpoints_dir"]
OUTPUTS_DIR      = _default_paths["outputs_dir"]
LOG_DIR          = _default_paths["log_dir"]
PLOT_DIR         = _default_paths["plot_dir"]
PREDICTIONS_DIR  = _default_paths["predictions_dir"]
EXPERIMENTS_DIR  = _default_paths["experiments_dir"]
