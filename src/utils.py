"""
utils.py — Helper Utilities
============================
General-purpose functions that don't belong to any one module:
    • Directory setup (model-aware)
    • ZIP extraction
    • Random seed setting for reproducibility
    • Logging configuration (model-aware)
    • Google Colab / device helpers

Why this file exists:
    These small helpers are used across many modules.  Centralising them
    avoids copy-paste and keeps other files focused on their primary job.

Multi-architecture note:
    ``setup_directories()`` and ``setup_logging()`` now create and write
    to model-specific subdirectories based on ``config.MODEL_NAME``.
"""

import os
import random
import logging
import zipfile

import numpy as np
import torch

from src import config


# ============================================================
# DIRECTORY SETUP (model-aware)
# ============================================================

def setup_directories() -> None:
    """Create all output directories if they don't already exist.

    Creates model-specific subdirectories under ``saved_models/<model>/``
    and ``outputs/<model>/`` so that experiments for different
    architectures never interfere with each other.

    Call this once at the start of training or prediction so that
    file-save operations never fail due to missing folders.
    """
    # Model-specific output paths (from config, already namespaced)
    model_dirs = [
        config.SAVED_MODELS_DIR,
        config.CHECKPOINTS_DIR,
        config.PREDICTIONS_DIR,
        config.LOG_DIR,
        config.PLOT_DIR,
        config.EXPERIMENTS_DIR,
    ]

    # Data directories (model-independent)
    data_dirs = [
        os.path.join(config.PROJECT_ROOT, "data", "raw"),
        os.path.join(config.PROJECT_ROOT, "data", "processed"),
        os.path.join(config.PROJECT_ROOT, "data", "sample"),
    ]

    for directory in model_dirs + data_dirs:
        os.makedirs(directory, exist_ok=True)

    logging.info(
        f"✅ All output directories are ready for model '{config.MODEL_NAME}'."
    )


# ============================================================
# DATASET EXTRACTION
# ============================================================

def extract_dataset(zip_path: str = None, extract_path: str = None) -> str:
    """Extract a ZIP dataset to a target directory.

    Args:
        zip_path:     Path to the .zip file.  Defaults to config.ZIP_PATH.
        extract_path: Where to extract.  Defaults to the parent of config.DATASET_PATH.

    Returns:
        The path to the extracted dataset folder.

    Raises:
        FileNotFoundError: If the ZIP file doesn't exist.
    """
    zip_path = zip_path or config.ZIP_PATH
    extract_path = extract_path or os.path.dirname(config.DATASET_PATH)

    if not os.path.isfile(zip_path):
        raise FileNotFoundError(
            f"Dataset ZIP not found at: {zip_path}\n"
            f"Please place 'leaf_estimation_dataset.zip' in data/raw/ "
            f"or update ZIP_PATH in config.py."
        )

    logging.info(f"📦 Extracting {zip_path} → {extract_path} …")
    os.makedirs(extract_path, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_path)

    logging.info("✅ Dataset extracted successfully.")
    return extract_path


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = None) -> None:
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Integer seed value.  Defaults to config.RANDOM_SEED.
    """
    seed = seed or config.RANDOM_SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # These flags trade a tiny bit of speed for exact reproducibility
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    logging.info(f"🎲 Random seed set to {seed} for reproducibility.")


# ============================================================
# LOGGING (model-aware)
# ============================================================

def setup_logging(log_dir: str = None, log_filename: str = None) -> None:
    """Configure Python logging to write to both console and a log file.

    The log file is saved to the model-specific logs directory:
        ``outputs/<model_name>/logs/training.log``

    This ensures logs from different model experiments don't mix.

    Args:
        log_dir:      Directory for the log file.  Defaults to config.LOG_DIR.
        log_filename:  Name of the log file.  Defaults to 'training.log'.
    """
    log_dir = log_dir or config.LOG_DIR
    log_filename = log_filename or "training.log"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_filename)

    # Create a formatter
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Clear existing handlers to avoid duplicates when switching models
    # or calling setup_logging multiple times.
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)
    root_logger.addHandler(console_handler)

    # File handler (appends to the model-specific log)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)
    root_logger.addHandler(file_handler)

    logging.info(f"📝 Logging initialised.  Log file: {log_path}")


# ============================================================
# DEVICE HELPER
# ============================================================

def get_device() -> torch.device:
    """Return the best available device (CUDA → CPU) and log the choice."""
    device = config.DEVICE
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        logging.info(f"🚀 Using GPU: {gpu_name}")
    else:
        logging.info("💻 Using CPU (no GPU detected).")
    return device
