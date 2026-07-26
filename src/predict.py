"""
predict.py — Single Image & Batch Prediction
===============================================
Functions for running inference with a trained model:
    • Predict leaf count for a single image file.
    • Batch predict on the test set.
    • Generate a submission CSV.

Why this file exists:
    The original notebook had prediction code mixed into the training
    cells.  This module provides clean, reusable functions you can
    call from main.py, a notebook, or even a web API.
"""

import os
import logging
from typing import List

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.transforms import get_test_transforms


# ============================================================
# SINGLE IMAGE PREDICTION
# ============================================================

def predict_single_image(
    model: nn.Module,
    image_path: str,
    device: torch.device = None,
    image_size: int = None,
) -> float:
    """Predict the leaf count for a single image.

    Args:
        model:      Trained model (already on the correct device).
        image_path: Path to the image file (PNG, JPG, etc.).
        device:     CPU or CUDA.  Defaults to config.DEVICE.
        image_size: Image resize target.  Defaults to config.IMAGE_SIZE.

    Returns:
        Predicted leaf count as a float (you may want to round it).

    Raises:
        FileNotFoundError: If the image doesn't exist.
    """
    device = device or config.DEVICE
    image_size = image_size or config.IMAGE_SIZE

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # --- Load and preprocess the image ---
    transform = get_test_transforms(image_size)
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)  # Add batch dim

    # --- Run inference ---
    model.eval()
    with torch.no_grad():
        prediction = model(image_tensor).item()

    # Leaf count can't be negative — clip to 0
    prediction = max(0.0, prediction)

    logging.info(
        f"🌿 Prediction for '{os.path.basename(image_path)}': "
        f"{prediction:.2f} leaves (rounded: {round(prediction)})"
    )
    return prediction


# ============================================================
# BATCH PREDICTION (on test DataLoader)
# ============================================================

def predict_batch(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device = None,
) -> tuple:
    """Run predictions on an entire test DataLoader.

    Args:
        model:       Trained model.
        test_loader: DataLoader returning (image_tensor, filename).
        device:      CPU or CUDA.

    Returns:
        (predictions, filenames) — both are lists.
    """
    device = device or config.DEVICE
    model.eval()

    all_predictions: List[float] = []
    all_filenames: List[str] = []

    progress_bar = tqdm(test_loader, desc="Predicting", ncols=100)

    with torch.no_grad():
        for images, filenames in progress_bar:
            images = images.to(device)
            outputs = model(images).squeeze()

            # Handle single-item batch
            if outputs.dim() == 0:
                preds = [max(0, round(outputs.item()))]
            else:
                preds = [max(0, round(p)) for p in outputs.cpu().tolist()]

            all_predictions.extend(preds)
            all_filenames.extend(filenames)

    logging.info(f"✅ Batch prediction complete: {len(all_predictions)} images processed.")
    return all_predictions, all_filenames


# ============================================================
# SUBMISSION CSV GENERATION
# ============================================================

def generate_submission(
    model: nn.Module,
    test_loader: DataLoader,
    output_path: str = None,
    device: torch.device = None,
) -> str:
    """Generate a submission CSV from test set predictions.

    The CSV has columns: 'filename' and 'predicted_leaf_count'.

    Args:
        model:       Trained model.
        test_loader: Test DataLoader (from dataset.get_test_loader).
        output_path: Where to save the CSV.  Defaults to outputs/predictions/.
        device:      CPU or CUDA.

    Returns:
        Path to the saved submission CSV.
    """
    device = device or config.DEVICE
    output_path = output_path or os.path.join(config.PREDICTIONS_DIR, "submission.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Run batch predictions
    predictions, filenames = predict_batch(model, test_loader, device)

    # Create DataFrame and save
    submission_df = pd.DataFrame({
        "filename": filenames,
        "predicted_leaf_count": predictions,
    })
    submission_df.to_csv(output_path, index=False)

    logging.info(f"📄 Submission saved: {output_path}  ({len(submission_df)} rows)")
    return output_path
