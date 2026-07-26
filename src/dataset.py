"""
dataset.py — Custom PyTorch Datasets
======================================
Contains Dataset classes for loading leaf images and their labels from
CSV files, plus helper functions that return ready-to-use DataLoaders.

Why this file exists:
    The original notebook defined the LeafDataset class twice and
    duplicated DataLoader creation code.  This module provides a single,
    robust implementation with error handling for missing images.
"""

import os
import logging

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from src import config
from src.transforms import get_train_transforms, get_val_transforms, get_test_transforms


# ============================================================
# LEAF DATASET (for training & validation — has labels)
# ============================================================

class LeafDataset(Dataset):
    """PyTorch Dataset for leaf images WITH labels (train / val).

    Reads image paths and leaf counts from a pandas DataFrame.  Each
    sample returns a (image_tensor, leaf_count_float) tuple.

    Args:
        dataframe:  DataFrame with at least 'filename' and 'leaf_count' cols.
        image_dir:  Root directory where images are stored.
        transform:  torchvision transform pipeline to apply to each image.
    """

    def __init__(self, dataframe: pd.DataFrame, image_dir: str, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int):
        """Load and return one (image, label) pair.

        Returns:
            image:  Tensor of shape (3, H, W).
            label:  Scalar float tensor with the leaf count.
        """
        row = self.dataframe.iloc[idx]
        image_filename = row["filename"]
        label = row["leaf_count"]

        image_path = os.path.join(self.image_dir, image_filename)

        # --- Error handling for missing / corrupt images ---
        try:
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            logging.warning(f"⚠️  Image not found: {image_path} — returning black image.")
            image = Image.new("RGB", (config.IMAGE_SIZE, config.IMAGE_SIZE), (0, 0, 0))
        except Exception as e:
            logging.warning(f"⚠️  Error loading {image_path}: {e} — returning black image.")
            image = Image.new("RGB", (config.IMAGE_SIZE, config.IMAGE_SIZE), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        # Return label as float (this is a regression task, not classification)
        label = torch.tensor(label, dtype=torch.float32)
        return image, label


# ============================================================
# LEAF TEST DATASET (for inference — no labels)
# ============================================================

class LeafTestDataset(Dataset):
    """PyTorch Dataset for test images WITHOUT labels.

    Used during inference to generate submission predictions.

    Args:
        dataframe:  DataFrame with at least a 'filename' column.
        image_dir:  Root directory where test images are stored.
        transform:  torchvision transform pipeline.
    """

    def __init__(self, dataframe: pd.DataFrame, image_dir: str, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int):
        """Load and return one image (no label).

        Returns:
            image:     Tensor of shape (3, H, W).
            filename:  The original filename string (for submission CSV).
        """
        row = self.dataframe.iloc[idx]
        image_filename = row["filename"]
        image_path = os.path.join(self.image_dir, image_filename)

        try:
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            logging.warning(f"⚠️  Test image not found: {image_path} — returning black image.")
            image = Image.new("RGB", (config.IMAGE_SIZE, config.IMAGE_SIZE), (0, 0, 0))
        except Exception as e:
            logging.warning(f"⚠️  Error loading test image {image_path}: {e}")
            image = Image.new("RGB", (config.IMAGE_SIZE, config.IMAGE_SIZE), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return image, image_filename


# ============================================================
# DATA LOADER FACTORY FUNCTIONS
# ============================================================

def get_data_loaders(
    train_csv: str = None,
    image_dir: str = None,
    batch_size: int = None,
    val_split: float = None,
    seed: int = None,
    num_workers: int = None,
) -> tuple:
    """Create training and validation DataLoaders from the training CSV.

    Steps:
        1. Read train.csv
        2. Split into train / val subsets
        3. Apply appropriate transforms (augmented for train, clean for val)
        4. Wrap in DataLoaders

    Args:
        train_csv:    Path to train.csv.  Defaults to config.TRAIN_CSV.
        image_dir:    Directory containing training images.  Defaults to config.TRAIN_IMAGE_DIR.
        batch_size:   Samples per batch.  Defaults to config.BATCH_SIZE.
        val_split:    Fraction of data for validation.  Defaults to config.VAL_SPLIT.
        seed:         Random seed for the split.  Defaults to config.RANDOM_SEED.
        num_workers:  Parallel data-loading workers.  Defaults to config.NUM_WORKERS.

    Returns:
        (train_loader, val_loader, train_df, val_df)
    """
    train_csv = train_csv or config.TRAIN_CSV
    image_dir = image_dir or config.TRAIN_IMAGE_DIR
    batch_size = batch_size or config.BATCH_SIZE
    val_split = val_split or config.VAL_SPLIT
    seed = seed or config.RANDOM_SEED
    num_workers = num_workers if num_workers is not None else config.NUM_WORKERS

    # --- 1. Read CSV ---
    full_df = pd.read_csv(train_csv)
    logging.info(f"📊 Loaded {len(full_df)} samples from {train_csv}")

    # --- 2. Train / Val split ---
    train_df, val_df = train_test_split(
        full_df, test_size=val_split, random_state=seed
    )
    logging.info(f"   ├── Training:   {len(train_df)} samples")
    logging.info(f"   └── Validation: {len(val_df)} samples")

    # --- 3. Create Datasets with appropriate transforms ---
    train_dataset = LeafDataset(train_df, image_dir, transform=get_train_transforms())
    val_dataset = LeafDataset(val_df, image_dir, transform=get_val_transforms())

    # --- 4. Wrap in DataLoaders ---
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,               # Shuffle training data every epoch
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,              # No shuffle for validation
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
    )

    return train_loader, val_loader, train_df, val_df


def get_test_loader(
    test_csv: str = None,
    image_dir: str = None,
    batch_size: int = None,
    num_workers: int = None,
) -> tuple:
    """Create a DataLoader for the test set (no labels).

    Args:
        test_csv:    Path to test.csv.  Defaults to config.TEST_CSV.
        image_dir:   Root directory for test images.  Defaults to config.TEST_IMAGE_DIR.
        batch_size:  Samples per batch.  Defaults to config.BATCH_SIZE.
        num_workers: Parallel workers.  Defaults to config.NUM_WORKERS.

    Returns:
        (test_loader, test_df)
    """
    test_csv = test_csv or config.TEST_CSV
    image_dir = image_dir or config.TEST_IMAGE_DIR
    batch_size = batch_size or config.BATCH_SIZE
    num_workers = num_workers if num_workers is not None else config.NUM_WORKERS

    test_df = pd.read_csv(test_csv)
    logging.info(f"📊 Loaded {len(test_df)} test samples from {test_csv}")

    test_dataset = LeafTestDataset(test_df, image_dir, transform=get_test_transforms())

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
    )

    return test_loader, test_df
