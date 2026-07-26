"""
transforms.py — Image Preprocessing Pipelines
================================================
Defines separate transform pipelines for training, validation, and testing.

Why this file exists:
    The original notebook defined transforms 3+ times with slight
    variations.  Having a single file makes it easy to add / remove
    augmentations without hunting through the codebase.

Key design decisions:
    • Training transforms include augmentation (flips, rotations,
      colour jitter) to improve model generalisation.
    • Validation / test transforms are deterministic (no randomness)
      so that evaluation metrics are reproducible.
    • ImageNet normalisation is applied because we use pretrained
      ResNet weights that were trained with normalised inputs.
"""

from torchvision import transforms

from src import config


def get_train_transforms(image_size: int = None) -> transforms.Compose:
    """Return the augmentation + preprocessing pipeline for TRAINING images.

    Augmentations used:
        1. Resize to (image_size × image_size)
        2. Random horizontal flip (50 % chance)
        3. Random rotation (±20°)
        4. Colour jitter (brightness & contrast ±20 %)
        5. Convert to tensor
        6. Normalise with ImageNet mean / std

    Args:
        image_size: Target size in pixels.  Defaults to config.IMAGE_SIZE.

    Returns:
        A torchvision Compose object.
    """
    image_size = image_size or config.IMAGE_SIZE

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_val_transforms(image_size: int = None) -> transforms.Compose:
    """Return the preprocessing pipeline for VALIDATION images.

    No augmentation — just resize, tensor conversion, and normalisation so
    that validation metrics are deterministic across runs.

    Args:
        image_size: Target size in pixels.  Defaults to config.IMAGE_SIZE.

    Returns:
        A torchvision Compose object.
    """
    image_size = image_size or config.IMAGE_SIZE

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_test_transforms(image_size: int = None) -> transforms.Compose:
    """Return the preprocessing pipeline for TEST / INFERENCE images.

    Identical to validation transforms — no augmentation.

    Args:
        image_size: Target size in pixels.  Defaults to config.IMAGE_SIZE.

    Returns:
        A torchvision Compose object.
    """
    # Test and validation use the same pipeline
    return get_val_transforms(image_size)
