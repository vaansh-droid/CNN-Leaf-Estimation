"""
check_env.py — Environment Verification
=========================================
Run this script before training to confirm that all dependencies
are installed and the dataset is in the expected location.

Usage:
    python check_env.py
"""

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Device: CPU")

# Confirm all required architectures are available in torchvision
from torchvision import models
print("\nArchitecture availability:")
for name in ["resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small", "convnext_tiny"]:
    try:
        getattr(models, name)
        print(f"  {name}: OK")
    except AttributeError:
        print(f"  {name}: NOT AVAILABLE (torchvision >= 0.15 required)")

# Check dataset
import os
dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed", "leaf_estimation_dataset")
train_csv = os.path.join(dataset_path, "train.csv")
print(f"\nDataset path: {dataset_path}")
print(f"Dataset found: {os.path.isdir(dataset_path)}")
print(f"train.csv found: {os.path.isfile(train_csv)}")
if os.path.isfile(train_csv):
    import pandas as pd
    df = pd.read_csv(train_csv)
    print(f"Training samples: {len(df)}")
