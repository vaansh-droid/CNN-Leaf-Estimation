# 🌿 Leaf Count Estimation — Multi-Architecture CNN Framework

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular deep learning framework for **predicting leaf counts from plant images** using transfer learning. Supports training, evaluation, and comparison of multiple CNN architectures through a single unified pipeline.

> Originally developed as a research notebook during an internship at **IIT Roorkee**, then refactored into a reusable multi-architecture framework with experiment tracking, checkpoint management, and structured comparison tooling.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Pipeline Overview](#pipeline-overview)
- [Supported Architectures](#supported-architectures)
- [Experiment Results](#experiment-results)
- [Results — EfficientNet-B0](#results--efficientnet-b0)
- [Additional Experiment Visualizations](#additional-experiment-visualizations)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Prediction](#prediction)
  - [Multi-Model Training](#multi-model-training)
  - [Experiment Comparison](#experiment-comparison)
- [Configuration](#configuration)
- [Experiment Tracking](#experiment-tracking)
- [Known Limitations](#known-limitations)
- [Future Work](#future-work)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

---

## Problem Statement

Leaf counting is a core task in plant phenotyping — it serves as a proxy for plant health, growth stage, and yield potential. This project frames it as a regression problem: given a plant image, predict the number of visible leaves.

**Dataset:** 2,976 training + 744 test images across multiple crop types (mustard, wheat, okra, and others). Leaf counts range from 1 to 40 per image.

---

## Pipeline Overview

```mermaid
flowchart TD
    A[Dataset] --> B[Preprocessing & Augmentation]
    B --> C[Model Selection]
    C --> D[Training with Early Stopping]
    D --> E[Evaluation — MAE / RMSE / R²]
    E --> F[Experiment Tracking — JSON + CSV]
    F --> G[Cross-Model Comparison]
```

---

## Supported Architectures

| Architecture | Key Characteristic | Parameters (approx.) |
|---|---|---|
| `resnet18` | Fast, lightweight baseline | 11M |
| `resnet50` | Deeper backbone, higher capacity | 25M |
| `efficientnet_b0` | Compound scaling, strong accuracy/size tradeoff | 5M |
| `mobilenet_v3_small` | Optimised for speed and efficiency | 2.5M |
| `convnext_tiny` | Modern pure-CNN (2022), no attention layers | 28M |

Each backbone is loaded with pretrained ImageNet weights. The classification head is replaced with a single linear output for regression.

---

## Experiment Results

Results on the held-out validation split (80/20 train/val). All models trained with Adam, L1 loss, `lr=0.0005`, `batch_size=32`, early stopping patience of 7.

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Best Epoch |
|---|---|---|---|---|
| **EfficientNet-B0** | **0.1714** | **0.2301** | **0.9986** | 23 |
| ResNet-50 | 0.2240 | 0.4636 | 0.9944 | 25 |
| MobileNet-V3-Small | 0.2490 | 0.3490 | 0.9968 | 24 |
| ConvNeXt-Tiny | 0.2605 | 1.1151 | 0.9674 | 24 |

> **MAE**: Mean Absolute Error (leaves). **RMSE**: Root Mean Square Error. **R²**: Coefficient of determination.  
> Full experiment metadata (hyperparameters, timestamps, checkpoint paths) is stored in [`experiments/`](experiments/).

---

## Results — EfficientNet-B0

The following figures are the actual evaluation outputs for **EfficientNet-B0**, the best-performing architecture (MAE 0.1714, R² 0.9986). Each plot is generated automatically by `python main.py --mode evaluate` and captures a different diagnostic dimension of model quality.

---

**Training History**

The training and validation loss curves show how the model converged over epochs. Healthy convergence is characterised by both curves decreasing smoothly and tracking closely — a large gap between them indicates overfitting. Early stopping halted training at epoch 23 when validation loss stopped improving, preventing unnecessary computation and potential overfitting.

![EfficientNet-B0 Training History](assets/results/efficientnet_b0/training_history.png)

---

**Predicted vs. Actual Leaf Count**

This scatter plot compares model predictions against ground-truth leaf counts on the validation set. Each point is one image; the dashed red line represents perfect prediction (predicted = actual). Points clustered tightly along this diagonal indicate high accuracy. The dense concentration along the diagonal confirms that EfficientNet-B0 generalises well across the full leaf-count range present in the dataset.

![EfficientNet-B0 Predicted vs Actual](assets/results/efficientnet_b0/predictions_scatter.png)

---

**Error Distribution**

The error distribution shows the histogram of residuals (predicted − actual) across all validation samples. A well-calibrated regression model should produce a narrow, approximately Gaussian distribution centred at zero with no heavy tails. The distribution here confirms that EfficientNet-B0 produces small, roughly symmetric errors — consistent with the low MAE (0.1714) and RMSE (0.2301) reported in the metrics table.

![EfficientNet-B0 Error Distribution](assets/results/efficientnet_b0/error_distribution.png)

---

## Additional Experiment Visualizations

Equivalent evaluation figures — training history, predicted vs. actual scatter, and error distribution — were generated for every supported architecture. They are stored in the `assets/results/` directory and can be browsed directly in the repository.

| Model | Figures |
|---|---|
| ResNet-18 | [`assets/results/resnet18/`](assets/results/resnet18/) |
| ResNet-50 | [`assets/results/resnet50/`](assets/results/resnet50/) |
| EfficientNet-B0 | [`assets/results/efficientnet_b0/`](assets/results/efficientnet_b0/) |
| MobileNet-V3-Small | [`assets/results/mobilenet_v3_small/`](assets/results/mobilenet_v3_small/) |
| ConvNeXt-Tiny | [`assets/results/convnext_tiny/`](assets/results/convnext_tiny/) |

Each directory contains `training_history.png`, `predictions_scatter.png`, and `error_distribution.png`.

---

## Repository Structure

```
CNN-Leaf-Estimation/
│
├── assets/
│   └── results/                        # Committed evaluation figures for all architectures
│       ├── efficientnet_b0/
│       ├── resnet18/
│       ├── resnet50/
│       ├── mobilenet_v3_small/
│       └── convnext_tiny/
│
├── data/                               # Dataset (not committed — see Dataset Setup)
│   ├── raw/                            # Place leaf_estimation_dataset.zip here
│   └── processed/                      # Extracted dataset (auto-created)
│
├── notebooks/
│   └── experimentation.ipynb           # Colab-compatible walkthrough notebook
│
├── src/
│   ├── __init__.py
│   ├── config.py                       # Central configuration — all hyperparameters & paths
│   ├── dataset.py                      # LeafDataset and DataLoader factory functions
│   ├── transforms.py                   # Train / val / test image preprocessing pipelines
│   ├── model.py                        # Multi-architecture model factory
│   ├── checkpoint_manager.py           # Three-tier checkpoint save / load / resume system
│   ├── train.py                        # Training loop with early stopping & LR scheduling
│   ├── evaluate.py                     # Validation evaluation, metrics, plots
│   ├── predict.py                      # Single-image and batch inference
│   ├── metrics.py                      # MAE, RMSE, R² + visualisation functions
│   ├── experiment_tracker.py           # Per-model JSON logging + cross-model summary
│   └── utils.py                        # Seeding, logging, directory setup, dataset extraction
│
├── experiments/                        # Experiment metadata — committed as documentation
│   ├── resnet50_experiment.json
│   ├── efficientnet_b0_experiment.json
│   ├── mobilenet_v3_small_experiment.json
│   ├── convnext_tiny_experiment.json
│   ├── experiment_summary.json
│   └── experiment_summary.csv
│
├── saved_models/                       # Trained checkpoints (not committed)
│   └── <model_name>/
│       ├── best_model.pth
│       ├── last_model.pth
│       └── checkpoints/
│
├── outputs/                            # Plots, logs, predictions (not committed)
│   └── <model_name>/
│       ├── plots/
│       ├── logs/
│       └── predictions/
│
├── check_env.py                        # Environment verification script
├── main.py                             # CLI entry point
├── train_all_models.py                 # Sequential multi-architecture training script
├── requirements.txt
└── README.md
```

---

## Installation

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/CNN-Leaf-Estimation.git
cd CNN-Leaf-Estimation

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify your environment
python check_env.py
```

### Google Colab

```python
!pip install -q torch torchvision Pillow tqdm scikit-learn matplotlib seaborn pandas
```

---

## Dataset Setup

1. Place `leaf_estimation_dataset.zip` in `data/raw/`.
2. The project auto-extracts on first run, or extract manually:

```bash
unzip data/raw/leaf_estimation_dataset.zip -d data/processed/
```

Expected structure after extraction:

```
data/processed/leaf_estimation_dataset/
├── train/
│   ├── mustard/d01/mustard_d01_000.png
│   └── ...
├── test/
│   └── images/img_XXXXXX.png
├── train.csv
└── test.csv
```

---

## Usage

### Training

```bash
# Train a single architecture
python main.py --mode train --model_name efficientnet_b0

# Override hyperparameters at the command line
python main.py --mode train \
    --model_name efficientnet_b0 \
    --epochs 30 \
    --lr 0.0005 \
    --batch_size 32 \
    --patience 7

# Resume an interrupted run
python main.py --mode train --model_name efficientnet_b0 --resume
```

Training saves three checkpoint types: `best_model.pth` (best val loss), `last_model.pth` (every epoch, for resume), and versioned snapshots under `checkpoints/`. All outputs are scoped to `outputs/<model_name>/` so experiments never overwrite each other.

### Evaluation

```bash
# Evaluate on the validation set
python main.py --mode evaluate --model_name efficientnet_b0

# Use a specific checkpoint
python main.py --mode evaluate \
    --model_name efficientnet_b0 \
    --checkpoint saved_models/efficientnet_b0/best_model.pth
```

**Outputs:** MAE / RMSE / R² to console, three diagnostic plots to `outputs/<model_name>/plots/`, and an experiment JSON to `experiments/`.

### Prediction

```bash
# Generate a submission CSV for the test set
python main.py --mode predict --model_name efficientnet_b0

# Predict for a single image
python main.py --mode predict_single \
    --model_name efficientnet_b0 \
    --image path/to/leaf.png
```

### Multi-Model Training

```bash
# Train all supported architectures sequentially
python train_all_models.py

# With custom settings
python train_all_models.py --epochs 25 --batch_size 32 --lr 0.0005 --patience 7
```

### Experiment Comparison

```bash
python main.py --mode compare
```

Reads `experiments/experiment_summary.json` and prints a table ranked by MAE:

```
================================================================================
📊 EXPERIMENT COMPARISON
================================================================================
Model                      MAE     RMSE       R²   Epochs   Best         LR  Batch
--------------------------------------------------------------------------------
efficientnet_b0         0.1714   0.2301   0.9986       23     23    0.0005     32
resnet50                0.2240   0.4636   0.9944       25     25    0.0005     32
mobilenet_v3_small      0.2490   0.3490   0.9968       24     24    0.0005     32
convnext_tiny           0.2605   1.1151   0.9674       24     24    0.0005     32
================================================================================
```


---

## Configuration

All settings live in [`src/config.py`](src/config.py). Change once, applies everywhere. CLI flags override config values without editing the file.

| Parameter | Default | Description |
|---|---|---|
| `MODEL_NAME` | `resnet18` | Architecture — any key from `SUPPORTED_MODELS` |
| `BATCH_SIZE` | `32` | Samples per mini-batch |
| `LEARNING_RATE` | `0.0005` | Adam initial learning rate |
| `NUM_EPOCHS` | `20` | Maximum training epochs |
| `IMAGE_SIZE` | `224` | Input resolution (all architectures support 224×224) |
| `VAL_SPLIT` | `0.2` | Fraction of training data held out for validation |
| `EARLY_STOPPING_PATIENCE` | `5` | Epochs without improvement before stopping |
| `LR_SCHEDULER_PATIENCE` | `3` | Epochs before ReduceLROnPlateau reduces the LR |
| `LR_SCHEDULER_FACTOR` | `0.5` | LR multiplier on plateau |
| `WEIGHT_DECAY` | `1e-4` | L2 regularisation |
| `RANDOM_SEED` | `42` | Seed for Python, NumPy, and PyTorch |

---

## Experiment Tracking

Every evaluation run automatically saves a JSON file to `experiments/`:

```json
{
  "model_name": "efficientnet_b0",
  "timestamp": "2025-...",
  "metrics": { "mae": 0.1714, "rmse": 0.2301, "r2": 0.9986 },
  "epochs_trained": 23,
  "best_epoch": 23,
  "hyperparameters": {
    "learning_rate": 0.0005,
    "batch_size": 32,
    ...
  }
}
```

`experiment_tracker.py` also aggregates these into:
- `experiments/experiment_summary.json` — full JSON array for all experiments
- `experiments/experiment_summary.csv` — spreadsheet-friendly comparison

Both files are committed to the repository to document benchmarking results.

---

## Known Limitations

- **Single dataset** — trained on one leaf estimation dataset. Generalisation to other plant datasets may require fine-tuning.
- **No segmentation pre-step** — the model counts leaves directly from full images; isolating leaf regions first may improve accuracy.
- **ConvNeXt-Tiny RMSE** — shows noticeably higher RMSE (1.1151) despite reasonable MAE, suggesting occasional large errors on difficult images.
- **Fixed image size** — all architectures use 224×224 input. Higher resolution may help for densely packed leaves.

---

## Future Work

- [ ] **Grad-CAM visualisation** — inspect which image regions influence predictions
- [ ] **CutMix / MixUp augmentation** — regularisation for better generalisation
- [ ] **K-fold cross-validation** — more robust model comparison
- [ ] **ONNX export** — deploy on edge devices or serve via API
- [ ] **Attention mechanisms** — CBAM or SE blocks to focus on leaf regions
- [ ] **Hyperparameter search** — Optuna-based automated HPO
- [ ] **Web demo** — Gradio or Streamlit app for interactive prediction

---

## Citation

```bibtex
@misc{cnn-leaf-estimation,
  author = {Vansh},
  title  = {Leaf Count Estimation — Multi-Architecture CNN Framework},
  year   = {2024},
  note   = {Originally developed during research at IIT Roorkee.},
  url    = {https://github.com/<your-username>/CNN-Leaf-Estimation}
}
```

---

## Acknowledgements

- **Dataset** — Leaf estimation dataset with multi-crop plant images
- **Pretrained weights** — ImageNet (via torchvision)
- **Original research context** — IIT Roorkee internship project
- **Framework** — PyTorch + torchvision
