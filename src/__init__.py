"""
Leaf Estimation Project — src package
======================================
This package contains all modules for leaf count prediction using
pretrained CNN models (ResNet, EfficientNet, MobileNet, ConvNeXt).

Modules:
    config              — Hyperparameters, paths, model registry, and global settings
    dataset             — Custom PyTorch Dataset classes for leaf images
    transforms          — Image preprocessing and augmentation pipelines
    model               — Multi-architecture model factory and checkpoint utilities
    checkpoint_manager  — Professional checkpoint save/load/resume system
    train               — Training and validation loop functions
    evaluate            — Model evaluation on validation data
    predict             — Single-image and batch inference
    metrics             — Evaluation metrics and plotting utilities
    experiment_tracker  — Experiment metadata saving and cross-model comparison
    utils               — Helpers (seeding, logging, directory setup)
"""
