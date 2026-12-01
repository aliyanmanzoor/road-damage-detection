# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Stage 1 — Scaffolding & Data Pipeline (2026-11-30)

#### Added
- Repository structure with modular `src/` package
- Configuration files (`configs/base.yaml`, per-model configs)
- Data download script for RDD2022 (`src/data/download.py`)
- Pascal VOC XML parser (`src/data/parse_voc.py`)
- Train/val/test splitter with US hold-out (`src/data/split.py`)
- Image cleaning and letterbox resizing (`src/data/clean.py`)
- Albumentations augmentation pipeline (`src/data/augment.py`)
- PyTorch Dataset class (`src/data/dataset_voc.py`)
- YOLO format converter (`src/data/prepare_yolo.py`)
- End-to-end data preparation script (`scripts/prepare_data.py`)
- Unified evaluator with mAP and per-class P/R/F1 (`src/engine/evaluator.py`)
- Checkpoint save / load / resume utilities (`src/engine/trainer.py`)
- Visualization helpers (`src/utils/vis.py`)
- CSV logger (`src/utils/logger.py`)
- Seed-everything utility (`src/utils/seed.py`)
- Design decisions log (`docs/DECISIONS.md`)
- `README.md` with setup instructions and weight-link table
- `.gitignore` for data, weights, and IDE files
- `requirements.txt` with pinned dependencies
- Unit tests (`tests/test_dataset.py`, `tests/test_augment.py`, `tests/test_evaluator.py`)
