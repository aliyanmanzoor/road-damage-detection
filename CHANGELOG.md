# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Stage 1.1 — Hugging Face Data Source & Country Filtering (2026-12-03)

#### Changed
- Replaced dead S3 per-country URLs in `src/data/download.py` with Hugging Face `dronefreak/RDD2022` (pinned to commit `d2be3c74e2bb74c43bb11322411a6d70619b888e`, CC BY-SA 4.0) via `huggingface_hub`
- Added `huggingface_hub>=0.20.0` to `requirements.txt` and pinned `hf_repo_id` / `hf_revision` in `configs/base.yaml`
- Added `--countries` CLI option to `scripts/prepare_data.py` and `src/data/download.py` for selective country downloads
- Added `src/data/parse_yolo_raw.py` to parse flattened HF YOLO labels while keeping `parse_voc.py` for VOC XML compatibility
- Saved 3 visual box-check images to `docs/sample_checks/` and updated `README.md` and `docs/DECISIONS_AND_FACTS.md`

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
- Design decisions log (`docs/DECISIONS_AND_FACTS.md`)
- `README.md` with setup instructions and weight-link table
- `.gitignore` for data, weights, and IDE files
- `requirements.txt` with pinned dependencies
- Unit tests (`tests/test_dataset.py`, `tests/test_augment.py`, `tests/test_evaluator.py`)
