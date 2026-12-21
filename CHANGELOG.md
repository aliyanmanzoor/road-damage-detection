# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Isolate Tests from `results/` (2026-12-21)

**Fixed**
- Updated `test_eval_only_auto_loads_latest_checkpoint_and_errors_if_missing` in `tests/test_stage6.py` to monkeypatch `scripts.train.PROJECT_ROOT` to `tmp_path` so running `pytest` never overwrites `results/metrics/baseline_cnn_metrics.csv`
- Added session-level guard fixture in `tests/conftest.py` that fails the suite if any tracked file under `results/` is modified during test execution

### Final polish and verification (2026-12-19)

**Added**
- `app/weights/yolov8s_best.pt` so the demo runs straight from a clone
- `pytest` in `requirements.txt` so the test command works on a fresh install

**Changed**
- `README.md` rewritten: results for all three models, limitations, challenges and a checkpoints link on Google Drive

**Verified**
- Fresh clone on a clean Python 3.11 environment: 29 tests pass and the weights file is present

### Stage 7A.1 — Streamlit UI Redesign (2026-12-18)

#### Changed
- Updated `.streamlit/config.toml` with warm off-white palette (`#FAF8F5`), ink text (`#1B2430`), teal accent (`#0F766E`), and `client.toolbarMode = "minimal"`
- Redesigned `app/ui.py` and `app/app.py`: increased top padding (`3.75rem`) so the header is never clipped, centered `1100px` layout, right-aligned `YOLOv8s · CPU` tag, clean dropzone card + teal `Browse files` button, grouped sidebar labels (`Detection`, `Display`, `Model`) with helper text, styled `Model results` comparison table (bold best per column), and updated `About` tab
- Updated `tests/test_app.py` to mock missing weights cleanly even when `app/weights/yolov8s_best.pt` is present locally

### Stage 7A — Streamlit Demo App (2026-12-16)

#### Added
- `app/app.py`, `app/inference.py`, `app/ui.py`, `app/requirements.txt`, `.streamlit/config.toml`: Clean Streamlit demo with Detect, Model results, and About tabs, sidebar thresholds/class filters, in-memory PNG/CSV downloads, and missing-weights instruction card
- `.gitignore`: Added exception `!app/weights/` and `!app/weights/yolov8s_best.pt`
- `app/assets/samples/README.md`: Instructions for adding sample road photos
- `tests/test_app.py`: Unit tests for app helpers and headless `AppTest` smoke test

### Stage 6 — Comparison, Own-Photo Testing & Failure Gallery (2026-12-16)

#### Added & Fixed
- Fixed `scripts/train.py --eval-only` to automatically load the latest checkpoint (and raise `FileNotFoundError` if none exists) instead of silently scoring an untrained model
- Added `scripts/compare_models.py` to generate `results/metrics/comparison.{csv,md}` and comparison charts in `results/plots/`
- Added `scripts/predict.py` to run inference on unlabeled road-photo folders and save annotated images + `predictions.csv`
- Added `scripts/failure_gallery.py` to rank and plot worst missed-GT / false-positive images side-by-side
- Added `scripts/check_labels.py` to render ground-truth label check grids (default `India` / `test_unseen`)
- Added `notebooks/05_comparison.ipynb` and Stage 6 unit tests in `tests/test_stage6.py`

### Stage 5.3 — Separate mAP (`0.001`) vs. P/R/F1 (`0.25`) Evaluation Thresholds (2026-12-13)

#### Fixed
- Updated `evaluate_predictions()` in `src/engine/evaluator.py` to compute mAP over all supplied predictions (`eval_conf_threshold=0.001`, `max_detections=300`) while filtering per-class Precision/Recall/F1 at `pr_conf_threshold=0.25`
- Updated `configs/{baseline_cnn,yolov8,faster_rcnn}.yaml`, `src/models/{baseline_cnn,yolov8,faster_rcnn}.py`, `src/engine/trainer.py`, and `scripts/train.py` to generate evaluation predictions at `conf=0.001`, `max_detections=300` (NMS `0.45` for Baseline/YOLOv8, `0.50` for Faster R-CNN)
- Added `test_low_confidence_predictions_raise_map_without_changing_prf1` in `tests/test_evaluator.py` and recorded exact thresholds in `docs/DECISIONS_AND_FACTS.md`

### Stage 5.2 — Chunked YOLOv8 Evaluation (CUDA OOM Fix) (2026-12-12)

#### Fixed
- Updated `evaluate_yolov8()` in `src/models/yolov8.py` to run `model.predict()` in chunks of `16` images instead of all test images at once, freeing results and calling `gc.collect()` / `torch.cuda.empty_cache()` between chunks
- Added `del images_t, preds` and `torch.cuda.empty_cache()` per batch in `evaluate_detector()` (`src/engine/trainer.py`)
- Added mocked chunking unit test `test_evaluate_yolov8_predicts_in_chunks_of_16` in `tests/test_yolov8.py`

### Stage 5.1 — Download Timeout & Error Resilience Fix (2026-12-06)

#### Fixed
- Updated `_download_one_file()` and `download_rdd2022()` in `src/data/download.py` to retry up to 5 times with exponential backoff on `Timeout` (`ReadTimeout`, `ConnectTimeout`), `ConnectionError`, `ChunkedEncodingError`, `HTTP 429`, and `HTTP 5xx`
- Instead of crashing on persistent failures, failed files are skipped, listed at the end, and retried once
- Added `test_download_one_file_retries_on_timeout_and_connection_error` in `tests/test_dataset.py`

### Stage 5 — Faster R-CNN Transfer Learning (2026-12-05)

#### Added
- `src/models/faster_rcnn.py`: `FasterRCNNDetector` (`fasterrcnn_resnet50_fpn_v2`, COCO weights, 4 classes + background) and `faster_rcnn_outputs_to_evaluator_format()`
- `src/engine/trainer.py`: Added CUDA mixed-precision (`torch.amp`) support when `use_amp: true`
- `configs/faster_rcnn.yaml`: Configured for `10` epochs, SGD with momentum `0.9`, step LR (`step_size=4`), `use_amp: true`
- `scripts/train.py`: Added `--model faster_rcnn` support
- `notebooks/04_train_faster_rcnn.ipynb`: Colab-ready notebook with Plan B `15,500`-image subset, Google Drive persistence, `%env HF_HUB_DISABLE_PROGRESS_BARS=1`, and `!python scripts/train.py --model faster_rcnn --epochs 10 --resume`
- `tests/test_faster_rcnn.py`: Unit tests with `weights=None` and tiny random inputs

### Stage 4.1 — Plan B Fixed Subset & Gentle Downloader (2026-12-05)

#### Changed
- Updated `src/data/download.py` and `scripts/prepare_data.py` to default to a fixed seed-42 subset of `15,500` images (`Japan 4,000`, `India 3,000`, `Norway 2,000`, `United_States 2,000`, `Czech 1,500`, `China_Drone 1,500`, `China_MotorBike 1,500`), keeping `--full` for all `38,385` images
- Replaced `snapshot_download` with 8-worker gentle `GET` downloader (`Retry-After` backoff on `HTTP 429`, no `HEAD` requests, skip existing files, summary every 500 files)
- Updated `configs/yolov8.yaml` and `notebooks/03_train_yolov8.ipynb` to `epochs=30`, `patience=8`; updated both Colab notebooks (`02`, `03`) to use the Plan B subset and `%env HF_HUB_DISABLE_PROGRESS_BARS=1`
- Added mocked unit tests in `tests/test_dataset.py` for subset selection, `HTTP 429` retry, and existing-file skip
- Recorded the 15,500-image subset decision and rationale in `docs/DECISIONS_AND_FACTS.md`

### Stage 4 — YOLOv8s Transfer Learning (2026-12-04)

#### Added
- `src/models/yolov8.py`: Ultralytics `yolov8s.pt` training/resume wrapper (`save_period=1`), `yolo_results_to_evaluator_format()` (`0..3 -> 1..4`), and `evaluate_yolov8()` scoring via `src/engine/evaluator.py`
- `scripts/train.py`: Added `--model yolov8` support with `--small-subset`, `--resume`, and `--eval-only`
- `notebooks/03_train_yolov8.ipynb`: Colab-ready YOLOv8s notebook with Google Drive checkpoint/results persistence
- `notebooks/02_train_baseline.ipynb`: Updated with Google Drive mount & `checkpoints/` / `results/metrics/` persistence
- `tests/test_yolov8.py`: Unit test for YOLO-to-evaluator prediction conversion

### Stage 3.1 — Evaluator AP Fix & Baseline Objectness Loss Fix (2026-12-04)

#### Fixed
- Fixed `compute_ap()` in `src/engine/evaluator.py` (`mpre[0] = 0.0` instead of `1.0`) so zero-TP predictions score `0.0` instead of `1/101` per class
- Added shifted-IoU (`~0.6–0.7`) and duplicate/wrong-class unit tests in `tests/test_evaluator.py`
- Updated `BaselineDetectionLoss` in `src/models/baseline_cnn.py` to separate positive/negative objectness means and apply top-k hard-negative mining
- Saved 3 side-by-side overfit GT vs. prediction checks in `docs/sample_checks/overfit_check_*.jpg`

### Stage 3 — Baseline CNN Detector (2026-12-04)

#### Added
- `src/models/baseline_cnn.py`: From-scratch 5-block CNN backbone (`[32, 64, 128, 256, 512]`), single-shot `20x20` anchor grid head, `BaselineDetectionLoss`, and `decode_grid_predictions` + `batched_nms`
- `src/engine/trainer.py`: Generic `train_detector()` and `evaluate_detector()` loops with per-epoch checkpointing, `--resume` support, CSV logging, and unified `evaluator.py` scoring
- `scripts/train.py`: CLI training & evaluation script (`--model baseline`, `--small-subset`, `--resume`, `--eval-only`)
- `notebooks/02_train_baseline.ipynb`: Colab-ready training & evaluation notebook for all 7 subsets
- `tests/test_baseline.py`: Unit tests for forward pass, loss/backprop, NMS decoding, evaluator compatibility, and checkpoint save/resume

### Stage 2.1 — Label Integrity Fix & Hold-out Switch to India (2026-12-04)

#### Fixed & Changed
- Fixed `src/data/download.py`: `_country_already_downloaded()` now verifies every `.jpg` has a matching `.txt` label file before skipping; re-synced `United_States` (`4,805` / `4,805` files)
- Updated `src/data/parse_yolo_raw.py` to raise `FileNotFoundError` on missing `.txt` label files (empty `.txt` files remain valid background frames)
- Changed `holdout_country` from `United_States` to `India` in `configs/base.yaml`, `src/data/split.py` (with warning when absent from a local subset), `README.md`, and `tests/test_dataset.py`
- Re-executed `notebooks/01_data_exploration.ipynb` and updated `results/metrics/eda_*.csv` and `results/plots/eda_*.png`
- Updated `docs/DECISIONS_AND_FACTS.md` with corrected `United_States` background counts (`24 / 4,805`, `0.50%`), full 7-country 4-class table (`59,167` boxes), D50 removal explanation, and `India` hold-out rationale

### Stage 2 — Exploratory Data Analysis (2026-12-04)

#### Added
- `notebooks/01_data_exploration.ipynb`: Colab-compatible EDA notebook that auto-detects countries in `data/raw/` and computes image counts, background counts/percentages, per-class and per-country box counts, image resolutions, box-size histograms, sample ground-truth grids, and 5 plain-English findings
- Executed EDA outputs saved to `results/metrics/eda_*.csv` (5 tables) and `results/plots/eda_*.png` (4 charts)
- Stage 2 decisions and observed EDA numbers appended to `docs/DECISIONS_AND_FACTS.md`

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
