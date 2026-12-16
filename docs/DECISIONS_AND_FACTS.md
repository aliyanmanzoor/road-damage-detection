# Design Decisions Log

Each entry records a decision, its rationale, the rejected alternatives, and
supporting evidence.

---

## Stage 1 — Scaffolding & Data Pipeline

### 1.1  Hold-out country = India (updated from United_States)

- **Decision:** Hold out the entire `India` subset (`7,706` images) as the
  "unseen roads" generalization test set.
- **Why:** `United_States` has `0` `D40` (pothole) labels, so it cannot test
  pothole detection at all. `India` has `1,372` potholes (`5,016` total boxes)
  and road conditions closest to Pakistani roads, making it the most
  meaningful unseen-roads test for our demo. (Note: `India` has only `68`
  `D10` transverse-crack boxes, so `D10` metrics on `India` will be noisy.)
- **Rejected:** `United_States` (`0` potholes), `China` (mixes two very
  different camera setups: aerial drone and motorbike), `Czech` (`0` potholes
  and only `1,548` 4-class boxes).
- **Evidence:** Per-country class counts from `dronefreak/RDD2022`
  (`metadata.jsonl` across all `38,385` images): `India` has `D00=1,555`,
  `D10=68`, `D20=2,021`, `D40=1,372` (`5,016` total), whereas `United_States`,
  `Czech`, and `Norway` all have `D40=0`.

### 1.2  Image size = 640 × 640 with letterbox padding

- **Decision:** Resize all images to 640×640, using letterbox padding to
  preserve aspect ratio.
- **Why:** 640 is the native input size for YOLOv8-s, and using a consistent
  size across all three models removes image resolution as a variable in the
  comparison.  Letterbox padding avoids distorting box shapes.
- **Rejected:** 416 (too small for fine cracks), 1280 (Colab GPU memory
  constraints with batch size > 2).
- **Evidence:** Ultralytics benchmarks show YOLOv8-s at 640 achieves 44.9 mAP
  on COCO with 128.4 FPS on A100; going to 1280 doubles memory for ~1–2 mAP
  gain.

### 1.3  Augmentation library = Albumentations

- **Decision:** Use Albumentations for all bbox-aware augmentation (baseline
  and Faster R-CNN).  YOLO uses Ultralytics' built-in augmentations.
- **Why:** Albumentations natively supports Pascal VOC bbox transforms, is
  composable, and is widely used in detection pipelines.
- **Rejected:** torchvision transforms v2 — bbox support was added recently and
  is less battle-tested; imgaug — maintenance has stalled.
- **Evidence:** Albumentations docs benchmark: 2–5× faster than torchvision
  transforms on common pipelines (Buslaev et al., 2020,
  doi:10.3390/info11020125).

### 1.4  Split strategy = per-country proportional, 80/10/10, seed 42

- **Decision:** Within each non-US country, randomly split images 80/10/10
  into train/val/test so every country contributes proportionally to each
  split.
- **Why:** A naive global shuffle could over-represent Japan (largest set) in
  validation while leaving Norway with no val images.  Per-country splitting
  guarantees each road style appears in every split.
- **Rejected:** Fully stratified by class label — impractical because one image
  can contain multiple classes; per-country proportional splitting
  approximates class balance well enough.
- **Evidence:** Japan has ~10,500 images vs Norway's ~2,500; without
  proportional splits, random chance could leave Norway with < 50 val images
  (< 2%), insufficient for reliable per-class metrics.

### 1.5  Unified evaluator for all models

- **Decision:** A single `src/engine/evaluator.py` scores all three models
  with the same IoU matching and mAP calculation — no framework built-in
  metrics are used for the final comparison.
- **Why:** Ultralytics, torchvision, and our baseline each compute metrics
  slightly differently (IoU matching order, score thresholding, interpolation).
  Using one evaluator ensures an apples-to-apples comparison.
- **Rejected:** Using each framework's own mAP — different tie-breaking and
  interpolation methods can swing mAP by 1–3 points between COCO-eval,
  Ultralytics val, and manual computation.
- **Evidence:** Padilla et al. (2021, Electronics 10(3):279) show that mAP
  varies by up to 2.8 points across six popular evaluation implementations
  on the same predictions.

### 1.6  Dataset source = Hugging Face (`dronefreak/RDD2022`, pinned revision)

- **Decision:** Load RDD2022 from Hugging Face (`dronefreak/RDD2022`,
  license **CC BY-SA 4.0**, pinned to commit
  `d2be3c74e2bb74c43bb11322411a6d70619b888e`), ignore its pre-made
  train/valid/test splits, flatten all labeled images per country, and
  re-split using our own seed `42` and `United_States` hold-out. Original
  dataset credit: Arya et al. (`arXiv:2209.08538`).
- **Why:** The official per-country S3 links return `Access Denied`, and
  FigShare (`ndownloader/files/38030910`) is gated by an AWS WAF challenge
  (`202`, `x-amzn-waf-action: challenge`). Hugging Face allows programmatic
  resumable downloads and per-country filtering (`--countries`) via
  `huggingface_hub`, so local testing on a laptop avoids pulling all 10.32 GB.
  Because the official RDD2022 test labels are not public, our `test` split is
  our own 10% hold-out from the labeled training countries.
- **Rejected:** Manual browser download from FigShare or using the HF repo's
  built-in random 70/15/15 split (which mixes `United_States` into training).
- **Evidence:** HF API inspection confirmed exact 1:1 image counts with the
  official RDD2022 training release (`38,385` images across all 7 subsets),
  and visual inspection of 3 sample images (`docs/sample_checks/`) verified
  `0=D00, 1=D10, 2=D20, 3=D40` box coordinates. Note: A random split can
  score a little too well, because neighbouring road photos look alike. The
  unseen-country test (United_States) is the honest check.

## Stage 2 — Exploratory Data Analysis

### 2.1  Auto-detect available countries in `01_data_exploration.ipynb`

- **Decision:** The EDA notebook (`notebooks/01_data_exploration.ipynb`)
  auto-detects whichever countries exist in `data/raw/` and saves all
  tables (`results/metrics/eda_*.csv`) and charts
  (`results/plots/eda_*.png`) dynamically.
- **Why:** Allows the exact same notebook to run locally on `Czech` +
  `United_States` (laptop with 18 GB free) and on all 7 subsets on Google
  Colab without code edits.
- **Rejected:** Hardcoding all 7 country names, which crashes on partial
  local downloads.
- **Evidence:** Executed end-to-end on local `Czech` + `United_States`
  (`7,634` images, `12,427` boxes) producing 5 CSVs and 4 PNGs.

## Stage 3 — Baseline CNN Detector

### 3.1  From-scratch 5-block single-shot grid detector

- **Decision:** Build `BaselineCNNDetector` (`src/models/baseline_cnn.py`)
  from scratch using 5 convolutional downsampling blocks (`[32, 64, 128, 256,
  512]` channels, `640 -> 20x20` grid) and a single-shot anchor head (`3`
  anchors with aspect ratios `[0.5, 1.0, 2.0]`, predicting `(tx, ty, tw, th,
  obj, cls[4])`), trained with Kaiming initialization (no pretrained weights).
- **Why:** Provides a genuine from-scratch floor score without region
  proposals or transfer learning, while sharing the exact same `RoadDamageDataset`,
  Albumentations pipeline, and `evaluator.py` scorer as the transfer-learning
  models.
- **Rejected:** Image-level classifier or pretrained ResNet backbone (would not
  be a from-scratch detector).
- **Evidence:** Local 20-image (`54` boxes) overfit test on CPU dropped
  `avg_loss` monotonically from `21.3259` (Epoch 1) to `2.8296` (Epoch 15),
  with `evaluator.py` scoring `D00 recall=25.81%`, `D10 recall=28.57%`,
  `mAP@0.5=0.0020`, `mAP@0.5:0.95=0.0004` (low precision due to only `75`
  CPU gradient steps leaving ~100 boxes/image above `0.25`). Side-by-side
  GT vs. predicted checks saved in `docs/sample_checks/overfit_check_*.jpg`.

### 3.2  Evaluator `compute_ap` sentinel fix & positive/negative objectness balance

- **Decision:** Fixed `compute_ap()` in `src/engine/evaluator.py` so `mpre`
  starts with `0.0` (not `1.0`) at `mrec = 0.0`, and updated
  `BaselineDetectionLoss` in `src/models/baseline_cnn.py` to compute separate
  positive and negative objectness means with hard-negative mining (`top-k`).
- **Why:** Pre-stage-4 verification caught two real bugs: (1) initializing
  `mpre[0] = 1.0` caused `compute_ap` to return `1/101` (`0.0099`) per active
  class even when TP=0 (`0.0074` across 3/4 classes at every IoU threshold,
  making `mAP@0.5 == mAP@0.5:0.95`); (2) averaging `loss_obj` over all `1,200`
  grid cells drowned out ~2.7 positives per image, causing the overfit model
  to predict 0 boxes.
- **Rejected:** Leaving `mpre[0] = 1.0` or uniform `obj_weights.mean()`.
- **Evidence:** All 4 evaluator tests in `tests/test_evaluator.py` pass
  (shifted boxes ~0.6–0.7 IoU give `mAP@0.5=1.0` and `mAP@0.5:0.95 < 0.7`;
  all-wrong-class predictions give `0.0`); overfit check went from `0`
  predicted boxes (`0.0000` recall) to `25.81%` `D00` recall and `28.57%`
  `D10` recall in 15 CPU epochs.

## Stage 4 — YOLOv8s (Transfer Learning)

### 4.1  YOLOv8s wrapper & unified `evaluator.py` adapter

- **Decision:** Fine-tune Ultralytics `yolov8s.pt` (`30` epochs, `patience=8`,
  `imgsz=640`, `save_period=1`, seed `42`) via `src/models/yolov8.py` on our
  own `data/processed/yolo/data.yaml` (`India` held out), and convert
  Ultralytics `Results` (`0..3` class IDs) to `1..4` via
  `yolo_results_to_evaluator_format()` so `src/engine/evaluator.py` scores
  YOLOv8 identically to the Baseline CNN. Both Colab notebooks (`02` and `03`)
  mount Google Drive and symlink/sync `checkpoints/` and `results/metrics/`.
- **Why:** Keeps the comparison fair (same 640×640 images, same split, same
  evaluator) and protects multi-hour Colab GPU runs from session disconnects.
- **Rejected:** Using Ultralytics' built-in `val()` metrics (different AP
  interpolation/matching than `evaluator.py`) or training `yolov8m/l` (slower
  on Colab T4).
- **Evidence:** `tests/test_yolov8.py` verifies `0..3 -> 1..4` mapping and
  `evaluator.py` compatibility; 1-epoch CPU smoke test (`Czech` + `United_States`
  small subset) completed cleanly (`FPS=1.9` on CPU) and wrote
  `results/metrics/yolov8_metrics.csv`.

### 4.2  Plan B fixed ~15,500-image subset & gentle downloader

- **Decision:** Default Colab training and `prepare_data.py` to a fixed random
  sample per country (seed `42`): `Japan 4,000`, `India 3,000`, `Norway 2,000`,
  `United_States 2,000`, `Czech 1,500`, `China_Drone 1,500`,
  `China_MotorBike 1,500` (`15,500` images / `31,000` files total), keeping
  `--full` to download all `38,385` images. Use 8 parallel workers with single
  `GET` requests (no `HEAD`), `Retry-After` backoff on HTTP `429`, skip
  existing files, and print one summary line every 500 files.
- **Why:** Hugging Face rate-limits (`HTTP 429`) Colab when requesting ~77,000
  individual files, and free Colab GPU sessions have limited time.
- **Rejected:** Requesting all `76,789` files by default or unthrottled
  `snapshot_download`.
- **Evidence:** Mocked unit tests in `tests/test_dataset.py` verify
  deterministic seed-42 per-country caps, `HTTP 429` `Retry-After` retry, and
  existing-file skipping.

## Stage 5 — Faster R-CNN (Transfer Learning)

### 5.1  Faster R-CNN ResNet-50-FPN-v2 (`10` epochs, SGD, AMP)

- **Decision:** Fine-tune torchvision `fasterrcnn_resnet50_fpn_v2` (COCO
  pretrained weights, `FastRCNNPredictor` head replaced for `4` damage
  classes + background = `5`) via `src/models/faster_rcnn.py` and
  `src/engine/trainer.py` (`10` epochs, `batch_size=8`, SGD `lr=0.005` with
  momentum `0.9`, `StepLR` `step_size=4`, `gamma=0.1`, mixed precision
  `use_amp=True`, seed `42`, per-epoch checkpoints + resume).
- **Why:** Two-stage detector with FPN provides a strong accuracy-vs-speed
  comparison against single-stage `YOLOv8s` and from-scratch `BaselineCNN` on
  the exact same `15,500`-image Plan B split (`India` held out) and unified
  `evaluator.py`.
- **Rejected:** `30` epochs (unnecessarily slow on Colab T4 for a pretrained
  two-stage detector) or `fasterrcnn_mobilenet_v3_large_fpn` (weaker accuracy).
- **Evidence:** `tests/test_faster_rcnn.py` (`weights=None`, tiny `128×128`
  inputs) verifies train loss computation, head output classes (`1..4`), and
  `evaluator.py` conversion; Colab GPU run pending via
  `notebooks/04_train_faster_rcnn.ipynb`.

### 5.2  Separate evaluation thresholds: `0.001` for mAP vs `0.25` for P/R/F1

- **Decision:** Generate predictions with `eval_conf_threshold=0.001` and
  `max_detections=300` for all three models (`baseline`: NMS `0.45`;
  `yolov8`: NMS `0.45`; `faster_rcnn`: NMS `0.50`) when computing `mAP@0.5`
  and `mAP@0.5:0.95`, while computing per-class Precision, Recall, and F1 at
  a common `pr_conf_threshold=0.25` inside `evaluator.py`.
- **Why:** Previously all three models cut predictions at `conf=0.25` before
  `evaluate_predictions()`, truncating the precision-recall tail (`0.001..0.25`)
  and artificially lowering YOLOv8s `mAP@0.5` (`0.513` vs Ultralytics `0.655`).
- **Rejected:** Computing mAP at `conf=0.25` (non-standard COCO/YOLO practice).
- **Evidence:** `test_low_confidence_predictions_raise_map_without_changing_prf1`
  in `tests/test_evaluator.py` confirms `score=0.05` true detections raise
  `mAP@0.5` without changing `P/R/F1` at `0.25`.

## Stage 6 — Evaluation, Comparison, Own-Photo Testing & Failure Gallery

### 6.1  Auto-load latest checkpoint in `--eval-only` & Stage 6 tooling

- **Decision:** Fixed `scripts/train.py --eval-only` to automatically load
  the latest checkpoint when `--resume` is omitted (raising `FileNotFoundError`
  if none exists), and added `scripts/compare_models.py`, `scripts/predict.py`,
  `scripts/failure_gallery.py`, `scripts/check_labels.py`, and
  `notebooks/05_comparison.ipynb`.
- **Why:** Previously `--eval-only` without `--resume` silently evaluated an
  untrained random-weight model; the new scripts standardize comparison tables,
  failure analysis, label spot-checking on `India`, and inference on Pakistani
  road photos.
- **Rejected:** Silent fallback to random weights or writing separate
  comparison metrics outside `evaluator.py`.
- **Evidence:** `tests/test_stage6.py` verifies `--eval-only` auto-load and
  error-on-missing, `compare_models.py` CSV/markdown/plot generation,
  `predict.py` folder inference, `failure_gallery.py` error counting/grid, and
  `check_labels.py` GT grid rendering.

## Stage 7A — Streamlit Demo App

### 7.1  Modular Streamlit demo (`app/`) with in-memory CPU inference

- **Decision:** Built the demo in `app/` (`app.py`, `inference.py`, `ui.py`,
  `app/requirements.txt`, `.streamlit/config.toml`), added a `.gitignore`
  exception for `app/weights/yolov8s_best.pt`, capped uploads at `1280` px,
  and used `@st.cache_resource` for CPU-only `YOLOv8s` inference without
  saving user photos to disk.
- **Why:** Keeps UI layout, model loading, and CSS cleanly separated; allows
  deployment on Streamlit Community Cloud with `app/requirements.txt` and a
  single committed `22 MB` weights file while keeping all other checkpoints
  gitignored.
- **Rejected:** Loading all 3 models in the web app (heavy memory footprint on
  free CPU hosting) or saving uploaded user images to disk.
- **Evidence:** `tests/test_app.py` verifies `cap_image_size`, mocked
  `run_inference`, `annotate_image`, `summarize_detections`, `encode_png_bytes`,
  and headless `AppTest` rendering with missing weights (`0` exceptions).

---

# Project facts (for the report, slides and viva)

Course: CS-380 Artificial Neural Network and Deep Learning, NUTECH Islamabad. Project: Road Damage and Pothole Detection System. Lecturer: Qasim Safeer. Group of 4. Proposal submitted 11-10-2026. Code submission (Submission 02) due Dec 19, 2026, 11:59 PM.
Items marked (verify) must be checked against the RDD2022 paper before the final report.

## 1. Dataset facts
- RDD2022 (Arya et al., arXiv:2209.08538): 47,420 images from six countries (Japan, India, Czech Republic, Norway, United States, China), with more than 55,000 labeled damage instances.
- Only 38,385 images have public labels. About 9,035 official test images have no public labels, so they cannot be used for scoring. (The proposal's "about 47,000 images" includes these.)
- Labeled images per country: Japan 10,506; India 7,706; Norway 8,161; United_States 4,805; Czech 2,829; China_Drone 2,401; China_MotorBike 1,977 (sum 38,385). China is two separate camera setups: drone (aerial, 512x512) and motorbike (verify).
- The Hugging Face copy has 59,167 boxes over four classes: 0=D00 longitudinal crack, 1=D10 transverse crack, 2=D20 alligator crack, 3=D40 pothole. Class "other" (D50) was already removed in that copy.
- Labels are in YOLO text format. Every image has a matching `.txt` label file (empty when there is no damage / background). A missing `.txt` file raises `FileNotFoundError` so incomplete downloads are never silently treated as background.
- Background images (checked on downloaded countries): `Czech` `1,817` of `2,829` (`64.23%`, `1,012` with boxes); `United_States` `24` of `4,805` (`0.50%`, `4,781` with boxes — the earlier `261` / ~5% figure was wrong due to `239` missing `.txt` files from an interrupted download).
- Per-country 4-class box counts in `dronefreak/RDD2022` (from the 13 `metadata.jsonl` files):

| Country | Images | D00 (0) | D10 (1) | D20 (2) | D40 (3) | Total Boxes |
|---|---:|---:|---:|---:|---:|---:|
| `Japan` | 10,506 | 4,049 | 3,979 | 6,198 | 8,284 | 22,510 |
| `India` | 7,706 | 1,555 | 68 | 2,021 | 1,372 | 5,016 |
| `China_Drone` | 2,401 | 1,426 | 1,263 | 293 | 772 | 3,754 |
| `China_MotorBike` | 1,977 | 2,678 | 1,096 | 641 | 277 | 4,692 |
| `Norway` | 8,161 | 8,570 | 1,730 | 468 | 0 | 10,768 |
| `Czech` | 2,829 | 988 | 399 | 161 | 0 | 1,548 |
| `United_States` | 4,805 | 6,750 | 3,295 | 834 | 0 | 10,879 |
| **Total** | **38,385** | **26,016** | **11,830** | **10,616** | **10,705** | **59,167** |

- Potholes (`D40`) exist **only** in `Japan`, `India`, `China_Drone`, and `China_MotorBike`. `Czech`, `Norway`, and `United_States` have zero pothole labels, which may mean potholes there were not labeled (verify in the paper).
- Note on paper totals: the RDD2022 paper's table reports ~`1,745` boxes for `Czech` and ~`11,014` for `United_States` — those totals include D50 ("other") boxes (`197` in `Czech` and `135` in `United_States`) that the Hugging Face copy removed, leaving the 4-class counts `Czech` `1,548` and `United_States` `10,879`.

## 2. Data source and licensing
- Credit the original paper: Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection", arXiv:2209.08538. (See Decisions 1.6 for S3/FigShare blocks, pinned Hugging Face revision, CC BY-SA 4.0 license, and `docs/sample_checks/`.)

## 3. Design decisions and reasons
- The Hugging Face repo's own split was train 26,869 / valid 5,758 / test 5,758 (ignored in favor of our own split — see Decision 1.4).
- Hold-out rationale (see Decision 1.1): `United_States` has `0` `D40` (pothole) labels so it cannot test potholes; `India` (`7,706` images, `1,372` potholes) is held out instead and is probably closest to Pakistani roads, though it has only `68` `D10` boxes so `D10` results on `India` will be noisy.
- Augmentation (Albumentations, bbox-aware): flips, brightness changes, small rotations (YOLOv8 also uses its built-in augmentation).
- Unified evaluator (`src/engine/evaluator.py`): precision, recall, F1 (per class), mAP@0.5, mAP@0.5:0.95, inference speed (FPS). Tested: perfect predictions give mAP 1.0, empty predictions give 0.
- Checkpoints are saved every epoch with resume support, and a small-subset mode exists, because free GPU sessions are time-limited.

## 4. Models (plan)
- Baseline CNN: single-shot grid detector built from scratch, no pretrained weights (the floor score).
- YOLOv8s: transfer learning from pretrained weights.
- Faster R-CNN (torchvision, ResNet50-FPN v2): transfer learning from COCO weights.
- Training on Google Colab or Kaggle GPU, not the laptop (the laptop has about 18 GB free disk).
- Extra planned tests: our own photos from Rawalpindi/Islamabad, and a gallery of failure cases.

## 5. Limitations and honest notes
- Results use a fixed subset of about `15,500` of the `38,385` labeled images (seed `42`: `Japan 4,000`, `India 3,000`, `Norway 2,000`, `United_States 2,000`, `Czech 1,500`, `China_Drone 1,500`, `China_MotorBike 1,500`) because of Hugging Face `HTTP 429` rate limits and limited Colab GPU time (`--full` remains available).
- `Czech` is mostly clean roads (`64.23%` background) while `United_States` is almost all damaged roads (`0.50%` background). (See Decision 1.6 on random-split vs. unseen-country check.)
- Small-subset pipeline runs are only plumbing tests, not results.
- The Hugging Face copy is a third-party repackaging of the official data.

## 6. Tools and process
- Planning, review and prompts: Claude. Code writing: Google Antigravity. Version control: Git and GitHub. Tests: pytest (8 passing at the time of writing).
- Check the course policy on disclosing AI-assisted coding, and state it in the report if required.

## 7. Results
(To be filled in after training. Append numbers here after each stage.)

### Stage 2 EDA numbers (observed on local `Czech` + `United_States`; re-run on Colab for all 7 subsets)
- `Czech`: `2,829` images (`600x600`), `1,012` damaged, `1,817` background (`64.23%`), `1,548` boxes (`D00=988`, `D10=399`, `D20=161`, `D40=0`), `1.53` boxes/damaged image.
- `United_States`: `4,805` images (`640x640`), `4,781` damaged, `24` background (`0.50%`), `10,879` boxes (`D00=6,750`, `D10=3,295`, `D20=834`, `D40=0`), `2.28` boxes/damaged image.
- Combined (`Czech` + `United_States`): `7,634` images, `12,427` boxes (`D00=7,738` [62.27%], `D10=3,694` [29.73%], `D20=995` [8.01%], `D40=0` [0.00%]).
- Key finding: `Czech`, `Norway`, and `United_States` have `0` `D40` (pothole) labels in `dronefreak/RDD2022`; potholes (`10,705` total) exist only in `Japan`, `India`, `China_Drone`, and `China_MotorBike`. Holding out `India` (`1,372` potholes) ensures `test_unseen` tests pothole detection as well as cracks.

### Stage 3 — Baseline CNN (local CPU verification; full 30-epoch Colab run pending)
- Local 1-epoch smoke test (`Czech` + `United_States`, `--small-subset`, `200` train / `50` val / `50` test on CPU): `train_loss=8.5416`, `val_loss=3.8872`, `FPS=1.5` (CPU). (Initial `mAP@0.5 = mAP@0.5:0.95 = 0.0074` was caused by the `compute_ap` sentinel bug fixed in Decision 3.2; true TP=0 mAP is `0.0000`.) `test_unseen` (`India`) skipped locally (`0` images downloaded).
- Local 20-image (`54` boxes) 15-epoch overfit test on CPU (with hard-negative mining): `avg_loss` dropped from `21.3259` (Epoch 1) to `2.8296` (Epoch 15); `evaluator.py` on those 20 images gave `mAP@0.5=0.0020`, `mAP@0.5:0.95=0.0004`, `D00 recall=25.81%`, `D10 recall=28.57%` (with 100 pred boxes/image after 75 CPU steps; see `docs/sample_checks/overfit_check_*.jpg`).
- Full 30-epoch training on all 6 training countries and `India` `test_unseen` evaluation to be run on Google Colab GPU via `notebooks/02_train_baseline.ipynb`.

### Stage 4 — YOLOv8s (local CPU smoke test; full 30-epoch Colab run pending)
- Local 1-epoch smoke test (`Czech` + `United_States`, `--small-subset`, `device=cpu`): `yolov8s.pt` (`11,127,132` params) trained 1 epoch, saved `last.pt` & `best.pt`, and scored via `evaluator.py` on `test` (`50` images): `mAP@0.5=0.0000`, `mAP@0.5:0.95=0.0000`, `FPS=1.9` (CPU). `test_unseen` (`India`) skipped locally (`0` images).
- Full 30-epoch training (`patience=8`) on the Plan B `15,500`-image subset and `India` `test_unseen` evaluation to be run on Google Colab GPU via `notebooks/03_train_yolov8.ipynb`.

### Stage 5 — Faster R-CNN (Colab GPU run pending)
- Implemented `FasterRCNNDetector` (`fasterrcnn_resnet50_fpn_v2`, 4 classes + background, `10` epochs, SGD, step LR, AMP, per-epoch checkpoints + resume) and `notebooks/04_train_faster_rcnn.ipynb` (Plan B `15,500`-image subset, Drive persistence).
- No local training/smoke test run on laptop; verified via `tests/test_faster_rcnn.py` (`weights=None`).
