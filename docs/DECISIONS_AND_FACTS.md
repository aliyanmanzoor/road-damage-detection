# Design Decisions Log

Each entry records a decision, its rationale, the rejected alternatives, and
supporting evidence.

---

## Stage 1 — Scaffolding & Data Pipeline

### 1.1  Hold-out country = United States

- **Decision:** Hold out the entire United States subset as the "unseen roads"
  generalization test set.
- **Why:** The US data comes from a single consistent dashcam setup, making it a
  clean out-of-distribution test.  India stays in training because its volume and
  diversity improve the model's exposure to varied road surfaces and damage
  patterns.
- **Rejected:** China — it mixes two very different capture methods (drone and
  motorbike), so a model's failure on China could reflect the camera-angle
  shift rather than true generalization to unseen roads.
- **Evidence:** RDD2022 release notes confirm China_Drone uses overhead UAV
  imagery while China_MotorBike uses street-level video; this dual-domain split
  is a known confound in the CRDDC 2022 challenge results (Arya et al., 2022).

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
  (`7,634` images, `11,885` boxes) producing 5 CSVs and 4 PNGs.

---

# Project facts (for the report, slides and viva)

Course: CS-380 Artificial Neural Network and Deep Learning, NUTECH Islamabad. Project: Road Damage and Pothole Detection System. Lecturer: Qasim Safeer. Group of 4. Proposal submitted 11-10-2026. Code submission (Submission 02) due Dec 19, 2026, 11:59 PM.
Items marked (verify) must be checked against the RDD2022 paper before the final report.

## 1. Dataset facts
- RDD2022 (Arya et al., arXiv:2209.08538): 47,420 images from six countries (Japan, India, Czech Republic, Norway, United States, China), with more than 55,000 labeled damage instances.
- Only 38,385 images have public labels. About 9,035 official test images have no public labels, so they cannot be used for scoring. (The proposal's "about 47,000 images" includes these.)
- Labeled images per country: Japan 10,506; India 7,706; Norway 8,161; United_States 4,805; Czech 2,829; China_Drone 2,401; China_MotorBike 1,977 (sum 38,385). China is two separate camera setups: drone (aerial, 512x512) and motorbike (verify).
- The Hugging Face copy has 59,167 boxes over four classes: 0=D00 longitudinal crack, 1=D10 transverse crack, 2=D20 alligator crack, 3=D40 pothole. Class "other" (D50) was already removed in that copy.
- Labels are in YOLO text format. Images with an empty or missing label file are roads with no damage (background).
- Background images (checked on downloaded countries): Czech 1,817 of 2,829 (about 64%); United_States 261 of 4,805 (about 5%). Czech 1,012 images with boxes; United_States 4,544.

## 2. Data source and licensing
- Credit the original paper: Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection", arXiv:2209.08538. (See Decisions 1.6 for S3/FigShare blocks, pinned Hugging Face revision, CC BY-SA 4.0 license, and `docs/sample_checks/`.)

## 3. Design decisions and reasons
- The Hugging Face repo's own split was train 26,869 / valid 5,758 / test 5,758 (ignored in favor of our own split — see Decision 1.4).
- Additional hold-out rationale (see Decision 1.1): United_States has many labeled damage instances (about 11,014 in the paper's table (verify)) and losing it costs only about 12% of training images; Czech was rejected for hold-out because it has too few damage labels (about 1,745 (verify)) for stable per-class numbers; India stays in training because its roads are probably closest to Pakistan's.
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
- Czech is mostly clean roads (about 64% background) while United_States is almost all damaged roads (about 5% background). Scores on the US test set partly reflect that difference, not only generalization. (See Decision 1.6 on random-split vs. US unseen-country check.)
- Small-subset pipeline runs are only plumbing tests, not results.
- The Hugging Face copy is a third-party repackaging of the official data.

## 6. Tools and process
- Planning, review and prompts: Claude. Code writing: Google Antigravity. Version control: Git and GitHub. Tests: pytest (8 passing at the time of writing).
- Check the course policy on disclosing AI-assisted coding, and state it in the report if required.

## 7. Results
(To be filled in after training. Append numbers here after each stage.)

### Stage 2 EDA numbers (observed on local `Czech` + `United_States`; re-run on Colab for all 7 subsets)
- `Czech`: `2,829` images (`600x600`), `1,012` damaged, `1,817` background (`64.23%`), `1,548` boxes (`D00=988`, `D10=399`, `D20=161`, `D40=0`), `1.53` boxes/damaged image.
- `United_States`: `4,805` images (`640x640`), `4,544` damaged, `261` background (`5.43%`), `10,337` boxes (`D00=6,415`, `D10=3,134`, `D20=788`, `D40=0`), `2.27` boxes/damaged image.
- Combined (`Czech` + `United_States`): `7,634` images, `11,885` boxes (`D00=7,403` [62.29%], `D10=3,533` [29.73%], `D20=949` [7.98%], `D40=0` [0.00%]).
- Key finding: `D40` (pothole) has `0` boxes in both `Czech` and `United_States`, so `test_unseen` (`United_States`) cannot score `D40`; pothole performance will be measured on our `test` split (from `Japan`, `India`, `Norway`, `China`) and our Rawalpindi/Islamabad test photos.
