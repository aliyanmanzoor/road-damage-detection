# Decisions and Facts

Single source of truth for the report, slides and viva. Every number comes from the score files in `results/metrics/` or from logged runs. Items marked (verify) still need a check against the RDD2022 paper.

Course: CS-380 Artificial Neural Network and Deep Learning, NUTECH Islamabad. Project: Road Damage and Pothole Detection System. Lecturer: Qasim Safeer. Group of 4. Proposal submitted 11-10-2026. Final submission (code and report, Submission 2 + 3) due Dec 26, 2026, 11:59 PM.

---

## 1. Data

### 1.1 Dataset facts
- RDD2022 (Arya et al., arXiv:2209.08538): 47,420 images from six countries (Japan, India, Czech Republic, Norway, United States, China), with more than 55,000 labeled damage instances.
- Only 38,385 images have public labels. About 9,035 official test images have no public labels and cannot be used for scoring. The proposal's "about 47,000 images" includes them.
- Labeled images per source: Japan 10,506; India 7,706; Norway 8,161; United States 4,805; Czech 2,829; China (drone) 2,401; China (motorbike) 1,977 (sum 38,385). China is two separate camera setups: aerial drone (512 x 512) and motorbike (verify).
- The Hugging Face copy has 59,167 boxes in four classes: 0 = D00 longitudinal crack, 1 = D10 transverse crack, 2 = D20 alligator crack, 3 = D40 pothole. The class "other" (D50) was already removed in that copy. The paper's totals for Czech (about 1,745) and United States (about 11,014) include D50 boxes (197 and 135), leaving 1,548 and 10,879.
- The camera type differs by source: the United States images are street-level imagery (they carry a Google watermark), China (drone) is aerial, and the others come from dashboard or motorbike cameras.

**Four-class boxes per source, full dataset (from the 13 `metadata.jsonl` files):**

| Source | Images | D00 | D10 | D20 | D40 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Japan | 10,506 | 4,049 | 3,979 | 6,198 | 8,284 | 22,510 |
| India | 7,706 | 1,555 | 68 | 2,021 | 1,372 | 5,016 |
| China (drone) | 2,401 | 1,426 | 1,263 | 293 | 772 | 3,754 |
| China (motorbike) | 1,977 | 2,678 | 1,096 | 641 | 277 | 4,692 |
| Norway | 8,161 | 8,570 | 1,730 | 468 | 0 | 10,768 |
| Czech | 2,829 | 988 | 399 | 161 | 0 | 1,548 |
| United States | 4,805 | 6,750 | 3,295 | 834 | 0 | 10,879 |
| **Total** | **38,385** | **26,016** | **11,830** | **10,616** | **10,705** | **59,167** |

- Potholes (D40) exist only in Japan, India and both China sources. Czech, Norway and United States have none, which may mean potholes there were not labeled (verify).
- Labels are YOLO text files. Every image has a matching `.txt`, empty when the road is undamaged (background). A missing `.txt` raises an error, so an incomplete download is never treated as background.
- Background images in the full data: Czech 1,817 of 2,829 (64.2%); United States 24 of 4,805 (0.5%).

### 1.2 Data source: Hugging Face copy, pinned revision
- **Decision:** load RDD2022 from Hugging Face (`dronefreak/RDD2022`, licence CC BY-SA 4.0), pinned to commit `d2be3c74e2bb74c43bb11322411a6d70619b888e`. Credit the original paper (Arya et al.).
- **Why:** the official per-country S3 links returned "Access Denied", and the 12 GB FigShare file sits behind an anti-bot challenge (HTTP 202, `x-amzn-waf-action: challenge`), so scripts cannot download it. Hugging Face allows scripted, resumable, per-country downloads.
- **Rejected:** manual FigShare download (12.35 GB, not scriptable, and the laptop had about 18 GB free).
- **Evidence:** per-country image counts match the official training release exactly (38,385 total). Three sample images drawn with their boxes (`docs/sample_checks/`) confirmed the class numbering. The copy is a third-party repackaging of the official data.

### 1.3 Fixed 15,500-image subset
- **Decision:** a fixed random sample (seed 42): Japan 4,000, India 3,000, Norway 2,000, United States 2,000, Czech 1,500, China (drone) 1,500, China (motorbike) 1,500. That is 15,500 images with 24,296 boxes (D00 10,415, D10 5,273, D20 4,348, D40 4,260). `--full` still downloads everything.
- **Why:** Hugging Face rate-limited us (HTTP 429) when we requested about 77,000 files one at a time, and free Colab GPU time is limited.
- **Rejected:** all 38,385 images; an unthrottled bulk download.
- **Note on reproducibility:** the sample is only reproduced by `prepare_data.py` with its defaults (all 7 sources, seed 42). Using `--countries` picks a different sample (a run with India alone gave 1,940 boxes where the scored run had 1,983).

### 1.4 Own split and the India hold-out
- **Decision:** ignore the dataset's own split (train 26,869 / valid 5,758 / test 5,758). Hold India out completely as the unseen-roads test. Split the other six sources 80/10/10 per source (seed 42).
- **Resulting sizes:** train 10,000 images (17,780 boxes), validation 1,250 (2,340), test 1,250 (2,193), India unseen 3,000 (1,983 boxes: D00 600, D10 30, D20 833, D40 520).
- **Why India:** we first planned to hold out the United States, but it has no pothole labels and could never test potholes. India has all four classes and is probably closest to Pakistani roads (an assumption, not measured). Its weakness: only 30 D10 boxes in our subset, so D10 results on India are noisy.
- **Rejected:** United States (no potholes); China (two very different camera setups); Czech (no potholes, only 1,548 boxes).
- **Why split per source:** every source then appears in train, validation and test. A random split can still score a little too well because neighbouring road photos look alike, so the India test is the honest check.
- **Official test labels are not public**, so our test split is our own 10% hold-out.

### 1.5 Image size and augmentation
- **Decision:** 640 x 640 for all three models, letterbox padding to keep box shapes. Bbox-aware augmentation with Albumentations (flips, brightness changes, small rotations) for the baseline and Faster R-CNN. YOLOv8s uses Ultralytics' built-in augmentation.
- **Why:** 640 is YOLOv8's default size, and one size removes resolution as a variable. Fine cracks may lose some detail when images are shrunk.

---

## 2. Models and training

All three trained on Google Colab T4 GPUs with seed 42, because the development laptop had no GPU. A checkpoint is saved every epoch and training can resume, since free GPU sessions are cut off.

### 2.1 Baseline CNN (floor score)
- Built from scratch, no pretrained weights: five convolution blocks (32, 64, 128, 256, 512 channels) taking 640 x 640 to a 20 x 20 grid, and a single-shot head with 3 anchors predicting box, objectness and 4 class scores. Loss: objectness (with hard-negative mining), box regression, class.
- **Training:** 20 epochs, Adam, learning-rate schedule.
- **Why:** a genuine from-scratch detector shows how much pretrained knowledge helps.

### 2.2 YOLOv8s (transfer learning)
- Ultralytics `yolov8s.pt` fine-tuned: 30 epochs, early stopping patience 8, 640 x 640. After a Colab GPU limit it was paused with 16 epochs done and resumed from epoch 17.
- Ultralytics' own validation numbers at the end (val split, used only as a sanity check): mAP@0.5 0.655, mAP@0.5:0.95 0.373 (D00 0.592, D10 0.590, D20 0.664, D40 0.773). Our scorer is the official result.
- **Why:** fast single-pass detector, 22 MB, runs on a laptop CPU, so it powers the demo.

### 2.3 Faster R-CNN (transfer learning)
- torchvision `fasterrcnn_resnet50_fpn_v2` with COCO weights and a new head for 4 classes plus background: 10 epochs, batch 8, SGD (lr 0.005, momentum 0.9), step learning rate, mixed precision. Resumed from epoch 5 in a later session, so its training log covers only the later run.
- **Why:** a two-stage detector gives the accuracy-versus-speed comparison against YOLOv8s.
- **Rejected:** 30 epochs (too slow on a T4).

---

## 3. Evaluation

### 3.1 One shared scorer
- **Decision:** `src/engine/evaluator.py` scores all three models (IoU matching, mAP@0.5, mAP@0.5:0.95, per-class precision, recall and F1, and speed in images per second). No framework's built-in metrics are used for the comparison.
- **Why:** frameworks compute average precision slightly differently (matching order, thresholds, interpolation), so one scorer keeps the comparison fair (see Padilla et al., 2021).
- **Tested:** perfect predictions give mAP 1.0, empty predictions give 0, shifted boxes give a lower mAP@0.5:0.95, duplicates and wrong classes lower the score, and extra low-confidence detections raise mAP without changing P/R/F1.

### 3.2 Thresholds
- **mAP:** all predictions down to confidence 0.001 (up to 300 per image); NMS 0.45 (baseline and YOLOv8s), 0.50 (Faster R-CNN).
- **Precision, recall, F1:** a common confidence of 0.25 for all models. These are not directly comparable across models, because their scores are calibrated differently. mAP is the main metric.
- **Why:** at first all predictions were cut at 0.25 before computing mAP, which understated it (YOLOv8s: 0.513, against 0.625 after the fix). The baseline and YOLOv8s were re-scored with the fix, without retraining.

### 3.3 Two scorer bugs found and fixed
- `compute_ap` started its curve at 1.0 instead of 0.0, so a model with no correct detections still got a small mAP, and mAP@0.5 equalled mAP@0.5:0.95 exactly.
- `--eval-only` once silently scored an untrained model (all zeros) when `--resume` was missing. It now loads the latest checkpoint or stops with an error.

---

## 4. Demo and tooling
- Streamlit app in `app/` (YOLOv8s on CPU, weights in `app/weights/yolov8s_best.pt`). Uploads are processed in memory and never saved; the long side is capped at 1,280 px. Tabs: Detect, Model results (reads `comparison.csv`), About.
- Scripts: `prepare_data.py`, `train.py`, `compare_models.py`, `predict.py` (own photos), `failure_gallery.py`, `check_labels.py`.
- 29 unit tests; they pass from a fresh clone on a clean Python 3.11 environment, and the weights file comes with the clone.

---

## 5. Results (final, from `results/metrics/`)

| Model | mAP@0.5 test | mAP@0.5:0.95 test | mAP@0.5 India | mAP@0.5:0.95 India | Images/s (test) |
|---|---|---|---|---|---|
| Baseline CNN | 0.0912 | 0.0221 | 0.0087 | 0.0017 | 59.9 |
| YOLOv8s | 0.6251 | 0.3247 | 0.0416 | 0.0175 | 75.2 |
| Faster R-CNN | 0.6413 | 0.3244 | 0.0685 | 0.0280 | 6.4 |

Full per-class precision, recall and F1 for all models are in `results/metrics/comparison.md`.

**YOLOv8s per class (precision / recall / F1 at confidence 0.25):**

| Class | Test | India |
|---|---|---|
| D00 | 0.64 / 0.57 / 0.60 | 0.28 / 0.06 / 0.10 |
| D10 | 0.62 / 0.54 / 0.57 | 0.04 / 0.07 / 0.05 |
| D20 | 0.68 / 0.55 / 0.61 | 0.65 / 0.05 / 0.10 |
| D40 | 0.66 / 0.72 / 0.69 | 0.22 / 0.01 / 0.02 |

**Findings**
- The real boxes in the test split are D00 960, D10 516, D20 342, D40 375 (total 2,193), and in India D00 600, D10 30, D20 833, D40 520 (total 1,983). The scorer's counts match the split counts.
- The pretrained models score about seven times the baseline in mAP@0.5 on the test split.
- Faster R-CNN is slightly ahead in mAP@0.5; the two tie in mAP@0.5:0.95. YOLOv8s runs about 12 times faster.
- Potholes are the strongest class on the test split: Faster R-CNN finds 315 of 375 (recall 0.84) and YOLOv8s 271 (recall 0.72).
- On India, every model scores below 0.07 mAP@0.5. YOLOv8s finds 5 of 520 potholes and Faster R-CNN 55. The baseline's raw pothole recall on India (0.106, 55 of 520) equals Faster R-CNN's, but it comes with 54,132 false alarms against 223, so recall alone is misleading. Both models finding exactly 55 is most likely a coincidence.
- India label check (6 random photos, `results/plots/india_label_check.png`): boxes sit on the road surface, so no coordinate error. Labels look coarse, and the scenes (dusty roads, construction zones, a car hood in view) differ from the training data. We think this explains much of the gap, but did not prove it.
- Baseline per class on the test split: recall 0.53 to 0.63 but precision at most 0.02.

**Expectations from the proposal**
- Pretrained models clearly beat the baseline: yes.
- YOLOv8 is the fastest: yes, of the three.
- Potholes may be found less reliably: not on the test split (best class), but almost all missed on India.
- Results may not carry over between countries: yes, strongly.

**Own Rawalpindi/Islamabad photos:** not done yet (no photos taken).

---

## 6. Problems we faced and how we handled them
| Problem | Handling |
|---|---|
| The first held-out country (United States) has no potholes | Switched the unseen test to India |
| Download links dead or blocked | Hugging Face copy, pinned revision |
| HTTP 429 rate limit on about 77,000 files | Fixed subset, gentle downloader with retries |
| An interrupted download looked complete (239 US label files missing) | Fixed the completeness check; missing label is an error |
| Identical mAP@0.5 and mAP@0.5:0.95 | Fixed the `compute_ap` bug and added tests |
| mAP understated by cutting predictions at 0.25 | Low threshold for mAP, re-scored baseline and YOLOv8s |
| Scoring ran out of GPU memory | Predict in chunks of 16 images |
| `--eval-only` scored an untrained model | Loads the latest checkpoint or stops |
| Free GPU limits and disconnections | Per-epoch checkpoints and resume (YOLOv8s from epoch 17, Faster R-CNN from epoch 5) |
| Download timeouts | Retries on timeouts and connection errors |
| No GPU and about 18 GB free disk on the laptop | Trained on Colab T4; laptop used for code and small tests |

## 7. Limitations
- About 40% of the labeled data, one run per model, no hyperparameter tuning, no confidence intervals.
- Unequal training: 20 epochs (baseline), 30 (YOLOv8s), 10 (Faster R-CNN), so the comparison is not perfectly controlled.
- Potholes were learned only from Japan and the two China sources; three sources have no pothole labels.
- Every model is weak on India, and its D10 class has only 30 boxes.
- Countries differ in camera viewpoint as well as roads.
- A random split can score a little too well; the India test is the honest check.
- Images are shrunk to 640 x 640, which can hide fine cracks.
- No labeled Pakistani data: any local results will be qualitative.
- Speed comes from one Colab T4 and our evaluator's timing.
- The demo is a research aid, not a safety or engineering inspection tool.

## 8. Process and AI assistance
- Planning, review and prompts were assisted by Claude; code was written with Google Antigravity under our review. Training ran on Colab. State this in the report, and check the course policy on AI-assisted work.

## 9. Still open
- Rawalpindi/Islamabad photo test (photos not taken yet).
- Demo screenshot (`docs/images/demo.png`).
- Final report.

## 10. References
- D. Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection", arXiv:2209.08538, 2022.
- J. Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection", CVPR, 2016.
- S. Ren et al., "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", NeurIPS, 2015.
- G. Jocher et al., "Ultralytics YOLOv8", https://github.com/ultralytics/ultralytics
- A. Buslaev et al., "Albumentations: Fast and Flexible Image Augmentations", Information 11(2):125, 2020.
- R. Padilla et al., "A Comparative Analysis of Object Detection Metrics with a Companion Open-Source Toolkit", Electronics 10(3):279, 2021.