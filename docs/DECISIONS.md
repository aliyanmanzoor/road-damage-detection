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
