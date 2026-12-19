# Road Damage and Pothole Detection System

A deep-learning system that finds road damage in photos, draws a box around each damaged spot and names its type. We trained and compared three detectors (a baseline CNN built from scratch, YOLOv8s and Faster R-CNN) on the same data with one shared scorer, and wrapped YOLOv8s in a Streamlit demo.

Course project for CS-380 Artificial Neural Network and Deep Learning, NUTECH Islamabad.

**Contents:** [At a glance](#at-a-glance) · [Why it matters](#why-it-matters) · [Demo](#demo) · [Dataset](#dataset) · [Method](#method) · [Results](#results) · [Limitations](#limitations-and-future-work) · [Challenges](#challenges-we-faced-and-how-we-handled-them) · [Reproducibility](#testing-and-reproducibility) · [Repository](#repository-structure) · [Setup](#setup-and-reproduction) · [Team](#team)

## At a glance

| | |
|---|---|
| Task | Object detection: box each damaged spot and name its type |
| Classes | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole |
| Data | RDD2022 (Arya et al.): a fixed 15,500-image subset of the 38,385 labeled images |
| Models | Baseline CNN (from scratch), YOLOv8s, Faster R-CNN (ResNet50-FPN v2) |
| Most accurate | Faster R-CNN: mAP@0.5 of 0.641 on the normal test split |
| Fastest | YOLOv8s: about 75 images/s on a Colab T4, with almost the same accuracy |
| Unseen roads (India) | Hard for every model: best mAP@0.5 is 0.069 |
| Tests | 29 unit tests, verified from a fresh clone |

## Why it matters

Damaged roads cause accidents, wear out vehicles and slow traffic. Damage is mostly found by people inspecting roads by hand, which is slow and expensive, so a lot of it stays unreported for months. A detector turns ordinary photos into a record of what kind of damage there is and how much, so repairs can be ranked and done earlier, when they are cheaper. Photos could come from vehicles that already drive every day, such as taxis, buses and municipal vehicles, or from survey cars. The motivation is local: Rawalpindi and Islamabad have major road construction going on.

This project is the detector. Collecting the photos is a separate problem that we did not build.

## Demo

```
python -m streamlit run app/app.py
```

The model file is `app/weights/yolov8s_best.pt` (YOLOv8s, 22 MB, runs on a laptop CPU).

- **Detect:** upload road photos, adjust the confidence and overlap thresholds, choose which damage types to show, see the annotated photo, counts per type and a detections table, and download the PNG or CSV.
- **Model results:** the comparison of the three models, read from `results/metrics/comparison.csv`.
- **About:** the classes, how the models were trained, and the limitations.

<!-- ![Demo](docs/images/demo.png) -->

## Dataset

- **Source:** RDD2022, the multi-national Road Damage Dataset (Arya et al., arXiv:2209.08538), loaded from the Hugging Face copy `dronefreak/RDD2022`, pinned to revision `d2be3c74e2bb74c43bb11322411a6d70619b888e` (licence CC BY-SA 4.0).
- **Size:** 47,420 images from six countries, of which 38,385 have public labels. The official test images have no public labels, so we made our own split.
- **Our subset:** a fixed random sample (seed 42) of 15,500 labeled images with 24,296 boxes, from seven sources (China is two separate camera setups).
- **Reproducing the subset:** run `prepare_data.py` with its defaults (all 7 sources, seed 42). Passing `--countries` selects a different sample, so never use it to reproduce the reported results.

**Damage classes (boxes in our subset):**

| Code | Type | Description | Boxes |
|---|---|---|---|
| D00 | Longitudinal crack | A crack running along the road | 10,415 |
| D10 | Transverse crack | A crack running across the road | 5,273 |
| D20 | Alligator crack | Many small cracks joined together, like reptile skin | 4,348 |
| D40 | Pothole | A hole in the road surface | 4,260 |

**Sources and splits (seed 42):**

| Source | Images | Role | Pothole labels |
|---|---|---|---|
| Japan | 4,000 | train 3,200, val 400, test 400 | Yes |
| Norway | 2,000 | train 1,600, val 200, test 200 | None |
| United States | 2,000 | train 1,600, val 200, test 200 | None |
| Czech | 1,500 | train 1,200, val 150, test 150 | None |
| China (drone) | 1,500 | train 1,200, val 150, test 150 | Yes |
| China (motorbike) | 1,500 | train 1,200, val 150, test 150 | Yes |
| **India** | 3,000 | **held out entirely: the unseen-roads test** (1,983 boxes) | Yes |

In total: train 10,000 images, validation 1,250, test 1,250 (2,193 boxes) and India 3,000. We first planned to hold out the United States, then switched to India because the United States has no pothole labels and could never test potholes.

## Method

```mermaid
flowchart LR
  A["RDD2022<br/>pinned revision"] --> B["Fixed subset<br/>15,500 images"]
  B --> C["Own split, seed 42<br/>train / val / test"]
  B --> D["India held out<br/>unseen roads"]
  C --> E["Baseline CNN"]
  C --> F["YOLOv8s"]
  C --> G["Faster R-CNN"]
  E --> H["Shared evaluator"]
  F --> H
  G --> H
  D --> H
  H --> I["Tables and charts"]
  F --> J["Streamlit demo"]
```

| Model | Idea | Training |
|---|---|---|
| Baseline CNN | Five convolution blocks and a single-shot grid head, no pretrained weights. This is our floor score. | 20 epochs |
| YOLOv8s | Pretrained YOLOv8s fine-tuned on our data (transfer learning): fast, one pass over the image | 30 epochs, early stopping patience 8 |
| Faster R-CNN | Torchvision ResNet50-FPN v2 pretrained on COCO, new head for 4 classes: slower, more careful about box placement | 10 epochs, SGD with a step schedule |

All three trained on Google Colab T4 GPUs at 640 x 640 with seed 42, with simple augmentation (flips, brightness changes, small rotations; YOLOv8s also uses its built-in augmentation). YOLOv8s was paused after epoch 16 and resumed from epoch 17, and Faster R-CNN was resumed from epoch 5 in a later session, after Colab GPU limits. Because of that resume, the Faster R-CNN training log covers only the later run.

**One scorer for all models** (`src/engine/evaluator.py`): mAP uses every prediction down to confidence 0.001 (up to 300 per image); precision, recall and F1 use a common confidence of 0.25. Speed is measured by the same evaluator on a Colab T4.

## Results

**Normal test split (1,250 images from the training sources) and India (3,000 unseen images):**

| Model | mAP@0.5 test | mAP@0.5:0.95 test | mAP@0.5 India | mAP@0.5:0.95 India | Images/s |
|---|---|---|---|---|---|
| Baseline CNN | 0.0912 | 0.0221 | 0.0087 | 0.0017 | 59.9 |
| YOLOv8s | 0.6251 | **0.3247** | 0.0416 | 0.0175 | **75.2** |
| Faster R-CNN | **0.6413** | 0.3244 | **0.0685** | **0.0280** | 6.4 |

Per-class precision, recall and F1 for every model are in `results/metrics/comparison.md`. Charts are in `results/plots/`:

![mAP comparison](results/plots/comparison_map.png)
![Per-class recall](results/plots/comparison_per_class_recall.png)

**YOLOv8s per class** (precision, recall and F1 at confidence 0.25):

| Class | Test P | Test R | Test F1 | India P | India R | India F1 |
|---|---|---|---|---|---|---|
| D00 longitudinal crack | 0.64 | 0.57 | 0.60 | 0.28 | 0.06 | 0.10 |
| D10 transverse crack | 0.62 | 0.54 | 0.57 | 0.04 | 0.07 | 0.05 |
| D20 alligator crack | 0.68 | 0.55 | 0.61 | 0.65 | 0.05 | 0.10 |
| D40 pothole | 0.66 | 0.72 | 0.69 | 0.22 | 0.01 | 0.02 |

India has only 30 transverse-crack boxes, so its D10 numbers are not reliable.

**What the numbers say**

- **Pretrained models win by a wide margin.** On the normal test split YOLOv8s and Faster R-CNN score about seven times the from-scratch baseline in mAP@0.5.
- **Accuracy against speed.** Faster R-CNN is slightly ahead in mAP@0.5 and the two tie in the stricter mAP@0.5:0.95, but YOLOv8s runs about 12 times faster, which is why it powers the demo.
- **Potholes are the strongest class on the normal test.** Faster R-CNN finds 315 of 375 potholes (recall 0.84) and YOLOv8s finds 271 (recall 0.72).
- **Unseen roads are hard.** On India every model scores below 0.07 mAP@0.5. YOLOv8s finds 5 of 520 potholes there and Faster R-CNN finds 55. A visual check of India's labels (`results/plots/india_label_check.png`) shows boxes placed on the road surface, so we found no coordinate error. The labels look coarse, and the scenes (dusty roads, construction zones) differ strongly from our training data, which we think explains much of the gap, though we have not proven it.

**Our expectations from the proposal, and what happened**

| Expectation | Outcome |
|---|---|
| The pretrained models clearly beat the baseline | Yes, about seven times higher mAP@0.5 |
| YOLOv8 is the fastest | Yes, of the three models (75 images/s against 60 and 6) |
| Potholes may be found less reliably because they have fewer examples | Not on the normal test, where potholes were the best class. On India they were almost all missed |
| A good result in one country may not carry over to another | Yes, strongly |

<!-- PAKISTAN-RESULTS -->

## Limitations and future work

- We used about 40% of the labeled data, one training run per model, no hyperparameter tuning and no confidence intervals.
- The models did not get equal training: 20 epochs (baseline), 30 (YOLOv8s) and 10 (Faster R-CNN), shaped by free GPU limits. The comparison is not a perfectly controlled experiment.
- **Potholes** were learned only from Japan and the two China sources. Czech, Norway and United States have no pothole labels, which may mean potholes there were simply not labeled.
- **Unseen roads:** every model scores very low on India. Its boxes look coarse and its scenes differ strongly from the training data, but we did not test why.
- **Different cameras:** the United States images are street-level imagery, China (drone) is aerial, and the others are dashboard or motorbike cameras, so countries differ in viewpoint as well as roads.
- A random split can score a little too well, because neighbouring road photos look alike. The India test is the honest check.
- Precision, recall and F1 at one common confidence of 0.25 are not directly comparable across models, because their scores are calibrated differently. mAP is the main metric.
- Images are resized to 640 x 640, so fine cracks may lose detail.
- We have no labeled Pakistani photos, so any results on local photos are qualitative (pictures and counts, not scores).
- Speed comes from one Colab T4 and our evaluator's timing.
- The demo is a research aid, not a safety or engineering inspection tool.

Future work: train on all 38,385 images, add Indian data to training, try larger YOLO variants, and label a small set of Pakistani photos for a proper local test.

## Challenges we faced and how we handled them

| Problem | What we did |
|---|---|
| Our first held-out test country, the United States, has no pothole labels, so it could never test potholes | Switched the unseen-roads test to India, which has all four classes (520 potholes in our subset) |
| The original download links returned "Access Denied" and the 12 GB FigShare file blocks scripts | Used the Hugging Face copy of RDD2022, pinned to one exact revision |
| Hugging Face rate-limited us (HTTP 429) when we requested about 77,000 files | Used a fixed 15,500-image subset and a gentler downloader with retries and resume |
| An interrupted download looked complete, so 239 United States images had no label file | Fixed the completeness check, and a missing label file is now an error |
| mAP@0.5 and mAP@0.5:0.95 came out identical: a bug in our scorer | Fixed it and added tests with shifted boxes |
| mAP was computed after cutting predictions at confidence 0.25, which understated it (YOLOv8s: 0.513 before the fix, 0.625 after) | Used all predictions for mAP and re-scored the baseline and YOLOv8s |
| Scoring ran out of GPU memory | Predict in chunks of 16 images |
| `--eval-only` once silently scored an untrained model and printed zeros | It now loads the latest checkpoint or stops with an error |
| Free GPU limits and disconnections interrupted training | Saved a checkpoint every epoch and resumed (YOLOv8s from epoch 17, Faster R-CNN from epoch 5) |
| Downloads timed out | Retries on timeouts and connection errors, and failed files are listed |
| No GPU and about 18 GB of free disk on the development laptop | Trained on Colab T4 GPUs and used the laptop for code and small tests |

## Testing and reproducibility

- Fixed seed (42) for the subset, the split and training; the dataset is pinned to one revision.
- The shared scorer is tested: perfect predictions give mAP 1.0, empty predictions give 0, shifted boxes give a lower mAP@0.5:0.95, and duplicates and wrong classes lower the score.
- Checkpoints are saved every epoch and training can resume.
- 29 unit tests cover the data pipeline, the three models, the evaluator, the comparison and photo scripts, and the app. They pass from a fresh clone of this repository on a clean Python 3.11 environment.
- Every decision, reason and number is logged in [`docs/DECISIONS_AND_FACTS.md`](docs/DECISIONS_AND_FACTS.md), and every change in [`CHANGELOG.md`](CHANGELOG.md).

## Repository structure

```
app/          Streamlit demo (app.py, inference.py, ui.py) and weights/
configs/      Settings for each model and the data pipeline
docs/         DECISIONS_AND_FACTS.md: every decision, with reasons and numbers
notebooks/    01 data exploration, 02-04 training (Colab), 05 comparison
results/      metrics/ (CSV scores) and plots/ (charts)
scripts/      prepare_data, train, compare_models, predict, failure_gallery, check_labels
src/          data pipeline, models, shared evaluator, utilities
tests/        unit tests
```

## Setup and reproduction

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest tests/ -v
```

<details>
<summary>Reproduce the training and results (needs a GPU, we used Colab T4)</summary>

```
python scripts/prepare_data.py                      # fixed subset, seed 42, all 7 sources
python scripts/train.py --model baseline --epochs 20
python scripts/train.py --model yolov8 --epochs 30
python scripts/train.py --model faster_rcnn --epochs 10
python scripts/train.py --model yolov8 --eval-only  # re-score a saved model
python scripts/compare_models.py                    # tables and charts
```

The Colab notebooks `notebooks/02_train_baseline.ipynb`, `03_train_yolov8.ipynb` and `04_train_faster_rcnn.ipynb` run these steps and save checkpoints to Google Drive. Use `--help` on `scripts/predict.py`, `scripts/failure_gallery.py` and `scripts/check_labels.py` for the photo-testing, failure-example and label-check tools.

</details>

**Checkpoints:** all trained models are in this [Google Drive folder](https://drive.google.com/drive/folders/1VZovwkcRSOGTvojQDyxnLthp0uiyWlKh?usp=sharing). The YOLOv8s weights also ship in `app/weights/yolov8s_best.pt`, so the demo runs straight from a clone. The Faster R-CNN file is 330 MB, over GitHub's 100 MB limit, so it stays on Drive.

## Team

| Name | Registration |
|---|---|
| Muhammad Aliyan Manzoor | F24607065 |
| Muhammad Mobeen Mansoor | F24607066 |
| Abdul Hanan Saqlain | F24607095 |
| Muhammad Shoaib | F24607099 |

Supervisor: **Lec. Qasim Safeer**. Department of Computer Science (AI), National University of Technology (NUTECH), Islamabad. Session 2024-2028.

**Development process:** planning and review were assisted by Claude; code was written with Google Antigravity under our review.

**Credits:** RDD2022 (Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection", arXiv:2209.08538), Ultralytics YOLOv8, PyTorch and torchvision.