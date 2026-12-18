# Road Damage and Pothole Detection System

A deep-learning system that finds road damage in photos, draws a box around each damaged spot and names its type. We trained and compared three detectors (a baseline CNN built from scratch, YOLOv8s and Faster R-CNN) with one shared scorer, and wrapped the best fast model in a Streamlit demo.

Course project for CS-380 Artificial Neural Network and Deep Learning, NUTECH Islamabad.

**Contents:** [At a glance](#at-a-glance) · [Why it matters](#why-it-matters) · [Demo](#demo) · [Dataset](#dataset) · [Method](#method) · [Results](#results) · [Limitations](#limitations-and-future-work) · [Repository](#repository-structure) · [Reproduce](#setup-and-reproduction) · [Team](#team)

## At a glance

| | |
|---|---|
| Task | Object detection: box each damaged spot and name its type |
| Classes | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole |
| Data | RDD2022 (Arya et al.): a fixed 15,500-image subset of the 38,385 labeled images |
| Models | Baseline CNN (from scratch), YOLOv8s, Faster R-CNN (ResNet50-FPN v2) |
| Most accurate | Faster R-CNN, mAP@0.5 of 0.641 on the normal test split |
| Fastest | YOLOv8s, about 75 images/s on a Colab T4, with almost the same accuracy |
| Unseen roads (India) | Hard for every model: best mAP@0.5 is 0.069 |

## Why it matters

Damaged roads cause accidents, wear out vehicles and slow traffic. Damage is mostly found by people inspecting roads by hand, which is slow and expensive, so a lot of it stays unreported for months. Our idea is a phone on a car dashboard that collects photos during a normal drive, and a model that marks the damage in them. The motivation is local: Rawalpindi and Islamabad have major road construction going on.

## Demo

```
python -m streamlit run app/app.py
```

The model file is `app/weights/yolov8s_best.pt` (YOLOv8s, 22 MB, runs on a laptop CPU).

- **Detect:** upload road photos, adjust the confidence threshold, see the annotated photo, counts per damage type and a detections table, and download the PNG or CSV.
- **Model results:** the comparison of the three models, read from `results/metrics/comparison.csv`.
- **About:** the classes, how the models were trained, and the limitations.

<!-- ![Demo](docs/images/demo.png) -->

## Dataset

- **Source:** RDD2022, the multi-national Road Damage Dataset (Arya et al., arXiv:2209.08538), loaded from the Hugging Face copy `dronefreak/RDD2022`, pinned to revision `d2be3c74e2bb74c43bb11322411a6d70619b888e` (licence CC BY-SA 4.0).
- **Size:** 47,420 images from six countries, of which 38,385 have public labels. The official test images have no public labels, so we made our own split.
- **Our subset:** a fixed random sample (seed 42) of 15,500 labeled images, 24,296 boxes: Japan 4,000, India 3,000, Norway 2,000, United States 2,000, Czech 1,500, China (drone) 1,500, China (motorbike) 1,500.
- **Boxes per class in the subset:** D00 10,415 · D10 5,273 · D20 4,348 · D40 4,260.
- **Split (seed 42):** India is held out entirely as the unseen-roads test (3,000 images). The other six sources are split 80/10/10 per country: train 10,000, validation 1,250, test 1,250.
- **Pothole labels exist only in Japan, India and both China sets.** Czech, Norway and United States have none.
- **Reproducing the subset:** run `prepare_data.py` with its defaults (all 7 sources, seed 42). Passing `--countries` selects a different sample.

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
| Baseline CNN | Five convolution blocks and a single-shot grid head, no pretrained weights | 20 epochs |
| YOLOv8s | Pretrained YOLOv8s fine-tuned on our data (transfer learning) | 30 epochs, early stopping patience 8 |
| Faster R-CNN | Torchvision ResNet50-FPN v2 pretrained on COCO, new head for 4 classes | 10 epochs, SGD with step schedule |

All three trained on Google Colab T4 GPUs at 640 x 640 with seed 42. YOLOv8s was paused after epoch 16 and resumed from epoch 17, and Faster R-CNN was resumed from epoch 5 on another account, after Colab GPU limits. Because of that resume, the Faster R-CNN training log covers only the later run.

**One scorer for all models** (`src/engine/evaluator.py`): mAP uses every prediction down to confidence 0.001 (up to 300 per image); precision, recall and F1 use a common confidence of 0.25. Speed is measured by the same evaluator on a Colab T4.

## Results

**Normal test split (1,250 images from the training countries) and India (3,000 unseen images):**

| Model | mAP@0.5 test | mAP@0.5:0.95 test | mAP@0.5 India | mAP@0.5:0.95 India | Images/s |
|---|---|---|---|---|---|
| Baseline CNN | 0.0912 | 0.0221 | 0.0087 | 0.0017 | 59.9 |
| YOLOv8s | 0.6251 | **0.3247** | 0.0416 | 0.0175 | **75.2** |
| Faster R-CNN | **0.6413** | 0.3244 | **0.0685** | **0.0280** | 6.4 |

Full per-class precision, recall and F1 for every model are in `results/metrics/comparison.md`. Charts are in `results/plots/`:

![mAP comparison](results/plots/comparison_map.png)
![Per-class recall](results/plots/comparison_per_class_recall.png)

**What the numbers say**

- **Pretrained models win by a wide margin.** On the normal test split YOLOv8s and Faster R-CNN score about seven times the from-scratch baseline in mAP@0.5.
- **Accuracy against speed.** Faster R-CNN is slightly ahead in mAP@0.5 and the two tie in the stricter mAP@0.5:0.95, but YOLOv8s runs about 12 times faster, which is why it powers the demo.
- **Potholes are the strongest class.** On the normal test split Faster R-CNN finds 315 of 375 potholes (recall 0.84) and YOLOv8s finds 271 (recall 0.72).
- **Unseen roads are hard.** On India every model scores below 0.07 mAP@0.5. YOLOv8s finds 5 of 520 potholes there and Faster R-CNN finds 55. A visual check of India's labels (`results/plots/india_label_check.png`) shows boxes placed on the road surface, so we found no coordinate error. The labels look coarse and the scenes (dusty roads, construction zones) differ strongly from our training data, which we think explains much of the gap, though we have not proven it.

<!-- PAKISTAN-RESULTS -->

## Limitations and future work

- We used about 40% of the labeled data, one training run per model, and no confidence intervals.
- A random split can score a little too well, because neighbouring road photos look alike. The India test is the honest check.
- Czech, Norway and United States have no pothole labels, which may mean potholes there were not labeled.
- India results are very low and its labels look coarse. We have not tested whether training with some Indian data would help.
- We have no labeled Pakistani photos, so results on Pakistani roads are not measured by scores.
- Speed numbers come from one Colab T4 and our evaluator's timing.
- The demo is a research aid, not a safety or engineering inspection tool.

Future work: train on all 38,385 images, add Indian data, try larger YOLO variants, and label a small set of Pakistani photos for a proper local test.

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

**Checkpoints:** the YOLOv8s weights are in `app/weights/yolov8s_best.pt`. The baseline and Faster R-CNN checkpoints are on Google Drive: LINK-TO-ADD.

## Team

| Name | Registration |
|---|---|
| Muhammad Aliyan Manzoor | F24607065 |
| Muhammad Mobeen Mansoor | F24607066 |
| Abdul Hanan Saqlain | F24607095 |
| Muhammad Shoaib | F24607099 |

Supervisor: **Lec. Qasim Safeer**. Department of Computer Science (AI), National University of Technology (NUTECH), Islamabad. Session 2024-2028.


**Credits:** RDD2022 (Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection", arXiv:2209.08538), Ultralytics YOLOv8, PyTorch and torchvision.