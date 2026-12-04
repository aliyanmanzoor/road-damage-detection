# Road Damage Detection System

> CS-380 Artificial Neural Network and Deep Learning — Semester Project

Detect and classify road surface damage into 4 categories using deep learning:

| Code | Damage Type |
|------|-------------|
| D00  | Longitudinal Crack |
| D10  | Transverse Crack |
| D20  | Alligator Crack |
| D40  | Pothole |

## Models

| # | Model | Type |
|---|-------|------|
| 1 | Baseline CNN | From scratch (floor score) |
| 2 | YOLOv8-s | Transfer learning (Ultralytics) |
| 3 | Faster R-CNN (ResNet-50-FPN-v2) | Transfer learning (torchvision) |

## Quick Start

```bash
# 1. Clone
git clone https://github.com/aliyanmanzoor/road-damage-detection.git
cd road-damage-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Prepare data (full dataset on Colab/Kaggle — ~10.3 GB)
python scripts/prepare_data.py

# 4. Or download only specific countries + small subset for local laptop testing
python scripts/prepare_data.py --countries Czech United_States --small-subset
```

## Repository Structure

```
road-damage-detection/
├── configs/            # Hyperparameter YAML files
├── src/                # Core library
│   ├── data/           #   Data pipeline (download, parse, split, augment)
│   ├── models/         #   Model definitions
│   ├── engine/         #   Training loops & unified evaluator
│   └── utils/          #   Seeding, visualization, logging
├── scripts/            # CLI entry points
├── notebooks/          # Colab/Kaggle-ready notebooks
├── app/                # Streamlit demo
├── docs/               # Design decisions log
├── results/            # Metrics, plots, sample predictions
└── tests/              # Unit tests
```

## Dataset

**Original paper:** Arya et al., *RDD2022: A multi-national image dataset for automatic Road Damage Detection* ([arXiv:2209.08538](https://arxiv.org/abs/2209.08538)), [official repo](https://github.com/sekilab/RoadDamageDetector).

Data is loaded from the Hugging Face copy ([`dronefreak/RDD2022`](https://huggingface.co/datasets/dronefreak/RDD2022), license **CC BY-SA 4.0**), pinned to exact commit **`d2be3c74e2bb74c43bb11322411a6d70619b888e`** for full reproducibility across machines.

- **Publicly labeled images:** `38,385` images across 6 countries (`Japan`, `India`, `Czech`, `Norway`, `United_States`, `China_Drone`, `China_MotorBike`).
- **Why our own test split:** The official RDD2022 challenge test set (~9,035 images) has no public labels, so we ignore the HF repo's splits, flatten all labeled images, and create our own reproducible split (seed `42`):
  - **Training countries:** Japan, United States, Czech, Norway, China (Drone + MotorBike) — split `80/10/10` train/val/test per country.
  - **Held-out country:** `India` (7,706 images, 1,372 potholes) — kept completely separate as the unseen-roads generalization test.
- **Visual sanity checks:** Sample ground-truth box checks are saved in [`docs/sample_checks/`](docs/sample_checks/).

## Model Weights

Trained model weights are **not** stored in this repository.  After training,
checkpoints are saved to `checkpoints/<model_name>/` (git-ignored).  To share
weights, upload them to Google Drive or Kaggle Datasets and add the link here:

| Model | Weights Link |
|-------|-------------|
| Baseline CNN | *TBD after Stage 3* |
| YOLOv8 | *TBD after Stage 4* |
| Faster R-CNN | *TBD after Stage 5* |

## Evaluation

All three models are scored by the **same unified evaluator**
(`src/engine/evaluator.py`) — no framework's built-in metrics are used for
the final comparison.  Metrics: per-class P / R / F1, mAP@0.5, mAP@0.5:0.95,
and inference FPS.

## Design Decisions & Project Facts

See [docs/DECISIONS_AND_FACTS.md](docs/DECISIONS_AND_FACTS.md) for a running log of every design choice, rationale, evidence, and verified project facts.

## License

This project is for academic use (CS-380 course submission).
