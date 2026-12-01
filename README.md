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

# 3. Prepare data (downloads ~8 GB)
python scripts/prepare_data.py

# 4. Quick test with small subset
python scripts/prepare_data.py --small-subset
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

[RDD2022](https://github.com/sekilab/RoadDamageDetector) — ~47,000 road
images from Japan, India, Czech Republic, Norway, United States, and China.

- **Training countries:** Japan, India, Czech, Norway, China (Drone + MotorBike)
- **Held-out country:** United States (unseen-roads generalization test)
- **Split:** 80/10/10 train/val/test within each training country (seed 42)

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

## Design Decisions

See [docs/DECISIONS.md](docs/DECISIONS.md) for a running log of every design
choice, with rationale and evidence.

## License

This project is for academic use (CS-380 course submission).
