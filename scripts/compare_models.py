#!/usr/bin/env python3
"""Compare trained models from saved unified-evaluator CSVs.

Reads ``results/metrics/{baseline_cnn,yolov8,faster_rcnn}_metrics.csv``
(skipping any that are missing with a warning), writes:
  - ``results/metrics/comparison.csv``
  - ``results/metrics/comparison.md``
and saves comparison charts to ``results/plots/``:
  - ``comparison_map.png``
  - ``comparison_per_class_recall.png``
  - ``comparison_fps.png``
  - ``comparison_training_curves.png``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_FILES = {
    "baseline_cnn": "baseline_cnn_metrics.csv",
    "yolov8": "yolov8_metrics.csv",
    "faster_rcnn": "faster_rcnn_metrics.csv",
}
CLASSES = ["D00", "D10", "D20", "D40"]


def build_comparison(
    metrics_dir: str | Path = "results/metrics",
    plots_dir: str | Path = "results/plots",
) -> pd.DataFrame:
    """Load available model metrics CSVs, write comparison table + plots."""
    metrics_dir = Path(metrics_dir)
    plots_dir = Path(plots_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for model_name, fname in MODEL_FILES.items():
        path = metrics_dir / fname
        if not path.exists():
            print(f"[warn] Missing {path} — skipping {model_name}.")
            continue
        df = pd.read_csv(path)
        if "model" not in df.columns:
            df["model"] = model_name
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No model metrics CSVs found in {metrics_dir}.")

    combined = pd.concat(frames, ignore_index=True)

    # Order columns cleanly
    core_cols = ["model", "split", "mAP@0.5", "mAP@0.5:0.95", "FPS"]
    per_cls_cols = [
        f"{c}_{m}" for c in CLASSES for m in ("precision", "recall", "f1")
        if f"{c}_{m}" in combined.columns
    ]
    other_cols = [c for c in combined.columns if c not in core_cols + per_cls_cols]
    combined = combined[[c for c in core_cols + per_cls_cols + other_cols if c in combined.columns]]

    comp_csv = metrics_dir / "comparison.csv"
    combined.to_csv(comp_csv, index=False)
    print(f"Saved {comp_csv}")

    # Markdown table
    display_cols = [c for c in core_cols + per_cls_cols if c in combined.columns]
    md_df = combined[display_cols].copy()
    for col in md_df.columns:
        if col not in ("model", "split"):
            md_df[col] = md_df[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "-")

    header = "| " + " | ".join(md_df.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(md_df.columns)) + " |"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in md_df.to_numpy()]
    comp_md = metrics_dir / "comparison.md"
    comp_md.write_text("\n".join([header, sep, *rows]) + "\n", encoding="utf-8")
    print(f"Saved {comp_md}")

    _plot_map(combined, plots_dir / "comparison_map.png")
    _plot_per_class_recall(combined, plots_dir / "comparison_per_class_recall.png")
    _plot_fps(combined, plots_dir / "comparison_fps.png")
    _plot_training_curves(metrics_dir, plots_dir / "comparison_training_curves.png")

    return combined


def _plot_map(df: pd.DataFrame, out_path: Path) -> None:
    models = list(dict.fromkeys(df["model"]))
    splits = [s for s in ("test", "test_unseen") if s in df["split"].values]
    if not splits:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(models))
    width = 0.35

    for ax, metric in zip(axes, ["mAP@0.5", "mAP@0.5:0.95"]):
        for idx, sp in enumerate(splits):
            vals = []
            for m in models:
                sub = df[(df["model"] == m) & (df["split"] == sp)]
                vals.append(float(sub[metric].iloc[0]) if len(sub) else 0.0)
            offset = (idx - (len(splits) - 1) / 2) * width
            label = "test" if sp == "test" else "India (test_unseen)"
            ax.bar(x + offset, vals, width, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15)
        ax.set_ylabel(metric)
        ax.set_ylim(0, max(0.1, df[metric].max() * 1.18))
        ax.set_title(f"{metric} — test vs. India")
        ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_recall(df: pd.DataFrame, out_path: Path) -> None:
    sub = df[df["split"] == "test"] if "test" in df["split"].values else df
    models = list(dict.fromkeys(sub["model"]))
    x = np.arange(len(CLASSES))
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(models):
        row = sub[sub["model"] == m].iloc[0]
        vals = [float(row.get(f"{c}_recall", 0.0)) for c in CLASSES]
        offset = (i - (len(models) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Recall (conf=0.25)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class Recall by Model (test split)")
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_fps(df: pd.DataFrame, out_path: Path) -> None:
    sub = df[df["split"] == "test"] if "test" in df["split"].values else df
    models = list(dict.fromkeys(sub["model"]))
    fps_vals = [float(sub[sub["model"] == m]["FPS"].iloc[0]) for m in models]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(models, fps_vals, color=["#718096", "#2b6cb0", "#805ad5"][: len(models)])
    for bar, v in zip(bars, fps_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(fps_vals, default=1) * 0.02, f"{v:.1f}", ha="center")
    ax.set_ylabel("Frames per second (FPS)")
    ax.set_title("Inference Speed Comparison")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(metrics_dir: Path, out_path: Path) -> None:
    logs = sorted(metrics_dir.glob("*_train_log.csv"))
    yolo_csv = PROJECT_ROOT / "checkpoints" / "yolov8" / "train" / "results.csv"
    if not logs and not yolo_csv.exists():
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for log_path in logs:
        df_l = pd.read_csv(log_path)
        name = log_path.stem.replace("_train_log", "")
        if "train_loss_total" in df_l.columns:
            ax.plot(df_l["epoch"], df_l["train_loss_total"], label=f"{name} train_loss")
        if "val_loss_total" in df_l.columns:
            ax.plot(df_l["epoch"], df_l["val_loss_total"], linestyle="--", label=f"{name} val_loss")

    if yolo_csv.exists():
        df_y = pd.read_csv(yolo_csv)
        df_y.columns = [c.strip() for c in df_y.columns]
        loss_cols = [c for c in ("train/box_loss", "train/cls_loss", "train/dfl_loss") if c in df_y.columns]
        if loss_cols and "epoch" in df_y.columns:
            ax.plot(df_y["epoch"], df_y[loss_cols].sum(axis=1), label="yolov8 train_loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained models")
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--plots-dir", default="results/plots")
    args = parser.parse_args()
    build_comparison(PROJECT_ROOT / args.metrics_dir, PROJECT_ROOT / args.plots_dir)


if __name__ == "__main__":
    main()
