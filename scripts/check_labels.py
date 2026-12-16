#!/usr/bin/env python3
"""Draw ground-truth boxes (no model) on N random images to verify labels by eye."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.vis import draw_boxes


def render_label_check_grid(
    split_json: str | Path,
    output_path: str | Path,
    country: str | None = None,
    num_images: int = 6,
    seed: int = 42,
) -> Path:
    """Sample ``num_images`` labeled frames and save a GT-box grid PNG."""
    with open(split_json, encoding="utf-8") as f:
        anns = json.load(f)

    if country is not None:
        anns = [a for a in anns if a["country"] == country]

    with_boxes = [a for a in anns if len(a["boxes"]) > 0]
    pool = with_boxes if with_boxes else anns
    if not pool:
        raise ValueError(f"No matching images found in {split_json} (country={country}).")

    rng = random.Random(seed)
    chosen = rng.sample(pool, k=min(num_images, len(pool)))

    n = len(chosen)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.8 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        if idx >= n:
            ax.axis("off")
            continue
        ann = chosen[idx]
        bgr = cv2.imread(ann["image_path"])
        drawn = draw_boxes(bgr, ann["boxes"], thickness=2, font_scale=0.6)
        ax.imshow(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{ann['image_id']} ({len(ann['boxes'])} boxes)", fontsize=9)
        ax.axis("off")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.suptitle(f"Ground-Truth Label Check ({country or Path(split_json).stem})", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved label check grid ({n} images) to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check ground-truth labels visually")
    parser.add_argument("--split", default="test_unseen", choices=["train", "val", "test", "test_unseen"])
    parser.add_argument("--country", default="India", help="Optional country filter (default India)")
    parser.add_argument("--num-images", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/plots")
    args = parser.parse_args()

    split_json = PROJECT_ROOT / "data" / "processed" / f"{args.split}.json"
    out_path = PROJECT_ROOT / args.output_dir / f"label_check_{args.split}.png"
    render_label_check_grid(
        split_json=split_json,
        output_path=out_path,
        country=args.country,
        num_images=args.num_images,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
