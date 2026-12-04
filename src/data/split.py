"""Split parsed annotations into train / val / test + unseen country hold-out."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def split_annotations(
    annotations: list[dict[str, Any]],
    holdout_country: str = "India",
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    small_subset: bool = False,
    small_subset_size: int = 200,
) -> dict[str, list[dict[str, Any]]]:
    """Split annotations into train/val/test/test_unseen."""
    if ratios is None:
        ratios = {"train": 0.8, "val": 0.1, "test": 0.1}

    rng = random.Random(seed)

    holdout = [a for a in annotations if a["country"] == holdout_country]
    remaining = [a for a in annotations if a["country"] != holdout_country]

    if not holdout:
        print(
            f"[warn] Hold-out country '{holdout_country}' has 0 images in this subset "
            "— 'test_unseen' will be empty."
        )
    else:
        print(f"Hold-out ({holdout_country}): {len(holdout)} images")
    print(f"Remaining (for train/val/test): {len(remaining)} images")

    by_country: dict[str, list] = defaultdict(list)
    for ann in remaining:
        by_country[ann["country"]].append(ann)

    train_set, val_set, test_set = [], [], []

    for country, anns in sorted(by_country.items()):
        rng.shuffle(anns)
        n = len(anns)
        n_val = max(1, int(n * ratios["val"]))
        n_test = max(1, int(n * ratios["test"]))
        n_train = n - n_val - n_test

        train_set.extend(anns[:n_train])
        val_set.extend(anns[n_train : n_train + n_val])
        test_set.extend(anns[n_train + n_val :])

        print(f"  {country:20s}  train={n_train}  val={n_val}  test={n_test}")

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    rng.shuffle(test_set)
    rng.shuffle(holdout)

    if small_subset:
        print(f"\n[small-subset] Limiting each split to {small_subset_size} images")
        train_set = train_set[:small_subset_size]
        val_set = val_set[: small_subset_size // 4]
        test_set = test_set[: small_subset_size // 4]
        holdout = holdout[: small_subset_size // 4]

    splits = {
        "train": train_set,
        "val": val_set,
        "test": test_set,
        "test_unseen": holdout,
    }

    print(f"\n{'='*50}")
    print("Split summary:")
    for name, data in splits.items():
        n_boxes = sum(len(a["boxes"]) for a in data)
        print(f"  {name:12s}: {len(data):6d} images, {n_boxes:6d} boxes")

    return splits


def save_splits(
    splits: dict[str, list[dict[str, Any]]],
    output_dir: str | Path,
) -> None:
    """Save split annotation lists as JSON files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, data in splits.items():
        out_path = output_dir / f"{name}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Saved {out_path}  ({len(data)} images)")


def load_split(split_path: str | Path) -> list[dict[str, Any]]:
    """Load a saved split JSON file."""
    with open(split_path) as f:
        return json.load(f)
