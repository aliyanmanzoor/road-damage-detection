#!/usr/bin/env python3
"""End-to-end data preparation pipeline.

Usage::

    # Full dataset (e.g. on Google Colab / Kaggle)
    python scripts/prepare_data.py

    # Specific countries only (e.g. local laptop testing)
    python scripts/prepare_data.py --countries Czech United_States --small-subset

    # Skip download (data already in data/raw/)
    python scripts/prepare_data.py --skip-download
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data.download import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    DEFAULT_SUBSET_COUNTS,
    download_rdd2022,
    verify_dataset,
)
from src.data.parse_voc import parse_all_countries
from src.data.parse_yolo_raw import parse_all_countries_yolo
from src.data.split import split_annotations, save_splits
from src.data.clean import clean_and_resize_split
from src.data.prepare_yolo import prepare_yolo_dataset
from src.utils.seed import seed_everything


def _detect_raw_format(raw_dir: Path, countries: list[str]) -> str:
    """Detect whether raw_dir uses flattened YOLO labels or VOC XMLs."""
    for country in countries:
        if (raw_dir / country / "labels").exists():
            return "yolo_raw"
        if (raw_dir / country / "train" / "annotations" / "xmls").exists():
            return "voc"
    return "yolo_raw"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RDD2022 dataset")
    parser.add_argument(
        "--config", type=str, default="configs/base.yaml",
        help="Path to base config YAML",
    )
    parser.add_argument(
        "--countries", nargs="+", default=None,
        help="Subset of countries to download and process (default: all in config)",
    )
    parser.add_argument(
        "--small-subset", action="store_true",
        help="Use a small subset (200 train) for quick plumbing tests",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Download all 38,385 images instead of the Plan B ~15,500-image subset",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip downloading (assume data is already in raw_dir)",
    )
    parser.add_argument(
        "--skip-yolo", action="store_true",
        help="Skip YOLO format conversion",
    )
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["seed"])

    raw_dir = PROJECT_ROOT / cfg["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["processed_dir"]
    countries = args.countries if args.countries is not None else cfg["countries"]
    holdout = cfg["holdout_country"]
    image_size = cfg["image_size"]

    small_subset = args.small_subset or cfg.get("small_subset", False)
    small_size = cfg.get("small_subset_size", 200)

    print("\n" + "=" * 60)
    print("STEP 1: Download RDD2022 (Hugging Face)")
    print("=" * 60)

    if args.skip_download:
        print("[skip] Download skipped (--skip-download)")
    else:
        subset_counts = None if args.full else cfg.get("subset_counts", DEFAULT_SUBSET_COUNTS)
        download_rdd2022(
            raw_dir,
            countries=countries,
            repo_id=cfg.get("hf_repo_id", DEFAULT_REPO_ID),
            revision=cfg.get("hf_revision", DEFAULT_REVISION),
            subset_counts=subset_counts,
            seed=cfg["seed"],
        )

    print("\nVerifying dataset...")
    verify_dataset(raw_dir, countries)

    print("\n" + "=" * 60)
    print("STEP 2: Parse annotations")
    print("=" * 60)

    fmt = _detect_raw_format(raw_dir, countries)
    print(f"Detected raw annotation format: {fmt}")
    if fmt == "voc":
        all_annotations = parse_all_countries(raw_dir, countries)
    else:
        all_annotations = parse_all_countries_yolo(raw_dir, countries)

    print("\n" + "=" * 60)
    print("STEP 3: Split into train/val/test + unseen")
    print("=" * 60)

    splits = split_annotations(
        all_annotations,
        holdout_country=holdout,
        ratios=cfg["split_ratios"],
        seed=cfg["split_seed"],
        small_subset=small_subset,
        small_subset_size=small_size,
    )

    print("\n" + "=" * 60)
    print("STEP 4: Clean and resize images")
    print("=" * 60)

    processed_splits = {}
    for split_name, annotations in splits.items():
        print(f"\nProcessing {split_name}...")
        processed = clean_and_resize_split(
            annotations, processed_dir, split_name, image_size
        )
        processed_splits[split_name] = processed

    print("\nSaving processed annotations...")
    save_splits(processed_splits, processed_dir)

    if not args.skip_yolo:
        print("\n" + "=" * 60)
        print("STEP 5: Convert to YOLO format")
        print("=" * 60)

        prepare_yolo_dataset(processed_dir, PROJECT_ROOT)
    else:
        print("\n[skip] YOLO conversion skipped (--skip-yolo)")

    print("\n" + "=" * 60)
    print("DATA PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Processed data: {processed_dir}")
    print(f"  Splits: {', '.join(processed_splits.keys())}")
    for name, data in processed_splits.items():
        print(f"    {name:12s}: {len(data):5d} images")


if __name__ == "__main__":
    main()
