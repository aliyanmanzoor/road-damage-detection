"""Download and flatten the RDD2022 dataset from Hugging Face.

Source: https://huggingface.co/datasets/dronefreak/RDD2022 (CC BY-SA 4.0)
Original dataset: Arya et al., arXiv:2209.08538.

The Hugging Face repo stores images and YOLO-format labels across
``data/{images,labels}/{train,valid,test}/shard_NNN/<Country>_*.{jpg,txt}``.
We ignore the HF repo's splits, download only the requested countries
(with resume support via ``huggingface_hub``), and flatten each country
into::

    data/raw/<Country>/
    ├── images/   (*.jpg)
    └── labels/   (*.txt)
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = "dronefreak/RDD2022"
DEFAULT_REVISION = "d2be3c74e2bb74c43bb11322411a6d70619b888e"

ALL_COUNTRIES = [
    "China_Drone",
    "China_MotorBike",
    "Czech",
    "India",
    "Japan",
    "Norway",
    "United_States",
]


def _country_already_downloaded(raw_dir: Path, country: str) -> bool:
    """Return True only if images/ and labels/ exist and every image has a .txt label."""
    img_dir = raw_dir / country / "images"
    lbl_dir = raw_dir / country / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        return False

    img_stems = {p.stem for p in img_dir.glob("*.jpg")}
    if not img_stems:
        return False

    lbl_stems = {p.stem for p in lbl_dir.glob("*.txt")}
    missing = img_stems - lbl_stems
    if missing:
        print(
            f"  [incomplete] {country}: {len(missing)} image(s) missing .txt label files — will re-sync"
        )
        return False
    return True


def download_rdd2022(
    raw_dir: str | Path,
    countries: list[str] | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
) -> Path:
    """Download requested countries from Hugging Face and flatten into raw_dir.

    Args:
        raw_dir:   Destination root (e.g. ``data/raw``).
        countries: List of country prefixes to download. None = all 7.
        repo_id:   Hugging Face dataset repository ID.
        revision:  Exact git commit SHA to pin for reproducibility.

    Returns:
        Path to raw_dir.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if countries is None:
        countries = list(ALL_COUNTRIES)

    missing = []
    for country in countries:
        if country not in ALL_COUNTRIES:
            print(f"  [warn] Unknown country '{country}', skipping")
            continue
        if _country_already_downloaded(raw_dir, country):
            print(f"  [skip] {country} already present in {raw_dir / country}")
        else:
            missing.append(country)

    if not missing:
        print(f"\nAll requested countries already present at {raw_dir}")
        return raw_dir

    # Build allow_patterns for only the requested countries (images + labels)
    allow_patterns: list[str] = []
    for c in missing:
        allow_patterns.append(f"data/images/*/*/{c}_*.jpg")
        allow_patterns.append(f"data/labels/*/*/{c}_*.txt")

    tmp_dir = raw_dir / "_hf_download"
    print(f"\nDownloading {missing} from hf://{repo_id}@{revision[:12]}...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(tmp_dir),
        allow_patterns=allow_patterns,
    )

    # Flatten shards/splits into data/raw/<Country>/{images,labels}/
    for country in missing:
        img_out = raw_dir / country / "images"
        lbl_out = raw_dir / country / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        moved_imgs = 0
        for src in (tmp_dir / "data" / "images").rglob(f"{country}_*.jpg"):
            shutil.move(str(src), str(img_out / src.name))
            moved_imgs += 1

        moved_lbls = 0
        for src in (tmp_dir / "data" / "labels").rglob(f"{country}_*.txt"):
            shutil.move(str(src), str(lbl_out / src.name))
            moved_lbls += 1

        print(f"  [ready] {country:18s}  images={moved_imgs:,}  labels={moved_lbls:,}")

    # Clean up temporary HF download directory
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nRDD2022 ready at {raw_dir}")
    return raw_dir


def verify_dataset(raw_dir: str | Path, countries: list[str]) -> dict:
    """Verify the downloaded dataset structure and print statistics."""
    raw_dir = Path(raw_dir)
    stats = {}

    for country in countries:
        # Support both flattened HF YOLO layout and legacy VOC XML layout
        img_dir = raw_dir / country / "images"
        lbl_dir = raw_dir / country / "labels"
        if not img_dir.exists():
            img_dir = raw_dir / country / "train" / "images"
            lbl_dir = raw_dir / country / "train" / "annotations" / "xmls"

        n_images = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
        n_labels = (
            len(list(lbl_dir.glob("*.txt"))) + len(list(lbl_dir.glob("*.xml")))
            if lbl_dir.exists()
            else 0
        )

        stats[country] = {"images": n_images, "annotations": n_labels}
        status = "OK" if n_images > 0 and n_labels > 0 else "MISSING"
        print(f"  [{status:7s}] {country:20s}  images={n_images:5d}  annotations={n_labels:5d}")

    return stats


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Download RDD2022 from Hugging Face")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--countries", nargs="+", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    countries = args.countries or cfg["countries"]
    download_rdd2022(
        cfg["raw_dir"],
        countries=countries,
        repo_id=cfg.get("hf_repo_id", DEFAULT_REPO_ID),
        revision=cfg.get("hf_revision", DEFAULT_REVISION),
    )
    verify_dataset(cfg["raw_dir"], countries)
