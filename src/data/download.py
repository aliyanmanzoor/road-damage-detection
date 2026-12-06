"""Download and flatten the RDD2022 dataset from Hugging Face.

Source: https://huggingface.co/datasets/dronefreak/RDD2022 (CC BY-SA 4.0)
Original dataset: Arya et al., arXiv:2209.08538.

Plan B (default):
  Lists repo files once via the HF API (no image downloads), picks a fixed
  random sample per country (seed 42, ~15,500 images total) to stay well
  under Hugging Face HTTP 429 rate limits, and downloads only those images
  and their matching ``.txt`` labels using 8 gentle workers (single GET per
  file, no HEAD requests, Retry-After backoff on 429, skip existing files).
  Pass ``subset_counts=None`` (or ``--full``) to download all 38,385 images.
"""

from __future__ import annotations

import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi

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

DEFAULT_SUBSET_COUNTS: dict[str, int] = {
    "Japan": 4000,
    "India": 3000,
    "Norway": 2000,
    "United_States": 2000,
    "Czech": 1500,
    "China_Drone": 1500,
    "China_MotorBike": 1500,
}


def _country_already_downloaded(
    raw_dir: Path,
    country: str,
    expected_count: int | None = None,
) -> bool:
    """Return True if images/ and labels/ exist, every image has a .txt, and count is met."""
    img_dir = raw_dir / country / "images"
    lbl_dir = raw_dir / country / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        return False

    img_stems = {p.stem for p in img_dir.glob("*.jpg")}
    if not img_stems:
        return False

    if expected_count is not None and len(img_stems) < expected_count:
        return False

    lbl_stems = {p.stem for p in lbl_dir.glob("*.txt")}
    missing = img_stems - lbl_stems
    if missing:
        print(
            f"  [incomplete] {country}: {len(missing)} image(s) missing .txt label files — will re-sync"
        )
        return False
    return True


def _extract_country_from_filename(fname: str) -> str:
    if fname.startswith("China_Drone_"):
        return "China_Drone"
    if fname.startswith("China_MotorBike_"):
        return "China_MotorBike"
    if fname.startswith("United_States_"):
        return "United_States"
    return fname.split("_")[0]


def select_country_files(
    repo_files: list[str],
    countries: list[str],
    subset_counts: dict[str, int] | None = None,
    seed: int = 42,
) -> dict[str, list[tuple[str, str]]]:
    """Select (image_rpath, label_rpath) pairs per country from HF repo file list."""
    imgs_by_country: dict[str, dict[str, str]] = {c: {} for c in countries}
    lbls_by_country: dict[str, dict[str, str]] = {c: {} for c in countries}

    for rpath in repo_files:
        if not rpath.startswith("data/"):
            continue
        parts = rpath.split("/")
        fname = parts[-1]
        if rpath.startswith("data/images/") and fname.endswith(".jpg"):
            c = _extract_country_from_filename(fname)
            if c in imgs_by_country:
                imgs_by_country[c][fname[:-4]] = rpath
        elif rpath.startswith("data/labels/") and fname.endswith(".txt"):
            c = _extract_country_from_filename(fname)
            if c in lbls_by_country:
                lbls_by_country[c][fname[:-4]] = rpath

    rng = random.Random(seed)
    selected: dict[str, list[tuple[str, str]]] = {}

    for c in countries:
        stems = sorted(set(imgs_by_country[c].keys()) & set(lbls_by_country[c].keys()))
        pairs = [(imgs_by_country[c][st], lbls_by_country[c][st]) for st in stems]
        if subset_counts is not None and c in subset_counts:
            cap = subset_counts[c]
            if len(pairs) > cap:
                rng.shuffle(pairs)
                pairs = pairs[:cap]
        selected[c] = pairs

    return selected


def _download_one_file(
    session: requests.Session,
    url: str,
    dest: Path,
    max_retries: int = 5,
) -> str:
    """Download a single file via GET (no HEAD), retrying on timeouts, connection errors, 429, and 5xx.

    Returns:
        ``"skipped"``, ``"downloaded"``, or ``"failed"`` (never raises on transient errors).
    """
    if dest.exists():
        # Empty .txt is valid (background); empty .jpg is corrupt
        if dest.suffix == ".txt" or dest.stat().st_size > 0:
            return "skipped"

    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 200:
                dest.write_bytes(resp.content)
                return "downloaded"
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == max_retries:
                    print(f"  [warn] Failed {dest.name}: HTTP {resp.status_code} after {max_retries} retries")
                    return "failed"
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (2.0 ** attempt)
                time.sleep(min(wait_s, 60.0))
                continue
            print(f"  [warn] Failed {dest.name}: HTTP {resp.status_code}")
            return "failed"
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError) as exc:
            if attempt == max_retries:
                print(f"  [warn] Failed {dest.name}: {type(exc).__name__} after {max_retries} retries")
                return "failed"
            wait_s = min(2.0 ** attempt, 60.0)
            time.sleep(wait_s)
    return "failed"


def download_rdd2022(
    raw_dir: str | Path,
    countries: list[str] | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    subset_counts: dict[str, int] | None = DEFAULT_SUBSET_COUNTS,
    seed: int = 42,
    max_workers: int = 8,
) -> Path:
    """Download requested countries (fixed subset by default) from Hugging Face.

    Args:
        raw_dir:       Destination root (e.g. ``data/raw``).
        countries:     List of country prefixes. None = all 7.
        repo_id:       Hugging Face dataset repository ID.
        revision:      Exact git commit SHA to pin for reproducibility.
        subset_counts: Dict of ``country -> max_images`` (None = full dataset).
        seed:          Random seed for deterministic subset selection.
        max_workers:   Parallel GET workers (default 8).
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
        exp = subset_counts.get(country) if subset_counts else None
        if _country_already_downloaded(raw_dir, country, expected_count=exp):
            print(f"  [skip] {country} already present in {raw_dir / country}")
        else:
            missing.append(country)

    if not missing:
        print(f"\nAll requested countries already present at {raw_dir}")
        return raw_dir

    print(f"\nListing files from hf://{repo_id}@{revision[:12]} (no image downloads)...")
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
    selected = select_country_files(repo_files, missing, subset_counts=subset_counts, seed=seed)

    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}"
    jobs: list[tuple[str, Path]] = []
    for c in missing:
        img_out = raw_dir / c / "images"
        lbl_out = raw_dir / c / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        pairs = selected[c]
        print(f"  [plan] {c:18s}: {len(pairs):,} images ({len(pairs) * 2:,} files)")
        for img_rp, lbl_rp in pairs:
            jobs.append((f"{base_url}/{img_rp}", img_out / Path(img_rp).name))
            jobs.append((f"{base_url}/{lbl_rp}", lbl_out / Path(lbl_rp).name))

    total_jobs = len(jobs)
    print(f"Downloading {total_jobs:,} files with {max_workers} gentle workers...")
    session = requests.Session()
    done = 0
    downloaded = 0
    skipped = 0
    failed_jobs: list[tuple[str, Path]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_to_job = {ex.submit(_download_one_file, session, url, dest): (url, dest) for url, dest in jobs}
        for fut in as_completed(fut_to_job):
            status = fut.result()
            done += 1
            if status == "downloaded":
                downloaded += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed_jobs.append(fut_to_job[fut])
            if done % 500 == 0 or done == total_jobs:
                print(
                    f"  [progress] {done:,}/{total_jobs:,} files "
                    f"(downloaded={downloaded:,}, skipped={skipped:,}, failed={len(failed_jobs):,})",
                    flush=True,
                )

    if failed_jobs:
        print(f"\n[warn] {len(failed_jobs)} file(s) failed after retries:")
        for url, dest in failed_jobs:
            print(f"  - {dest} ({url})")
        print(f"Retrying {len(failed_jobs)} failed file(s) once...")
        still_failed: list[tuple[str, Path]] = []
        for url, dest in failed_jobs:
            if _download_one_file(session, url, dest) == "failed":
                still_failed.append((url, dest))
        if still_failed:
            print(f"[warn] {len(still_failed)} file(s) still failed after final retry:")
            for url, dest in still_failed:
                print(f"  - {dest}")
        else:
            print("All failed files succeeded on final retry.")

    print(f"\nRDD2022 ready at {raw_dir}")
    return raw_dir


def verify_dataset(raw_dir: str | Path, countries: list[str]) -> dict:
    """Verify the downloaded dataset structure and print statistics."""
    raw_dir = Path(raw_dir)
    stats = {}

    for country in countries:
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
    parser.add_argument("--full", action="store_true", help="Download all 38,385 images instead of Plan B subset")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    countries = args.countries or cfg["countries"]
    subset_counts = None if args.full else cfg.get("subset_counts", DEFAULT_SUBSET_COUNTS)
    download_rdd2022(
        cfg["raw_dir"],
        countries=countries,
        repo_id=cfg.get("hf_repo_id", DEFAULT_REPO_ID),
        revision=cfg.get("hf_revision", DEFAULT_REVISION),
        subset_counts=subset_counts,
        seed=cfg.get("seed", 42),
    )
    verify_dataset(cfg["raw_dir"], countries)
