"""Download and extract the RDD2022 dataset.

The dataset is hosted on the CRDDC 2022 challenge S3 bucket.

Expected layout after extraction::

    data/raw/
    ├── China_Drone/train/{images,annotations/xmls}/
    ├── China_MotorBike/train/{images,annotations/xmls}/
    ├── Czech/train/{images,annotations/xmls}/
    ├── India/train/{images,annotations/xmls}/
    ├── Japan/train/{images,annotations/xmls}/
    ├── Norway/train/{images,annotations/xmls}/
    └── United_States/train/{images,annotations/xmls}/
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from tqdm import tqdm


COUNTRY_URLS: dict[str, str] = {
    "China_Drone":     "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_China_Drone.zip",
    "China_MotorBike": "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_China_MotorBike.zip",
    "Czech":           "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_Czech.zip",
    "India":           "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_India.zip",
    "Japan":           "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_Japan.zip",
    "Norway":          "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_Norway.zip",
    "United_States":   "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_United_States.zip",
}


def download_file(url: str, dest: Path) -> Path:
    """Download a file with a progress bar.  Skips if already exists."""
    import urllib.request

    if dest.exists():
        print(f"  [skip] {dest.name} already exists")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [download] {url}")
    print(f"  [dest]     {dest}")

    req = urllib.request.urlopen(url)
    total = int(req.headers.get("Content-Length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as pbar:
        while True:
            chunk = req.read(8192)
            if not chunk:
                break
            f.write(chunk)
            pbar.update(len(chunk))
    return dest


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive to dest_dir."""
    print(f"  [extract] {zip_path.name} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)


def download_rdd2022(
    raw_dir: str | Path,
    countries: list[str] | None = None,
) -> Path:
    """Download and extract RDD2022 for the specified countries."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if countries is None:
        countries = list(COUNTRY_URLS.keys())

    for country in countries:
        print(f"\n{'='*60}")
        print(f"Processing: {country}")
        print(f"{'='*60}")

        if country not in COUNTRY_URLS:
            print(f"  [warn] Unknown country '{country}', skipping")
            continue

        expected_dir = raw_dir / country / "train" / "images"
        if expected_dir.exists() and any(expected_dir.iterdir()):
            print(f"  [skip] {country} already extracted")
            continue

        zip_name = f"RDD2022_{country}.zip"
        zip_path = raw_dir / zip_name
        download_file(COUNTRY_URLS[country], zip_path)
        extract_zip(zip_path, raw_dir)
        zip_path.unlink()
        print(f"  [clean] Removed {zip_name}")

    print(f"\n✓ RDD2022 ready at {raw_dir}")
    return raw_dir


def verify_dataset(raw_dir: str | Path, countries: list[str]) -> dict:
    """Verify the dataset structure and print statistics."""
    raw_dir = Path(raw_dir)
    stats = {}

    for country in countries:
        img_dir = raw_dir / country / "train" / "images"
        xml_dir = raw_dir / country / "train" / "annotations" / "xmls"

        n_images = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
        n_xmls = len(list(xml_dir.glob("*.xml"))) if xml_dir.exists() else 0

        stats[country] = {"images": n_images, "annotations": n_xmls}
        status = "OK" if n_images > 0 and n_xmls > 0 else "MISSING"
        print(f"  [{status:7s}] {country:20s}  images={n_images:5d}  annotations={n_xmls:5d}")

    return stats


if __name__ == "__main__":
    import yaml

    with open("configs/base.yaml") as f:
        cfg = yaml.safe_load(f)

    download_rdd2022(cfg["raw_dir"], cfg["countries"])
    verify_dataset(cfg["raw_dir"], cfg["countries"])
