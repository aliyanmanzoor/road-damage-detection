"""Parse flattened YOLO-format raw annotations into our unified format.

Reads ``data/raw/<Country>/{images/*.jpg, labels/*.txt}`` (downloaded from
Hugging Face ``dronefreak/RDD2022``) and outputs the exact same annotation
dict schema as ``parse_voc.py``::

    {
        "image_id":   "Czech_000010",
        "image_path": "data/raw/Czech/images/Czech_000010.jpg",
        "country":    "Czech",
        "width":      600,
        "height":     600,
        "boxes": [
            {"label": "D10", "xmin": 228, "ymin": 473, "xmax": 327, "ymax": 495},
        ],
    }
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

YOLO_ID_TO_CLASS = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40",
}


def parse_single_yolo_image(
    img_path: Path,
    lbl_path: Path,
    country: str,
) -> dict[str, Any] | None:
    """Parse one image + its corresponding YOLO .txt label file."""
    if not img_path.exists():
        return None

    try:
        with Image.open(img_path) as im:
            width, height = im.size
    except Exception:
        return None

    if not lbl_path.exists():
        raise FileNotFoundError(
            f"Missing label file for {img_path}: expected {lbl_path}. "
            "Every image in the Hugging Face RDD2022 dataset must have a matching .txt file "
            "(empty if background). Re-run download to sync incomplete files."
        )

    boxes: list[dict[str, Any]] = []
    text = lbl_path.read_text(encoding="utf-8").strip()
    if text:
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if cls_id not in YOLO_ID_TO_CLASS:
                continue

            xc, yc, bw, bh = map(float, parts[1:5])
            xmin = int(round((xc - bw / 2.0) * width))
            ymin = int(round((yc - bh / 2.0) * height))
            xmax = int(round((xc + bw / 2.0) * width))
            ymax = int(round((yc + bh / 2.0) * height))

            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(width, xmax)
            ymax = min(height, ymax)

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append({
                "label": YOLO_ID_TO_CLASS[cls_id],
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            })

    return {
        "image_id": img_path.stem,
        "image_path": str(img_path),
        "country": country,
        "width": width,
        "height": height,
        "boxes": boxes,
    }


def parse_country_yolo(raw_dir: Path, country: str) -> list[dict[str, Any]]:
    """Parse all images and YOLO .txt labels for a single country."""
    img_dir = raw_dir / country / "images"
    lbl_dir = raw_dir / country / "labels"
    if not img_dir.exists():
        print(f"  [warn] No images directory found for {country}")
        return []

    img_files = sorted(img_dir.glob("*.jpg"))
    annotations: list[dict[str, Any]] = []

    for img_path in tqdm(img_files, desc=f"  Parsing {country}", unit="img"):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        ann = parse_single_yolo_image(img_path, lbl_path, country)
        if ann is not None:
            annotations.append(ann)

    return annotations


def parse_all_countries_yolo(
    raw_dir: str | Path,
    countries: list[str],
) -> list[dict[str, Any]]:
    """Parse flattened YOLO annotations for all specified countries."""
    raw_dir = Path(raw_dir)
    all_annotations: list[dict[str, Any]] = []

    for country in countries:
        print(f"\nParsing {country}...")
        anns = parse_country_yolo(raw_dir, country)
        all_annotations.extend(anns)
        print(f"  -> {len(anns)} images, "
              f"{sum(len(a['boxes']) for a in anns)} boxes")

    print(f"\n{'='*60}")
    print(f"Total: {len(all_annotations)} images, "
          f"{sum(len(a['boxes']) for a in all_annotations)} boxes")

    class_counts: dict[str, int] = {}
    for ann in all_annotations:
        for box in ann["boxes"]:
            class_counts[box["label"]] = class_counts.get(box["label"], 0) + 1
    for cls in sorted(class_counts):
        print(f"  {cls}: {class_counts[cls]:,}")

    return all_annotations
