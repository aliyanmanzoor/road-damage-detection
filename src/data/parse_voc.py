"""Parse Pascal VOC XML annotations into a unified Python format."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from tqdm import tqdm

VALID_CLASSES = {"D00", "D10", "D20", "D40"}


def parse_single_xml(xml_path: Path, country: str) -> dict[str, Any] | None:
    """Parse one Pascal VOC XML file."""
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return None

    root = tree.getroot()

    filename = root.findtext("filename", "").strip()
    if not filename:
        return None
    if not Path(filename).suffix:
        filename = f"{filename}.jpg"

    image_id = Path(filename).stem

    size_el = root.find("size")
    if size_el is not None:
        width = int(size_el.findtext("width", "0"))
        height = int(size_el.findtext("height", "0"))
    else:
        width, height = 0, 0

    boxes = []
    for obj in root.findall("object"):
        label = obj.findtext("name", "").strip()
        if label not in VALID_CLASSES:
            continue

        bbox = obj.find("bndbox")
        if bbox is None:
            continue

        xmin = int(float(bbox.findtext("xmin", "0")))
        ymin = int(float(bbox.findtext("ymin", "0")))
        xmax = int(float(bbox.findtext("xmax", "0")))
        ymax = int(float(bbox.findtext("ymax", "0")))

        if xmax <= xmin or ymax <= ymin:
            continue

        if width > 0 and height > 0:
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(width, xmax)
            ymax = min(height, ymax)

        boxes.append({
            "label": label,
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
        })

    # Derive image path (xmls -> annotations -> train -> images)
    img_path = xml_path.parent.parent.parent / "images" / filename

    return {
        "image_id": image_id,
        "image_path": str(img_path),
        "country": country,
        "width": width,
        "height": height,
        "boxes": boxes,
    }


def parse_country(raw_dir: Path, country: str) -> list[dict[str, Any]]:
    """Parse all VOC XMLs for a single country."""
    xml_dir = raw_dir / country / "train" / "annotations" / "xmls"
    if not xml_dir.exists():
        print(f"  [warn] No annotations found for {country}")
        return []

    xml_files = sorted(xml_dir.glob("*.xml"))
    annotations = []

    for xml_path in tqdm(xml_files, desc=f"  Parsing {country}", unit="file"):
        ann = parse_single_xml(xml_path, country)
        if ann is not None:
            annotations.append(ann)

    return annotations


def parse_all_countries(
    raw_dir: str | Path,
    countries: list[str],
) -> list[dict[str, Any]]:
    """Parse VOC annotations for all specified countries."""
    raw_dir = Path(raw_dir)
    all_annotations = []

    for country in countries:
        print(f"\nParsing {country}...")
        anns = parse_country(raw_dir, country)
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
