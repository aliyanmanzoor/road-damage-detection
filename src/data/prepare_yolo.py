"""Convert processed annotations into YOLO format for Ultralytics."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

CLASS_TO_YOLO_ID = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}


def voc_to_yolo(
    box: dict[str, Any],
    img_w: int,
    img_h: int,
) -> tuple[int, float, float, float, float]:
    """Convert a single VOC box dict to normalized YOLO format."""
    cls_id = CLASS_TO_YOLO_ID[box["label"]]
    x_center = ((box["xmin"] + box["xmax"]) / 2) / img_w
    y_center = ((box["ymin"] + box["ymax"]) / 2) / img_h
    w = (box["xmax"] - box["xmin"]) / img_w
    h = (box["ymax"] - box["ymin"]) / img_h
    return cls_id, x_center, y_center, w, h


def convert_split_to_yolo(
    annotations: list[dict[str, Any]],
    yolo_dir: Path,
    split_name: str,
) -> None:
    """Convert one split's annotations to YOLO txt format."""
    img_out = yolo_dir / split_name / "images"
    lbl_out = yolo_dir / split_name / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for ann in tqdm(annotations, desc=f"  YOLO {split_name}", unit="img"):
        src_img = Path(ann["image_path"])
        dst_img = img_out / src_img.name
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        label_path = lbl_out / f"{ann['image_id']}.txt"
        lines = []
        for box in ann["boxes"]:
            cls_id, xc, yc, w, h = voc_to_yolo(
                box, ann["width"], ann["height"]
            )
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        with open(label_path, "w") as f:
            f.write("\n".join(lines))


def create_yolo_yaml(
    yolo_dir: str | Path,
    project_root: str | Path,
) -> Path:
    """Create the data.yaml file for Ultralytics YOLO."""
    yolo_dir = Path(yolo_dir).resolve()

    data_yaml = {
        "path": str(yolo_dir),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 4,
        "names": {0: "D00", 1: "D10", 2: "D20", 3: "D40"},
    }

    yaml_path = yolo_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)

    print(f"  Created {yaml_path}")
    return yaml_path


def prepare_yolo_dataset(
    processed_dir: str | Path,
    project_root: str | Path,
) -> Path:
    """Full pipeline: convert all splits to YOLO format."""
    processed_dir = Path(processed_dir)
    yolo_dir = processed_dir / "yolo"
    yolo_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "val", "test"]:
        json_path = processed_dir / f"{split_name}.json"
        if not json_path.exists():
            print(f"  [skip] {json_path} not found")
            continue

        with open(json_path) as f:
            annotations = json.load(f)

        convert_split_to_yolo(annotations, yolo_dir, split_name)

    return create_yolo_yaml(yolo_dir, project_root)
