"""Image cleaning and resizing with letterbox padding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm


def letterbox_resize(
    image: np.ndarray,
    target_size: int = 640,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize image with letterbox padding to keep aspect ratio."""
    h, w = image.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target_size - new_w) // 2
    pad_h = (target_size - new_h) // 2

    canvas = np.full((target_size, target_size, 3), pad_color, dtype=np.uint8)
    canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

    return canvas, scale, (pad_w, pad_h)


def rescale_boxes(
    boxes: list[dict[str, Any]],
    scale: float,
    pad: tuple[int, int],
    orig_w: int,
    orig_h: int,
    target_size: int = 640,
) -> list[dict[str, Any]]:
    """Rescale bounding boxes to match letterbox-resized image."""
    pad_w, pad_h = pad
    rescaled = []

    for box in boxes:
        new_box = dict(box)
        new_box["xmin"] = int(box["xmin"] * scale + pad_w)
        new_box["ymin"] = int(box["ymin"] * scale + pad_h)
        new_box["xmax"] = int(box["xmax"] * scale + pad_w)
        new_box["ymax"] = int(box["ymax"] * scale + pad_h)

        new_box["xmin"] = max(0, min(new_box["xmin"], target_size - 1))
        new_box["ymin"] = max(0, min(new_box["ymin"], target_size - 1))
        new_box["xmax"] = max(0, min(new_box["xmax"], target_size - 1))
        new_box["ymax"] = max(0, min(new_box["ymax"], target_size - 1))

        if new_box["xmax"] <= new_box["xmin"] or new_box["ymax"] <= new_box["ymin"]:
            continue

        rescaled.append(new_box)

    return rescaled


def clean_and_resize_split(
    annotations: list[dict[str, Any]],
    output_dir: str | Path,
    split_name: str,
    target_size: int = 640,
) -> list[dict[str, Any]]:
    """Clean and resize all images in a split, saving to output_dir."""
    output_dir = Path(output_dir)
    img_out = output_dir / split_name / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    updated = []
    skipped = 0

    for ann in tqdm(annotations, desc=f"  Cleaning {split_name}", unit="img"):
        img_path = Path(ann["image_path"])

        if not img_path.exists():
            skipped += 1
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            skipped += 1
            continue

        h, w = image.shape[:2]
        orig_w = ann["width"] if ann["width"] > 0 else w
        orig_h = ann["height"] if ann["height"] > 0 else h

        resized, scale, pad = letterbox_resize(image, target_size)

        out_name = f"{ann['image_id']}.jpg"
        out_path = img_out / out_name
        cv2.imwrite(str(out_path), resized)

        new_boxes = rescale_boxes(
            ann["boxes"], scale, pad, orig_w, orig_h, target_size
        )

        updated.append({
            "image_id": ann["image_id"],
            "image_path": str(out_path),
            "country": ann["country"],
            "width": target_size,
            "height": target_size,
            "boxes": new_boxes,
        })

    if skipped:
        print(f"  [warn] Skipped {skipped} unreadable images")

    return updated
