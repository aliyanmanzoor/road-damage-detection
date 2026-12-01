"""Visualization helpers — draw bounding boxes on images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CLASS_COLORS = {
    "D00": (0, 255, 0),    # Green  — longitudinal crack
    "D10": (255, 165, 0),  # Orange — transverse crack
    "D20": (0, 0, 255),    # Red    — alligator crack
    "D40": (255, 0, 255),  # Magenta — pothole
}

CLASS_LABELS = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
}


def draw_boxes(
    image: np.ndarray,
    boxes: list[dict],
    scores: list[float] | None = None,
    thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """Draw bounding boxes with class labels on an image."""
    img = image.copy()

    for i, box in enumerate(boxes):
        label = box["label"]
        color = CLASS_COLORS.get(label, (200, 200, 200))
        x1, y1 = int(box["xmin"]), int(box["ymin"])
        x2, y2 = int(box["xmax"]), int(box["ymax"])

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        text = label
        if scores is not None and i < len(scores):
            text = f"{label} {scores[i]:.2f}"

        (tw, th), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            img, text, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1,
        )

    return img


def save_annotated_image(
    image: np.ndarray,
    boxes: list[dict],
    output_path: str | Path,
    scores: list[float] | None = None,
) -> Path:
    """Draw boxes and save the annotated image."""
    annotated = draw_boxes(image, boxes, scores)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    return output_path
