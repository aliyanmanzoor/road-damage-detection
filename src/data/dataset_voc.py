"""PyTorch Dataset for VOC-style annotations (Faster R-CNN & Baseline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_TO_IDX = {"D00": 1, "D10": 2, "D20": 3, "D40": 4}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


class RoadDamageDataset(Dataset):
    """Dataset for road damage detection."""

    def __init__(
        self,
        annotations: list[dict[str, Any]] | str | Path,
        transforms: Callable | None = None,
    ) -> None:
        if isinstance(annotations, (str, Path)):
            with open(annotations) as f:
                annotations = json.load(f)
        self.annotations = annotations
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        ann = self.annotations[idx]

        image = cv2.imread(ann["image_path"])
        if image is None:
            raise FileNotFoundError(f"Cannot read {ann['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        for box in ann["boxes"]:
            boxes.append([box["xmin"], box["ymin"], box["xmax"], box["ymax"]])
            labels.append(CLASS_TO_IDX[box["label"]])

        boxes_np = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        labels_np = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)

        if self.transforms is not None:
            transformed = self.transforms(
                image=image,
                bboxes=boxes_np.tolist(),
                labels=labels_np.tolist(),
            )
            image = transformed["image"]
            t_boxes = np.array(transformed["bboxes"], dtype=np.float32)
            t_labels = np.array(transformed["labels"], dtype=np.int64)

            if len(t_boxes) == 0:
                t_boxes = np.zeros((0, 4), dtype=np.float32)
                t_labels = np.zeros((0,), dtype=np.int64)
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            t_boxes = boxes_np
            t_labels = labels_np

        target = {
            "boxes": torch.as_tensor(t_boxes, dtype=torch.float32),
            "labels": torch.as_tensor(t_labels, dtype=torch.int64),
            "image_id": idx,
        }

        return image, target

    @staticmethod
    def collate_fn(batch):
        """Custom collate: images as a list (variable # of boxes per image)."""
        images, targets = zip(*batch)
        return list(images), list(targets)
