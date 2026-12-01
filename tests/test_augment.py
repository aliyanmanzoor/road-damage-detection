"""Unit tests for bbox-aware Albumentations augmentation pipelines."""

from __future__ import annotations

import numpy as np
import torch

from src.data.augment import get_train_transforms, get_val_transforms


def test_train_transforms_preserve_shapes() -> None:
    tf = get_train_transforms(image_size=640)
    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    boxes = [[100.0, 120.0, 300.0, 320.0]]
    labels = [1]

    out = tf(image=img, bboxes=boxes, labels=labels)
    assert isinstance(out["image"], torch.Tensor)
    assert out["image"].shape == (3, 640, 640)
    assert len(out["bboxes"]) == 1
    assert len(out["labels"]) == 1


def test_val_transforms_preserve_boxes() -> None:
    tf = get_val_transforms(image_size=640)
    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    boxes = [[50.0, 60.0, 200.0, 220.0]]
    labels = [4]

    out = tf(image=img, bboxes=boxes, labels=labels)
    assert isinstance(out["image"], torch.Tensor)
    assert out["image"].shape == (3, 640, 640)
    assert len(out["bboxes"]) == 1
    assert out["labels"] == [4]
