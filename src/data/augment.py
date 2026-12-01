"""Augmentation transforms using Albumentations (bbox-aware)."""

from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size: int = 640) -> A.Compose:
    """Training augmentation pipeline (bbox-aware, pascal_voc format)."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.Rotate(limit=10, border_mode=0, p=0.3),
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=0.3
            ),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
            min_area=1,
            min_visibility=0.3,
        ),
    )


def get_val_transforms(image_size: int = 640) -> A.Compose:
    """Validation / test transform pipeline (no augmentation)."""
    return A.Compose(
        [
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
            min_area=1,
            min_visibility=0.3,
        ),
    )
