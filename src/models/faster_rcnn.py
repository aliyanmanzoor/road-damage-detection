"""Faster R-CNN (ResNet-50-FPN-v2) transfer-learning wrapper.

Uses ``torchvision.models.detection.fasterrcnn_resnet50_fpn_v2`` with COCO
pretrained weights (or ``weights=None`` for unit tests), replaces the box
predictor head for our 4 damage classes + background (5 classes total),
and adapts outputs to ``src/engine/evaluator.py``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_faster_rcnn(
    num_classes: int = 4,
    pretrained: bool = True,
    box_score_thresh: float = 0.001,
    box_nms_thresh: float = 0.5,
    box_detections_per_img: int = 300,
) -> nn.Module:
    """Build Faster R-CNN ResNet50-FPN-v2 with replaced classification head."""
    if pretrained:
        model = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            box_detections_per_img=box_detections_per_img,
        )
    else:
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            box_detections_per_img=box_detections_per_img,
        )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # +1 for background class (0)
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model


def faster_rcnn_outputs_to_evaluator_format(
    outputs: list[dict[str, torch.Tensor]],
    image_ids: list[Any],
    conf_threshold: float = 0.25,
) -> list[dict[str, Any]]:
    """Convert torchvision Faster R-CNN outputs to ``evaluator.py`` format."""
    converted: list[dict[str, Any]] = []
    for out, img_id in zip(outputs, image_ids):
        scores = out["scores"]
        keep = scores >= conf_threshold
        converted.append({
            "image_id": img_id,
            "boxes": out["boxes"][keep].detach().cpu().numpy().tolist(),
            "labels": out["labels"][keep].detach().cpu().numpy().tolist(),
            "scores": scores[keep].detach().cpu().numpy().tolist(),
        })
    return converted


class FasterRCNNDetector(nn.Module):
    """Thin wrapper matching ``train_detector`` and ``evaluate_detector`` APIs."""

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        box_score_thresh: float = 0.001,
        box_nms_thresh: float = 0.5,
        box_detections_per_img: int = 300,
    ) -> None:
        super().__init__()
        self.model = build_faster_rcnn(
            num_classes=num_classes,
            pretrained=pretrained,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            box_detections_per_img=box_detections_per_img,
        )

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, Any]] | None = None,
    ):
        return self.model(images, targets)

    @torch.no_grad()
    def predict(
        self,
        images: list[torch.Tensor],
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.5,
        max_detections: int = 300,
    ) -> list[dict[str, torch.Tensor]]:
        """Run inference and filter detections by ``conf_threshold``."""
        was_training = self.training
        self.eval()
        outputs = self.model(images)
        if was_training:
            self.train()

        filtered: list[dict[str, torch.Tensor]] = []
        for out in outputs:
            keep = out["scores"] >= conf_threshold
            filtered.append({
                "boxes": out["boxes"][keep][:max_detections],
                "labels": out["labels"][keep][:max_detections],
                "scores": out["scores"][keep][:max_detections],
            })
        return filtered
