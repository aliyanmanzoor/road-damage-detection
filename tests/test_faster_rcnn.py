"""Unit tests for Faster R-CNN wrapper and evaluator.py conversion (weights=None)."""

from __future__ import annotations

import torch

from src.engine.evaluator import evaluate_predictions
from src.models.faster_rcnn import (
    FasterRCNNDetector,
    faster_rcnn_outputs_to_evaluator_format,
)


def test_faster_rcnn_forward_and_predict_weights_none() -> None:
    model = FasterRCNNDetector(num_classes=4, pretrained=False)

    imgs = [torch.rand(3, 128, 128), torch.rand(3, 128, 128)]
    targets = [
        {"boxes": torch.tensor([[10.0, 10.0, 60.0, 60.0]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[20.0, 20.0, 80.0, 90.0]]), "labels": torch.tensor([4])},
    ]

    model.train()
    loss_dict = model(imgs, targets)
    assert isinstance(loss_dict, dict)
    total_loss = sum(loss_dict.values())
    assert torch.isfinite(total_loss)

    preds = model.predict(imgs, conf_threshold=0.05)
    assert len(preds) == 2
    for p in preds:
        assert set(p.keys()) == {"boxes", "labels", "scores"}


def test_faster_rcnn_outputs_to_evaluator_format() -> None:
    raw_outputs = [
        {
            "boxes": torch.tensor([[10.0, 20.0, 100.0, 120.0], [0.0, 0.0, 10.0, 10.0]]),
            "labels": torch.tensor([4, 1]),
            "scores": torch.tensor([0.88, 0.10]),  # 0.10 should be filtered by conf=0.25
        },
        {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "scores": torch.zeros((0,)),
        },
    ]
    converted = faster_rcnn_outputs_to_evaluator_format(
        raw_outputs, ["img_a", "img_b"], conf_threshold=0.25
    )
    assert len(converted) == 2
    assert converted[0]["image_id"] == "img_a"
    assert converted[0]["labels"] == [4]
    assert len(converted[0]["boxes"]) == 1
    assert abs(converted[0]["scores"][0] - 0.88) < 1e-5
    assert converted[1] == {"image_id": "img_b", "boxes": [], "labels": [], "scores": []}

    gts = [
        {"image_id": "img_a", "boxes": [[10.0, 20.0, 100.0, 120.0]], "labels": [4]},
        {"image_id": "img_b", "boxes": [], "labels": []},
    ]
    m = evaluate_predictions(converted, gts)
    assert m.per_class["D40"]["precision"] == 1.0
    assert m.per_class["D40"]["recall"] == 1.0
