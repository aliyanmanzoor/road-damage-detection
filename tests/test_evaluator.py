"""Unit tests for the unified evaluator (src/engine/evaluator.py)."""

from __future__ import annotations

from src.engine.evaluator import evaluate_predictions


def _sample_ground_truths() -> list[dict]:
    return [
        {
            "image_id": "img_001",
            "boxes": [
                [10.0, 20.0, 100.0, 120.0],
                [200.0, 220.0, 320.0, 340.0],
            ],
            "labels": [1, 4],  # D00, D40
        },
        {
            "image_id": "img_002",
            "boxes": [
                [50.0, 60.0, 180.0, 190.0],
                [300.0, 100.0, 450.0, 250.0],
            ],
            "labels": [2, 3],  # D10, D20
        },
    ]


def test_perfect_predictions_give_map_one() -> None:
    gts = _sample_ground_truths()
    preds = [
        {
            "image_id": gt["image_id"],
            "boxes": gt["boxes"],
            "labels": gt["labels"],
            "scores": [1.0] * len(gt["labels"]),
        }
        for gt in gts
    ]

    metrics = evaluate_predictions(preds, gts)
    assert metrics.mAP_50 == 1.0
    assert metrics.mAP_50_95 == 1.0
    for cls_name in ["D00", "D10", "D20", "D40"]:
        assert metrics.per_class[cls_name]["precision"] == 1.0
        assert metrics.per_class[cls_name]["recall"] == 1.0
        assert metrics.per_class[cls_name]["f1"] == 1.0


def test_empty_predictions_give_map_zero() -> None:
    gts = _sample_ground_truths()
    preds = [
        {
            "image_id": gt["image_id"],
            "boxes": [],
            "labels": [],
            "scores": [],
        }
        for gt in gts
    ]

    metrics = evaluate_predictions(preds, gts)
    assert metrics.mAP_50 == 0.0
    assert metrics.mAP_50_95 == 0.0
    for cls_name in ["D00", "D10", "D20", "D40"]:
        assert metrics.per_class[cls_name]["precision"] == 0.0
        assert metrics.per_class[cls_name]["recall"] == 0.0
        assert metrics.per_class[cls_name]["f1"] == 0.0
