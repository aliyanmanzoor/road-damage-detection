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


def test_shifted_boxes_iou_065_gives_map50_one_and_lower_map50_95() -> None:
    """Boxes shifted slightly (~0.6-0.7 IoU): mAP@0.5 == 1.0, mAP@0.5:0.95 < 0.6."""
    gts = _sample_ground_truths()
    # Shift x1, x2 by +20 px on ~100-150px wide boxes -> IoU ~0.67-0.73
    preds = []
    for gt in gts:
        shifted_boxes = [
            [b[0] + 20.0, b[1], b[2] + 20.0, b[3]] for b in gt["boxes"]
        ]
        preds.append({
            "image_id": gt["image_id"],
            "boxes": shifted_boxes,
            "labels": gt["labels"],
            "scores": [0.95] * len(gt["labels"]),
        })

    metrics = evaluate_predictions(preds, gts)
    assert metrics.mAP_50 == 1.0
    assert 0.2 <= metrics.mAP_50_95 < 0.7


def test_duplicate_and_wrong_class_predictions_lower_score() -> None:
    """Duplicate boxes and wrong-class predictions must lower precision/mAP."""
    gts = _sample_ground_truths()

    # 1. Duplicate predictions (lower-scored duplicates alongside exact boxes)
    dup_preds = [
        {
            "image_id": gt["image_id"],
            "boxes": gt["boxes"] + gt["boxes"],
            "labels": gt["labels"] + gt["labels"],
            "scores": [0.95] * len(gt["labels"]) + [0.50] * len(gt["labels"]),
        }
        for gt in gts
    ]
    dup_metrics = evaluate_predictions(dup_preds, gts)
    assert dup_metrics.mAP_50 == 1.0  # ranked above FPs, but precision drops to 0.5
    for cls_name in ["D00", "D10", "D20", "D40"]:
        assert dup_metrics.per_class[cls_name]["precision"] == 0.5

    # Higher-scored wrong-class / false-positive predictions must lower mAP@0.5 < 1.0
    fp_first_preds = [
        {
            "image_id": gt["image_id"],
            "boxes": gt["boxes"] + [[0.0, 0.0, 10.0, 10.0]],
            "labels": gt["labels"] + [gt["labels"][0]],
            "scores": [0.50] * len(gt["labels"]) + [0.99],
        }
        for gt in gts
    ]
    fp_first_metrics = evaluate_predictions(fp_first_preds, gts)
    assert fp_first_metrics.mAP_50 < 1.0

    # 2. All wrong-class predictions -> mAP@0.5 must be 0.0 (not 0.0074!)
    wrong_preds = [
        {
            "image_id": gt["image_id"],
            "boxes": gt["boxes"],
            "labels": [(lbl % 4) + 1 for lbl in gt["labels"]],
            "scores": [0.9] * len(gt["labels"]),
        }
        for gt in gts
    ]
    wrong_metrics = evaluate_predictions(wrong_preds, gts)
    assert wrong_metrics.mAP_50 == 0.0
    assert wrong_metrics.mAP_50_95 == 0.0


def test_low_confidence_predictions_raise_map_without_changing_prf1() -> None:
    """Low-confidence true detections (<0.25) raise mAP but do not change P/R/F1."""
    gts = [
        {
            "image_id": "img_1",
            "boxes": [[10.0, 10.0, 60.0, 60.0], [100.0, 100.0, 160.0, 160.0]],
            "labels": [1, 1],
        }
    ]
    preds_high_only = [
        {
            "image_id": "img_1",
            "boxes": [[10.0, 10.0, 60.0, 60.0]],
            "labels": [1],
            "scores": [0.90],
        }
    ]
    preds_with_low = [
        {
            "image_id": "img_1",
            "boxes": [[10.0, 10.0, 60.0, 60.0], [100.0, 100.0, 160.0, 160.0]],
            "labels": [1, 1],
            "scores": [0.90, 0.05],
        }
    ]

    m_high = evaluate_predictions(preds_high_only, gts, pr_conf_threshold=0.25)
    m_low = evaluate_predictions(preds_with_low, gts, pr_conf_threshold=0.25)

    # P/R/F1 at 0.25 must be identical (the 0.05 box is below 0.25)
    assert m_low.per_class["D00"] == m_high.per_class["D00"]
    assert m_low.per_class["D00"]["tp"] == 1
    assert m_low.per_class["D00"]["fn"] == 1
    assert m_low.per_class["D00"]["recall"] == 0.5

    # mAP@0.5 must be higher when the 0.05 true detection is kept
    assert m_low.mAP_50 > m_high.mAP_50
