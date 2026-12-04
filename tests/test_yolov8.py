"""Unit tests for YOLOv8 -> evaluator.py prediction conversion."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from src.engine.evaluator import evaluate_predictions
from src.models.yolov8 import yolo_results_to_evaluator_format


class _FakeBoxes:
    def __init__(self, xyxy, cls_ids, confs) -> None:
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.cls = torch.tensor(cls_ids, dtype=torch.float32)
        self.conf = torch.tensor(confs, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


def _fake_yolo_result(xyxy: list[list[float]], cls_ids: list[int], confs: list[float]):
    if not xyxy:
        return SimpleNamespace(boxes=_FakeBoxes(torch.zeros((0, 4)), [], []))
    return SimpleNamespace(boxes=_FakeBoxes(xyxy, cls_ids, confs))


def test_yolo_results_to_evaluator_format_maps_classes_and_scores() -> None:
    res_1 = _fake_yolo_result(
        xyxy=[[10.0, 20.0, 100.0, 120.0], [200.0, 220.0, 320.0, 340.0]],
        cls_ids=[0, 3],   # 0=D00, 3=D40 in YOLO -> should become 1 and 4
        confs=[0.91, 0.85],
    )
    res_2 = _fake_yolo_result(xyxy=[], cls_ids=[], confs=[])

    converted = yolo_results_to_evaluator_format([res_1, res_2], ["img_1", "img_2"])
    assert len(converted) == 2

    assert converted[0]["image_id"] == "img_1"
    assert converted[0]["labels"] == [1, 4]
    assert len(converted[0]["boxes"]) == 2
    assert abs(converted[0]["scores"][0] - 0.91) < 1e-5

    assert converted[1] == {"image_id": "img_2", "boxes": [], "labels": [], "scores": []}

    # Feed directly into unified evaluator.py
    gts = [
        {"image_id": "img_1", "boxes": [[10.0, 20.0, 100.0, 120.0], [200.0, 220.0, 320.0, 340.0]], "labels": [1, 4]},
        {"image_id": "img_2", "boxes": [], "labels": []},
    ]
    metrics = evaluate_predictions(converted, gts)
    assert metrics.per_class["D00"]["precision"] == 1.0
    assert metrics.per_class["D00"]["recall"] == 1.0
    assert metrics.per_class["D40"]["precision"] == 1.0
    assert metrics.per_class["D40"]["recall"] == 1.0
