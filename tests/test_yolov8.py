"""Unit tests for YOLOv8 -> evaluator.py prediction conversion."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from src.engine.evaluator import evaluate_predictions
from src.models.yolov8 import evaluate_yolov8, yolo_results_to_evaluator_format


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


def test_evaluate_yolov8_predicts_in_chunks_of_16(tmp_path: Path) -> None:
    """Ensure evaluate_yolov8 splits inference into chunks of 16 to prevent CUDA OOM."""
    anns = [
        {
            "image_id": f"img_{i:03d}",
            "image_path": f"fake_{i:03d}.jpg",
            "country": "Czech",
            "width": 640,
            "height": 640,
            "boxes": [{"label": "D00", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50}],
        }
        for i in range(35)
    ]
    split_json = tmp_path / "test.json"
    split_json.write_text(json.dumps(anns), encoding="utf-8")

    chunk_sizes: list[int] = []

    def _fake_predict(source, **kwargs):
        assert isinstance(source, list)
        chunk_sizes.append(len(source))
        return [
            _fake_yolo_result([[10.0, 10.0, 50.0, 50.0]], [0], [0.9])
            for _ in source
        ]

    mock_yolo = MagicMock()
    mock_yolo.predict.side_effect = _fake_predict

    with patch("src.models.yolov8.YOLO", return_value=mock_yolo):
        metrics = evaluate_yolov8(
            weights_path="fake.pt",
            split_json=split_json,
            conf_threshold=0.25,
            nms_threshold=0.45,
            device="cpu",
            fps_images=0,
            batch_size=16,
        )

    assert chunk_sizes == [16, 16, 3]
    assert metrics.mAP_50 == 0.25  # 1 of 4 classes (D00) present with AP=1.0
    assert metrics.per_class["D00"]["tp"] == 35
    assert metrics.per_class["D00"]["recall"] == 1.0
