"""Unit tests for Stage 6 scripts and --eval-only checkpoint loading."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from scripts.check_labels import render_label_check_grid
from scripts.compare_models import build_comparison
from scripts.failure_gallery import build_failure_gallery, count_errors_for_image
from scripts.predict import predict_folder
from scripts.train import main as train_main
from src.engine.trainer import save_checkpoint
from src.models.baseline_cnn import BaselineCNNDetector


def test_eval_only_auto_loads_latest_checkpoint_and_errors_if_missing(tmp_path: Path, monkeypatch) -> None:
    import scripts.train as train_module

    monkeypatch.setattr(train_module, "PROJECT_ROOT", tmp_path)

    ckpt_dir = tmp_path / "ckpts"
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True)

    # Minimal dummy split JSONs
    img_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(img_path), np.zeros((640, 640, 3), dtype=np.uint8))
    anns = [{
        "image_id": "img_001",
        "image_path": str(img_path),
        "country": "Czech",
        "width": 640,
        "height": 640,
        "boxes": [{"label": "D00", "xmin": 10, "ymin": 10, "xmax": 60, "ymax": 60}],
    }]
    (processed_dir / "train.json").write_text(json.dumps(anns), encoding="utf-8")
    (processed_dir / "val.json").write_text(json.dumps(anns), encoding="utf-8")
    (processed_dir / "test.json").write_text(json.dumps(anns), encoding="utf-8")
    (processed_dir / "test_unseen.json").write_text("[]", encoding="utf-8")

    base_cfg = tmp_path / "base.yaml"
    base_cfg.write_text(
        'seed: 42\nimage_size: 640\nclass_names: ["D00", "D10", "D20", "D40"]\n'
        'num_classes: 4\nprocessed_dir: "processed"\n',
        encoding="utf-8",
    )
    model_cfg = tmp_path / "baseline.yaml"
    model_cfg.write_text(
        'model_name: "baseline_cnn"\nbackbone_channels: [32, 64, 128, 256, 512]\n'
        'anchor_ratios: [0.5, 1.0, 2.0]\nepochs: 1\nbatch_size: 1\n'
        'loss_obj_weight: 1.0\nloss_cls_weight: 1.0\nloss_box_weight: 5.0\n'
        'conf_threshold: 0.25\neval_conf_threshold: 0.001\nmax_detections: 300\n'
        'nms_threshold: 0.45\ncheckpoint_dir: "ckpts"\n',
        encoding="utf-8",
    )

    # 1. No checkpoint -> must raise FileNotFoundError (NOT silently evaluate untrained)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--model", "baseline", "--eval-only", "--base-config", "base.yaml", "--model-config", "baseline.yaml", "--device", "cpu"],
    )
    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        train_main()

    # 2. Save a checkpoint -> --eval-only without --resume must auto-load it
    model = BaselineCNNDetector(num_classes=4, image_size=640)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_checkpoint(model, opt, epoch=1, metrics={}, checkpoint_dir=ckpt_dir, model_name="baseline_cnn")

    with patch("scripts.train.evaluate_detector") as mock_eval:
        from src.engine.evaluator import DetectionMetrics
        mock_eval.return_value = DetectionMetrics(mAP_50=0.1, mAP_50_95=0.05, per_class={}, inference_fps=1.0)
        train_main()
        mock_eval.assert_called_once()

    assert (tmp_path / "results" / "metrics" / "baseline_cnn_metrics.csv").exists()


def test_compare_models_skips_missing_and_writes_outputs(tmp_path: Path) -> None:
    m_dir = tmp_path / "metrics"
    p_dir = tmp_path / "plots"
    m_dir.mkdir()

    for name, mAP in [("baseline_cnn", 0.05), ("yolov8", 0.60)]:
        df = pd.DataFrame([
            {"model": name, "split": "test", "mAP@0.5": mAP, "mAP@0.5:0.95": mAP / 2, "FPS": 20.0,
             "D00_precision": 0.5, "D00_recall": 0.5, "D00_f1": 0.5},
            {"model": name, "split": "test_unseen", "mAP@0.5": mAP * 0.8, "mAP@0.5:0.95": mAP / 3, "FPS": 20.0,
             "D00_precision": 0.4, "D00_recall": 0.4, "D00_f1": 0.4},
        ])
        df.to_csv(m_dir / f"{name}_metrics.csv", index=False)

    # faster_rcnn_metrics.csv intentionally missing -> should warn & skip
    combined = build_comparison(m_dir, p_dir)
    assert len(combined) == 4
    assert (m_dir / "comparison.csv").exists()
    assert (m_dir / "comparison.md").exists()
    assert (p_dir / "comparison_map.png").exists()
    assert (p_dir / "comparison_per_class_recall.png").exists()
    assert (p_dir / "comparison_fps.png").exists()


def test_predict_folder_writes_images_and_csv(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    model = BaselineCNNDetector(num_classes=4, image_size=640)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt = save_checkpoint(model, opt, epoch=1, metrics={}, checkpoint_dir=ckpt_dir, model_name="baseline_cnn")

    imgs_dir = tmp_path / "photos"
    imgs_dir.mkdir()
    cv2.imwrite(str(imgs_dir / "road1.jpg"), np.zeros((480, 640, 3), dtype=np.uint8))
    cv2.imwrite(str(imgs_dir / "road2.png"), np.zeros((640, 480, 3), dtype=np.uint8))

    out_dir = tmp_path / "preds"
    df = predict_folder("baseline", ckpt, imgs_dir, out_dir, conf_threshold=0.25, device="cpu")
    assert (out_dir / "predictions.csv").exists()
    assert (out_dir / "pred_road1.jpg").exists()
    assert (out_dir / "pred_road2.png").exists()
    assert list(df.columns) == ["image", "class", "score", "xmin", "ymin", "xmax", "ymax"]


def test_failure_gallery_and_check_labels_generate_grids(tmp_path: Path) -> None:
    missed, fp = count_errors_for_image(
        pred_boxes=[[10, 10, 50, 50], [200, 200, 250, 250]],
        pred_labels=[1, 2],
        gt_boxes=[[10, 10, 50, 50], [300, 300, 350, 350]],
        gt_labels=[1, 4],
    )
    assert missed == 1 and fp == 1

    img_path = tmp_path / "india_1.jpg"
    cv2.imwrite(str(img_path), np.zeros((640, 640, 3), dtype=np.uint8))
    split_json = tmp_path / "test_unseen.json"
    split_json.write_text(json.dumps([{
        "image_id": "India_000001",
        "image_path": str(img_path),
        "country": "India",
        "width": 640,
        "height": 640,
        "boxes": [{"label": "D40", "xmin": 50, "ymin": 50, "xmax": 120, "ymax": 120}],
    }]), encoding="utf-8")

    lbl_grid = render_label_check_grid(split_json, tmp_path / "lbl_grid.png", country="India", num_images=2)
    assert lbl_grid.exists()

    ckpt_dir = tmp_path / "ckpts"
    model = BaselineCNNDetector(num_classes=4, image_size=640)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt = save_checkpoint(model, opt, epoch=1, metrics={}, checkpoint_dir=ckpt_dir, model_name="baseline_cnn")

    fg_grid = build_failure_gallery("baseline", ckpt, split_json, tmp_path / "fg.png", conf_threshold=0.25, num_images=2)
    assert fg_grid.exists()
