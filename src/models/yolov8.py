"""YOLOv8s transfer-learning wrapper and unified evaluator adapter.

Uses Ultralytics ``YOLO`` for training (starting from ``yolov8s.pt``) and
converts raw YOLO predictions into the exact dictionary format required by
``src/engine/evaluator.py`` so all three models are scored identically.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from src.data.dataset_voc import CLASS_TO_IDX
from src.engine.evaluator import DetectionMetrics, evaluate_predictions


def find_yolo_last_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Locate Ultralytics ``last.pt`` inside ``checkpoint_dir`` if present."""
    ckpt_dir = Path(checkpoint_dir)
    for candidate in [ckpt_dir / "weights" / "last.pt", ckpt_dir / "train" / "weights" / "last.pt"]:
        if candidate.exists():
            return candidate
    return None


def find_yolo_best_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Locate Ultralytics ``best.pt`` (falling back to ``last.pt``)."""
    ckpt_dir = Path(checkpoint_dir)
    for candidate in [
        ckpt_dir / "weights" / "best.pt",
        ckpt_dir / "train" / "weights" / "best.pt",
        ckpt_dir / "weights" / "last.pt",
        ckpt_dir / "train" / "weights" / "last.pt",
    ]:
        if candidate.exists():
            return candidate
    return None


def train_yolov8(
    data_yaml: str | Path,
    model_cfg: dict[str, Any],
    base_cfg: dict[str, Any],
    device: str = "cpu",
    resume: bool = False,
) -> Path:
    """Train (or resume) YOLOv8s on our prepared YOLO dataset.

    Args:
        data_yaml: Path to ``data/processed/yolo/data.yaml``.
        model_cfg: Parsed ``configs/yolov8.yaml``.
        base_cfg:  Parsed ``configs/base.yaml``.
        device:    ``"cuda"`` / ``"0"`` or ``"cpu"``.
        resume:    If True and ``last.pt`` exists, resume from it.

    Returns:
        Path to the best (or last) trained weights ``.pt`` file.
    """
    ckpt_dir = Path(model_cfg["checkpoint_dir"]).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt = find_yolo_last_checkpoint(ckpt_dir) if resume else None
    if last_ckpt is not None:
        print(f"[yolov8] Resuming from {last_ckpt}")
        model = YOLO(str(last_ckpt))
        model.train(resume=True, device=device)
    else:
        weights = model_cfg.get("pretrained", "yolov8s.pt")
        print(f"[yolov8] Starting transfer learning from {weights}")
        model = YOLO(weights)
        aug = model_cfg.get("augment", {})
        model.train(
            data=str(Path(data_yaml).resolve()),
            epochs=model_cfg["epochs"],
            imgsz=base_cfg["image_size"],
            batch=model_cfg["batch_size"],
            lr0=model_cfg.get("learning_rate", 0.01),
            patience=model_cfg.get("patience", 10),
            seed=base_cfg["seed"],
            save_period=model_cfg.get("save_period", 1),
            project=str(ckpt_dir),
            name="train",
            exist_ok=True,
            device=device,
            mosaic=aug.get("mosaic", 1.0),
            mixup=aug.get("mixup", 0.1),
            hsv_h=aug.get("hsv_h", 0.015),
            hsv_s=aug.get("hsv_s", 0.7),
            hsv_v=aug.get("hsv_v", 0.4),
            flipud=aug.get("flipud", 0.0),
            fliplr=aug.get("fliplr", 0.5),
            deterministic=True,
        )

    best = find_yolo_best_checkpoint(ckpt_dir)
    if best is None:
        raise FileNotFoundError(f"No trained YOLO weights found under {ckpt_dir}")
    return best


def yolo_results_to_evaluator_format(
    results: list[Any],
    image_ids: list[Any],
) -> list[dict[str, Any]]:
    """Convert Ultralytics ``Results`` objects to ``evaluator.py`` format.

    Ultralytics outputs 0-indexed class IDs (0..3). Our unified evaluator
    and ``RoadDamageDataset`` use 1-indexed class IDs (1..4).
    """
    converted: list[dict[str, Any]] = []
    for res, img_id in zip(results, image_ids):
        boxes_obj = getattr(res, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            converted.append({
                "image_id": img_id,
                "boxes": [],
                "labels": [],
                "scores": [],
            })
            continue

        xyxy = boxes_obj.xyxy.cpu().numpy().tolist()
        cls_ids = [int(c) + 1 for c in boxes_obj.cls.cpu().numpy().tolist()]
        confs = [float(s) for s in boxes_obj.conf.cpu().numpy().tolist()]
        converted.append({
            "image_id": img_id,
            "boxes": xyxy,
            "labels": cls_ids,
            "scores": confs,
        })
    return converted


def evaluate_yolov8(
    weights_path: str | Path,
    split_json: str | Path,
    class_names: list[str] | None = None,
    conf_threshold: float = 0.25,
    eval_conf_threshold: float = 0.001,
    nms_threshold: float = 0.45,
    max_detections: int = 300,
    image_size: int = 640,
    device: str = "cpu",
    fps_images: int = 100,
    batch_size: int = 16,
) -> DetectionMetrics:
    """Evaluate a trained YOLOv8 model using our unified ``evaluator.py``.

    Uses ``eval_conf_threshold`` (default 0.001) and ``max_detections`` (300)
    so mAP integrates over the full precision-recall curve, while computing
    per-class P/R/F1 at ``conf_threshold`` (default 0.25).
    """
    with open(split_json, encoding="utf-8") as f:
        anns = json.load(f)

    model = YOLO(str(weights_path))
    img_paths = [a["image_path"] for a in anns]
    img_ids = [a["image_id"] for a in anns]

    ground_truths = [
        {
            "image_id": a["image_id"],
            "boxes": [[b["xmin"], b["ymin"], b["xmax"], b["ymax"]] for b in a["boxes"]],
            "labels": [CLASS_TO_IDX[b["label"]] for b in a["boxes"]],
        }
        for a in anns
    ]

    # Run inference in chunks of batch_size (default 16) to avoid GPU OOM
    predictions: list[dict[str, Any]] = []
    for start_idx in range(0, len(img_paths), batch_size):
        chunk_paths = img_paths[start_idx : start_idx + batch_size]
        chunk_ids = img_ids[start_idx : start_idx + batch_size]
        chunk_results = model.predict(
            source=chunk_paths,
            imgsz=image_size,
            conf=eval_conf_threshold,
            iou=nms_threshold,
            max_det=max_detections,
            device=device,
            verbose=False,
            stream=False,
        )
        predictions.extend(yolo_results_to_evaluator_format(chunk_results, chunk_ids))
        del chunk_results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = evaluate_predictions(
        predictions=predictions,
        ground_truths=ground_truths,
        class_names=class_names,
        pr_conf_threshold=conf_threshold,
    )

    # Benchmark inference FPS on single-image calls
    n_fps = min(fps_images, len(img_paths))
    if n_fps > 0:
        for p in img_paths[: min(5, n_fps)]:
            model.predict(source=p, imgsz=image_size, conf=conf_threshold, iou=nms_threshold, device=device, verbose=False)
        start = time.perf_counter()
        for p in img_paths[:n_fps]:
            model.predict(source=p, imgsz=image_size, conf=conf_threshold, iou=nms_threshold, device=device, verbose=False)
        elapsed = time.perf_counter() - start
        metrics.inference_fps = n_fps / elapsed if elapsed > 0 else 0.0

    return metrics
