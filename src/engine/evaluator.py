"""Unified evaluator for all three models.

All models are scored by this single module on the same test images.
Uses IoU-based matching for per-class precision / recall / F1, and
101-point COCO-style interpolation for mAP computation.

This is the ONLY evaluation code used for model comparison — no
framework's built-in metrics are used for the final numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DetectionMetrics:
    """Container for detection evaluation results."""

    mAP_50: float = 0.0
    mAP_50_95: float = 0.0
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    inference_fps: float = 0.0

    def summary_dict(self) -> dict[str, Any]:
        """Flatten metrics into a single dict for logging / CSV export."""
        d: dict[str, Any] = {
            "mAP@0.5": self.mAP_50,
            "mAP@0.5:0.95": self.mAP_50_95,
            "FPS": self.inference_fps,
        }
        for cls_name, cls_metrics in self.per_class.items():
            for metric_name, value in cls_metrics.items():
                d[f"{cls_name}_{metric_name}"] = value
        return d

    def __str__(self) -> str:
        lines = [
            f"mAP@0.5:      {self.mAP_50:.4f}",
            f"mAP@0.5:0.95: {self.mAP_50_95:.4f}",
            f"FPS:          {self.inference_fps:.1f}",
            "",
            f"{'Class':<8} {'Precision':>10} {'Recall':>10} {'F1':>10}",
            "-" * 42,
        ]
        for cls_name in sorted(self.per_class):
            m = self.per_class[cls_name]
            lines.append(
                f"{cls_name:<8} {m.get('precision',0):>10.4f} "
                f"{m.get('recall',0):>10.4f} {m.get('f1',0):>10.4f}"
            )
        return "\n".join(lines)


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using 101-point interpolation (COCO-style)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_points = np.linspace(0, 1, 101)
    ap = 0.0
    for t in recall_points:
        prec_at_t = mpre[mrec >= t]
        ap += (prec_at_t.max() if len(prec_at_t) > 0 else 0.0)
    ap /= 101.0

    return float(ap)


def evaluate_predictions(
    predictions: list[dict[str, Any]],
    ground_truths: list[dict[str, Any]],
    iou_thresholds: list[float] | None = None,
    class_names: list[str] | None = None,
    pr_conf_threshold: float = 0.25,
) -> DetectionMetrics:
    """Evaluate object detection predictions against ground truth.

    mAP (mAP@0.5 and mAP@0.5:0.95) is computed across **all** supplied
    predictions (typically generated with a low threshold such as 0.001),
    while per-class Precision, Recall, and F1 are computed at
    ``pr_conf_threshold`` (default 0.25)."""
    if class_names is None:
        class_names = ["D00", "D10", "D20", "D40"]

    if iou_thresholds is None:
        iou_thresholds = [0.5 + 0.05 * i for i in range(10)]

    num_classes = len(class_names)

    gt_by_image: dict[Any, dict] = {}
    for gt in ground_truths:
        gt_by_image[gt["image_id"]] = gt

    all_aps: dict[float, list[float]] = {t: [] for t in iou_thresholds}

    for cls_idx in range(1, num_classes + 1):
        all_pred_scores = []
        all_pred_tp = {t: [] for t in iou_thresholds}
        n_gt_total = 0

        for gt in ground_truths:
            gt_labels = gt.get("labels", [])
            n_gt_total += sum(1 for l in gt_labels if l == cls_idx)

        for pred in predictions:
            img_id = pred["image_id"]
            gt = gt_by_image.get(img_id)

            pred_boxes = np.array(pred.get("boxes", []))
            pred_labels = pred.get("labels", [])
            pred_scores = pred.get("scores", [])

            cls_mask = [i for i, l in enumerate(pred_labels) if l == cls_idx]
            if not cls_mask:
                continue

            cls_boxes = pred_boxes[cls_mask]
            cls_scores = [pred_scores[i] for i in cls_mask]

            order = np.argsort(-np.array(cls_scores))
            cls_boxes = cls_boxes[order]
            cls_scores = [cls_scores[i] for i in order]

            gt_boxes = []
            if gt is not None:
                gt_all_boxes = np.array(gt.get("boxes", []))
                gt_labels = gt.get("labels", [])
                gt_cls_mask = [i for i, l in enumerate(gt_labels) if l == cls_idx]
                if gt_cls_mask and len(gt_all_boxes) > 0:
                    gt_boxes = gt_all_boxes[gt_cls_mask]

            for iou_t in iou_thresholds:
                matched = set()
                for pi in range(len(cls_boxes)):
                    best_iou = 0.0
                    best_gi = -1
                    for gi in range(len(gt_boxes)):
                        if gi in matched:
                            continue
                        iou = compute_iou(cls_boxes[pi], gt_boxes[gi])
                        if iou > best_iou:
                            best_iou = iou
                            best_gi = gi
                    if best_iou >= iou_t and best_gi >= 0:
                        all_pred_tp[iou_t].append(1)
                        matched.add(best_gi)
                    else:
                        all_pred_tp[iou_t].append(0)

            all_pred_scores.extend(cls_scores)

        if n_gt_total == 0:
            for iou_t in iou_thresholds:
                all_aps[iou_t].append(0.0)
            continue

        score_order = np.argsort(-np.array(all_pred_scores))

        for iou_t in iou_thresholds:
            tp_array = np.array(all_pred_tp[iou_t])[score_order] if all_pred_tp[iou_t] else np.array([])
            if len(tp_array) == 0:
                all_aps[iou_t].append(0.0)
                continue

            cum_tp = np.cumsum(tp_array)
            cum_fp = np.cumsum(1 - tp_array)
            recalls = cum_tp / n_gt_total
            precisions = cum_tp / (cum_tp + cum_fp)

            ap = compute_ap(recalls, precisions)
            all_aps[iou_t].append(ap)

    mAP_50 = float(np.mean(all_aps[0.5])) if all_aps[0.5] else 0.0
    mAP_50_95 = float(np.mean([np.mean(all_aps[t]) for t in iou_thresholds]))

    per_class = {}
    iou_t = 0.5

    for cls_idx in range(1, num_classes + 1):
        cls_name = class_names[cls_idx - 1]
        tp = fp = fn = 0

        for gt in ground_truths:
            gt_labels = gt.get("labels", [])
            fn += sum(1 for l in gt_labels if l == cls_idx)

        for pred in predictions:
            img_id = pred["image_id"]
            gt = gt_by_image.get(img_id)

            pred_boxes = np.array(pred.get("boxes", []))
            pred_labels = pred.get("labels", [])
            pred_scores = pred.get("scores", [])

            cls_mask = [
                i for i, (l, s) in enumerate(zip(pred_labels, pred_scores))
                if l == cls_idx and s >= pr_conf_threshold
            ]
            if not cls_mask:
                continue

            cls_boxes = pred_boxes[cls_mask]
            cls_scores = [pred_scores[i] for i in cls_mask]
            order = np.argsort(-np.array(cls_scores))
            cls_boxes = cls_boxes[order]

            gt_boxes = []
            if gt is not None:
                gt_all_boxes = np.array(gt.get("boxes", []))
                gt_labels_arr = gt.get("labels", [])
                gt_cls_mask = [i for i, l in enumerate(gt_labels_arr) if l == cls_idx]
                if gt_cls_mask and len(gt_all_boxes) > 0:
                    gt_boxes = gt_all_boxes[gt_cls_mask]

            matched = set()
            for pi in range(len(cls_boxes)):
                best_iou = 0.0
                best_gi = -1
                for gi in range(len(gt_boxes)):
                    if gi in matched:
                        continue
                    iou = compute_iou(cls_boxes[pi], gt_boxes[gi])
                    if iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                if best_iou >= iou_t and best_gi >= 0:
                    tp += 1
                    fn -= 1
                    matched.add(best_gi)
                else:
                    fp += 1

        fn = max(0, fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        per_class[cls_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return DetectionMetrics(
        mAP_50=mAP_50,
        mAP_50_95=mAP_50_95,
        per_class=per_class,
    )


def benchmark_inference_speed(
    predict_fn,
    dataset,
    num_images: int = 100,
    warmup: int = 10,
    device: str = "cuda",
) -> float:
    """Benchmark inference FPS for a model."""
    import torch

    num_images = min(num_images, len(dataset))

    for i in range(min(warmup, num_images)):
        img, _ = dataset[i]
        if isinstance(img, torch.Tensor):
            img = img.to(device)
        with torch.no_grad():
            predict_fn(img)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    for i in range(num_images):
        img, _ = dataset[i]
        if isinstance(img, torch.Tensor):
            img = img.to(device)
        with torch.no_grad():
            predict_fn(img)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    fps = num_images / elapsed if elapsed > 0 else 0.0
    return fps
