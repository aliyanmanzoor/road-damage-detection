#!/usr/bin/env python3
"""Generate a failure gallery (most missed GT boxes & most false positives)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.augment import get_val_transforms
from src.data.dataset_voc import CLASS_TO_IDX, IDX_TO_CLASS
from src.engine.evaluator import compute_iou
from scripts.predict import load_model_for_inference
from src.utils.vis import draw_boxes


def count_errors_for_image(
    pred_boxes: list[list[float]],
    pred_labels: list[int],
    gt_boxes: list[list[float]],
    gt_labels: list[int],
    iou_threshold: float = 0.5,
) -> tuple[int, int]:
    """Return (missed_gt_count, false_positive_count) at ``iou_threshold``."""
    matched_gt: set[int] = set()
    fp = 0
    for pb, pl in zip(pred_boxes, pred_labels):
        best_iou = 0.0
        best_gi = -1
        for gi, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
            if gi in matched_gt or gl != pl:
                continue
            iou = compute_iou(np.array(pb), np.array(gb))
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_threshold and best_gi >= 0:
            matched_gt.add(best_gi)
        else:
            fp += 1
    missed = len(gt_boxes) - len(matched_gt)
    return missed, fp


def build_failure_gallery(
    model_name: str,
    checkpoint_path: str | Path,
    split_json: str | Path,
    output_path: str | Path,
    conf_threshold: float = 0.25,
    num_images: int = 12,
    device: str = "cpu",
    base_cfg_path: str | Path = PROJECT_ROOT / "configs" / "base.yaml",
    model_cfg_path: str | Path | None = None,
) -> Path:
    """Find worst failure cases and save side-by-side GT vs Pred grid."""
    with open(base_cfg_path, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    if model_cfg_path is None:
        model_cfg_path = {
            "baseline": PROJECT_ROOT / "configs" / "baseline_cnn.yaml",
            "yolov8": PROJECT_ROOT / "configs" / "yolov8.yaml",
            "faster_rcnn": PROJECT_ROOT / "configs" / "faster_rcnn.yaml",
        }[model_name]
    with open(model_cfg_path, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    with open(split_json, encoding="utf-8") as f:
        anns = json.load(f)
    if not anns:
        raise ValueError(f"Split JSON is empty: {split_json}")

    image_size = base_cfg["image_size"]
    nms_thresh = model_cfg.get("nms_threshold", 0.45)
    model = load_model_for_inference(model_name, checkpoint_path, base_cfg, model_cfg, device)
    val_tf = get_val_transforms(image_size)

    records: list[dict] = []
    for ann in anns:
        img_path = Path(ann["image_path"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        if model_name == "yolov8":
            res = model.predict(
                source=str(img_path),
                imgsz=image_size,
                conf=conf_threshold,
                iou=nms_thresh,
                device=device,
                verbose=False,
            )[0]
            if res.boxes is not None and len(res.boxes) > 0:
                p_boxes = res.boxes.xyxy.cpu().numpy().tolist()
                p_labels = [int(c) + 1 for c in res.boxes.cls.cpu().numpy().tolist()]
                p_scores = [float(s) for s in res.boxes.conf.cpu().numpy().tolist()]
            else:
                p_boxes, p_labels, p_scores = [], [], []
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = val_tf(image=rgb, bboxes=[], labels=[])["image"].to(device)
            with torch.no_grad():
                pred = model.predict([tensor], conf_threshold=conf_threshold, nms_threshold=nms_thresh)[0]
            p_boxes = pred["boxes"].cpu().numpy().tolist()
            p_labels = [int(c) for c in pred["labels"].cpu().numpy().tolist()]
            p_scores = [float(s) for s in pred["scores"].cpu().numpy().tolist()]

        gt_boxes = [[b["xmin"], b["ymin"], b["xmax"], b["ymax"]] for b in ann["boxes"]]
        gt_labels = [CLASS_TO_IDX[b["label"]] for b in ann["boxes"]]
        missed, fp = count_errors_for_image(p_boxes, p_labels, gt_boxes, gt_labels)

        records.append({
            "ann": ann,
            "p_boxes": p_boxes,
            "p_labels": p_labels,
            "p_scores": p_scores,
            "missed": missed,
            "fp": fp,
            "total_err": missed + fp,
        })

    # Pick top half by missed GT, top half by FP (deduplicated)
    half = max(1, num_images // 2)
    by_missed = sorted(records, key=lambda r: (-r["missed"], -r["total_err"]))
    by_fp = sorted(records, key=lambda r: (-r["fp"], -r["total_err"]))

    chosen: list[dict] = []
    seen_ids: set[str] = set()
    for r in by_missed[:half] + by_fp[:half] + by_missed:
        if len(chosen) >= min(num_images, len(records)):
            break
        img_id = r["ann"]["image_id"]
        if img_id not in seen_ids:
            seen_ids.add(img_id)
            chosen.append(r)

    n = len(chosen)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.2 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= n:
            ax.axis("off")
            continue
        rec = chosen[ax_idx]
        ann = rec["ann"]
        bgr = cv2.imread(ann["image_path"])
        gt_vis = draw_boxes(bgr, ann["boxes"], thickness=2, font_scale=0.55)
        pred_dicts = [
            {"label": IDX_TO_CLASS.get(lbl, str(lbl)), "xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3]}
            for b, lbl in zip(rec["p_boxes"], rec["p_labels"])
        ]
        pred_vis = draw_boxes(bgr, pred_dicts, scores=rec["p_scores"], thickness=2, font_scale=0.55)
        pair = np.hstack([gt_vis, pred_vis])
        ax.imshow(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"{ann['image_id']} | GT vs Pred | missed={rec['missed']}, fp={rec['fp']}",
            fontsize=9,
        )
        ax.axis("off")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.suptitle(f"Failure Gallery — {model_name} (conf={conf_threshold})", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved failure gallery ({n} images) to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate failure gallery")
    parser.add_argument("--model", choices=["baseline", "yolov8", "faster_rcnn"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test_unseen", choices=["train", "val", "test", "test_unseen"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--num-images", type=int, default=12)
    parser.add_argument("--output-dir", default="results/plots")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    split_json = PROJECT_ROOT / "data" / "processed" / f"{args.split}.json"
    out_path = PROJECT_ROOT / args.output_dir / f"failure_gallery_{args.model}_{args.split}.png"
    build_failure_gallery(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        split_json=split_json,
        output_path=out_path,
        conf_threshold=args.conf,
        num_images=args.num_images,
        device=device,
    )


if __name__ == "__main__":
    main()
