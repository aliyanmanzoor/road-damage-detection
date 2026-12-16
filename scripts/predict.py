#!/usr/bin/env python3
"""Run a trained detector on a folder of ordinary (unlabeled) road photos.

Saves annotated images and a ``predictions.csv`` of detections (image, class,
score, xmin, ymin, xmax, ymax) to ``--output``, and prints class counts.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import pandas as pd
import torch
import yaml

from src.data.augment import get_val_transforms
from src.data.clean import letterbox_resize
from src.data.dataset_voc import IDX_TO_CLASS
from src.engine.trainer import load_checkpoint
from src.models.baseline_cnn import BaselineCNNDetector
from src.models.faster_rcnn import FasterRCNNDetector
from src.utils.vis import draw_boxes

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model_for_inference(
    model_name: str,
    checkpoint_path: str | Path,
    base_cfg: dict,
    model_cfg: dict,
    device: str = "cpu",
):
    """Load baseline, yolov8, or faster_rcnn from a checkpoint file."""
    if model_name == "yolov8":
        from ultralytics import YOLO
        return YOLO(str(checkpoint_path))
    if model_name == "faster_rcnn":
        model = FasterRCNNDetector(
            num_classes=base_cfg["num_classes"],
            pretrained=False,
            box_score_thresh=0.001,
            box_nms_thresh=model_cfg.get("nms_threshold", 0.5),
            box_detections_per_img=model_cfg.get("max_detections", 300),
        )
        load_checkpoint(checkpoint_path, model)
        model.to(device).eval()
        return model
    model = BaselineCNNDetector(
        num_classes=base_cfg["num_classes"],
        backbone_channels=model_cfg["backbone_channels"],
        anchor_ratios=model_cfg["anchor_ratios"],
        image_size=base_cfg["image_size"],
    )
    load_checkpoint(checkpoint_path, model)
    model.to(device).eval()
    return model


def predict_folder(
    model_name: str,
    checkpoint_path: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    conf_threshold: float = 0.25,
    device: str = "cpu",
    base_cfg_path: str | Path = PROJECT_ROOT / "configs" / "base.yaml",
    model_cfg_path: str | Path | None = None,
) -> pd.DataFrame:
    """Predict on all images in ``images_dir`` and save annotated outputs + CSV."""
    with open(base_cfg_path, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    if model_cfg_path is None:
        cfg_map = {
            "baseline": PROJECT_ROOT / "configs" / "baseline_cnn.yaml",
            "yolov8": PROJECT_ROOT / "configs" / "yolov8.yaml",
            "faster_rcnn": PROJECT_ROOT / "configs" / "faster_rcnn.yaml",
        }
        model_cfg_path = cfg_map[model_name]
    with open(model_cfg_path, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    image_size = base_cfg["image_size"]
    nms_thresh = model_cfg.get("nms_threshold", 0.45)
    model = load_model_for_inference(model_name, checkpoint_path, base_cfg, model_cfg, device)

    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not img_files:
        raise FileNotFoundError(f"No images found in {images_dir}")

    val_tf = get_val_transforms(image_size)
    rows: list[dict] = []
    class_counts: Counter[str] = Counter()

    for img_path in img_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"  [warn] Unreadable image: {img_path}")
            continue

        resized_bgr, _, _ = letterbox_resize(bgr, target_size=image_size)
        boxes_for_vis: list[dict] = []
        scores_for_vis: list[float] = []

        if model_name == "yolov8":
            res = model.predict(
                source=resized_bgr,
                imgsz=image_size,
                conf=conf_threshold,
                iou=nms_thresh,
                device=device,
                verbose=False,
            )[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy().tolist()
                cls_ids = [int(c) + 1 for c in res.boxes.cls.cpu().numpy().tolist()]
                confs = [float(s) for s in res.boxes.conf.cpu().numpy().tolist()]
                for box, cid, sc in zip(xyxy, cls_ids, confs):
                    lbl = IDX_TO_CLASS.get(cid, str(cid))
                    boxes_for_vis.append({"label": lbl, "xmin": box[0], "ymin": box[1], "xmax": box[2], "ymax": box[3]})
                    scores_for_vis.append(sc)
        else:
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            tensor = val_tf(image=rgb, bboxes=[], labels=[])["image"].to(device)
            with torch.no_grad():
                pred = model.predict([tensor], conf_threshold=conf_threshold, nms_threshold=nms_thresh)[0]
            for box, cid, sc in zip(
                pred["boxes"].cpu().numpy().tolist(),
                pred["labels"].cpu().numpy().tolist(),
                pred["scores"].cpu().numpy().tolist(),
            ):
                lbl = IDX_TO_CLASS.get(int(cid), str(cid))
                boxes_for_vis.append({"label": lbl, "xmin": box[0], "ymin": box[1], "xmax": box[2], "ymax": box[3]})
                scores_for_vis.append(float(sc))

        for b, sc in zip(boxes_for_vis, scores_for_vis):
            class_counts[b["label"]] += 1
            rows.append({
                "image": img_path.name,
                "class": b["label"],
                "score": round(sc, 4),
                "xmin": round(b["xmin"], 1),
                "ymin": round(b["ymin"], 1),
                "xmax": round(b["xmax"], 1),
                "ymax": round(b["ymax"], 1),
            })

        annotated = draw_boxes(resized_bgr, boxes_for_vis, scores_for_vis)
        cv2.imwrite(str(output_dir / f"pred_{img_path.name}"), annotated)

    df = pd.DataFrame(rows, columns=["image", "class", "score", "xmin", "ymin", "xmax", "ymax"])
    csv_path = output_dir / "predictions.csv"
    df.to_csv(csv_path, index=False)

    print(f"Processed {len(img_files)} images -> {output_dir}")
    print(f"Total detections: {len(df)} | Counts per class: {dict(sorted(class_counts.items()))}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on a folder of road photos")
    parser.add_argument("--model", choices=["baseline", "yolov8", "faster_rcnn"], required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--images", required=True, help="Folder of road photos")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25)")
    parser.add_argument("--output", default="results/sample_predictions", help="Output folder")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    predict_folder(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        images_dir=args.images,
        output_dir=args.output,
        conf_threshold=args.conf,
        device=device,
    )


if __name__ == "__main__":
    main()
