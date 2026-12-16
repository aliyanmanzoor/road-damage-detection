#!/usr/bin/env python3
"""Train and evaluate a road-damage detection model.

Usage::

    # Train Baseline CNN (full config, 30 epochs)
    python scripts/train.py --model baseline

    # Quick 1-epoch smoke test on small subset
    python scripts/train.py --model baseline --small-subset --epochs 1

    # Resume from latest checkpoint
    python scripts/train.py --model baseline --resume

    # Evaluate an existing checkpoint only
    python scripts/train.py --model baseline --eval-only --resume
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from src.data.augment import get_train_transforms, get_val_transforms
from src.data.dataset_voc import RoadDamageDataset
from src.engine.trainer import (
    evaluate_detector,
    find_latest_checkpoint,
    load_checkpoint,
    train_detector,
)
from src.models.baseline_cnn import BaselineCNNDetector, BaselineDetectionLoss
from src.models.faster_rcnn import FasterRCNNDetector
from src.models.yolov8 import evaluate_yolov8, find_yolo_best_checkpoint, train_yolov8
from src.utils.seed import seed_everything


def _load_split_dataset(
    json_path: Path,
    transforms,
    limit: int | None = None,
) -> RoadDamageDataset | None:
    if not json_path.exists():
        return None
    with open(json_path, encoding="utf-8") as f:
        anns = json.load(f)
    if not anns:
        return None
    if limit is not None:
        anns = anns[:limit]
    return RoadDamageDataset(anns, transforms=transforms)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate detector")
    parser.add_argument("--model", choices=["baseline", "yolov8", "faster_rcnn"], required=True)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--small-subset", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate checkpoint")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.base_config, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    model_cfg_path = args.model_config or {
        "baseline": "configs/baseline_cnn.yaml",
        "yolov8": "configs/yolov8.yaml",
        "faster_rcnn": "configs/faster_rcnn.yaml",
    }[args.model]
    with open(PROJECT_ROOT / model_cfg_path, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    if args.epochs is not None:
        model_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        model_cfg["batch_size"] = args.batch_size
    model_cfg["save_every_epoch"] = base_cfg.get("save_every_epoch", True)

    seed_everything(base_cfg["seed"])
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Model={model_cfg['model_name']} | Device={device}")

    processed_dir = PROJECT_ROOT / base_cfg["processed_dir"]
    image_size = base_cfg["image_size"]
    small_limit = base_cfg.get("small_subset_size", 200) if args.small_subset else None

    if args.model == "yolov8":
        data_yaml = processed_dir / "yolo" / "data.yaml"
        if not args.eval_only:
            if not data_yaml.exists():
                raise FileNotFoundError(
                    f"YOLO data.yaml not found at {data_yaml}. Run scripts/prepare_data.py first."
                )
            weights_path = train_yolov8(
                data_yaml=data_yaml,
                model_cfg=model_cfg,
                base_cfg=base_cfg,
                device=device,
                resume=args.resume,
            )
        else:
            weights_path = find_yolo_best_checkpoint(PROJECT_ROOT / model_cfg["checkpoint_dir"])
            if weights_path is None:
                raise FileNotFoundError("No trained YOLOv8 checkpoint found for --eval-only.")

        metrics_rows = []
        for split_label in ["test", "test_unseen"]:
            split_json = processed_dir / f"{split_label}.json"
            if not split_json.exists():
                print(f"[warn] Split '{split_label}' missing — skipping evaluation.")
                continue
            with open(split_json, encoding="utf-8") as f:
                anns = json.load(f)
            if not anns:
                print(f"[warn] Split '{split_label}' is empty — skipping evaluation.")
                continue
            if small_limit is not None:
                # Evaluate on small subset matching test split size
                eval_json = processed_dir / f"_tmp_{split_label}.json"
                eval_json.write_text(json.dumps(anns[: small_limit // 4]), encoding="utf-8")
                target_json = eval_json
            else:
                target_json = split_json

            print(f"\n=== Evaluating YOLOv8 on {split_label} via evaluator.py ===")
            m = evaluate_yolov8(
                weights_path=weights_path,
                split_json=target_json,
                class_names=base_cfg["class_names"],
                conf_threshold=model_cfg.get("conf_threshold", 0.25),
                eval_conf_threshold=model_cfg.get("eval_conf_threshold", 0.001),
                nms_threshold=model_cfg.get("nms_threshold", 0.45),
                max_detections=model_cfg.get("max_detections", 300),
                image_size=image_size,
                device=device,
            )
            if small_limit is not None and (processed_dir / f"_tmp_{split_label}.json").exists():
                (processed_dir / f"_tmp_{split_label}.json").unlink()
            print(m)
            metrics_rows.append({"model": model_cfg["model_name"], "split": split_label, **m.summary_dict()})

        if metrics_rows:
            out_csv = PROJECT_ROOT / "results" / "metrics" / f"{model_cfg['model_name']}_metrics.csv"
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(metrics_rows).to_csv(out_csv, index=False)
            print(f"\nSaved evaluation metrics to {out_csv}")
        return

    train_ds = _load_split_dataset(processed_dir / "train.json", get_train_transforms(image_size), limit=small_limit)
    val_ds = _load_split_dataset(processed_dir / "val.json", get_val_transforms(image_size), limit=(small_limit // 4 if small_limit else None))
    test_ds = _load_split_dataset(processed_dir / "test.json", get_val_transforms(image_size), limit=(small_limit // 4 if small_limit else None))
    unseen_ds = _load_split_dataset(processed_dir / "test_unseen.json", get_val_transforms(image_size), limit=(small_limit // 4 if small_limit else None))

    if train_ds is None:
        raise FileNotFoundError(
            f"No training data found at {processed_dir / 'train.json'}. Run scripts/prepare_data.py first."
        )

    # Build detector (Baseline CNN from scratch or Faster R-CNN transfer learning)
    if args.model == "faster_rcnn":
        model = FasterRCNNDetector(
            num_classes=base_cfg["num_classes"],
            pretrained=True,
            box_score_thresh=model_cfg.get("eval_conf_threshold", 0.001),
            box_nms_thresh=model_cfg.get("nms_threshold", 0.5),
            box_detections_per_img=model_cfg.get("max_detections", 300),
        )
        loss_fn = None
    else:
        model = BaselineCNNDetector(
            num_classes=base_cfg["num_classes"],
            backbone_channels=model_cfg["backbone_channels"],
            anchor_ratios=model_cfg["anchor_ratios"],
            image_size=image_size,
        )
        loss_fn = BaselineDetectionLoss(
            anchors=model.anchors,
            image_size=image_size,
            obj_weight=model_cfg["loss_obj_weight"],
            cls_weight=model_cfg["loss_cls_weight"],
            box_weight=model_cfg["loss_box_weight"],
        )

    resume_path = None
    if args.resume or model_cfg.get("resume_from"):
        resume_path = model_cfg.get("resume_from") or find_latest_checkpoint(
            PROJECT_ROOT / model_cfg["checkpoint_dir"], model_cfg["model_name"]
        )
        if resume_path is None:
            print("[warn] --resume specified but no checkpoint found; starting from epoch 1.")

    if not args.eval_only:
        train_loader = DataLoader(
            train_ds,
            batch_size=model_cfg["batch_size"],
            shuffle=True,
            collate_fn=train_ds.collate_fn,
            num_workers=0,
        )
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=model_cfg["batch_size"],
                shuffle=False,
                collate_fn=val_ds.collate_fn,
                num_workers=0,
            )
            if val_ds is not None
            else None
        )
        train_detector(
            model=model,
            loss_fn=loss_fn,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=model_cfg,
            device=device,
            resume_path=resume_path,
            log_dir=PROJECT_ROOT / "results" / "metrics",
        )
    elif args.eval_only:
        if resume_path is None:
            resume_path = find_latest_checkpoint(
                PROJECT_ROOT / model_cfg["checkpoint_dir"], model_cfg["model_name"]
            )
        if resume_path is None:
            raise FileNotFoundError(
                f"No checkpoint found in {PROJECT_ROOT / model_cfg['checkpoint_dir']} for --eval-only."
            )
        load_checkpoint(resume_path, model)

    # Unified Evaluation (test + unseen India)
    metrics_rows = []
    for split_label, ds in [("test", test_ds), ("test_unseen", unseen_ds)]:
        if ds is None or len(ds) == 0:
            print(f"[warn] Split '{split_label}' is empty or missing — skipping evaluation.")
            continue
        print(f"\n=== Evaluating on {split_label} ({len(ds)} images) ===")
        m = evaluate_detector(
            model=model,
            dataset=ds,
            batch_size=model_cfg["batch_size"],
            device=device,
            conf_threshold=model_cfg.get("conf_threshold", 0.25),
            eval_conf_threshold=model_cfg.get("eval_conf_threshold", 0.001),
            nms_threshold=model_cfg.get("nms_threshold", 0.45),
            max_detections=model_cfg.get("max_detections", 300),
            class_names=base_cfg["class_names"],
        )
        print(m)
        row = {"model": model_cfg["model_name"], "split": split_label, **m.summary_dict()}
        metrics_rows.append(row)

    if metrics_rows:
        out_csv = PROJECT_ROOT / "results" / "metrics" / f"{model_cfg['model_name']}_metrics.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(metrics_rows).to_csv(out_csv, index=False)
        print(f"\nSaved evaluation metrics to {out_csv}")


if __name__ == "__main__":
    main()
