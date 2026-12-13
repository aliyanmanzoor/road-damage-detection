"""Generic training and evaluation loop for Baseline CNN and Faster R-CNN.

Handles:
  - Epoch-level training and validation
  - Checkpoint saving every epoch
  - Resume from checkpoint
  - Unified evaluation via ``src/engine/evaluator.py``
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.engine.evaluator import DetectionMetrics, benchmark_inference_speed, evaluate_predictions
from src.utils.logger import CSVLogger


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
    checkpoint_dir: str | Path,
    model_name: str,
    scheduler: Any = None,
) -> Path:
    """Save a training checkpoint (every epoch)."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / f"{model_name}_epoch{epoch:03d}.pt"
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(payload, ckpt_path)
    print(f"  [checkpoint] Saved {ckpt_path}")
    return ckpt_path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
) -> dict[str, Any]:
    """Load a training checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    print(f"  [checkpoint] Loaded {checkpoint_path} (epoch {ckpt['epoch']})")
    return ckpt


def find_latest_checkpoint(
    checkpoint_dir: str | Path,
    model_name: str,
) -> Path | None:
    """Find the latest checkpoint in a directory."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None

    checkpoints = sorted(ckpt_dir.glob(f"{model_name}_epoch*.pt"))
    return checkpoints[-1] if checkpoints else None


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    epochs: int,
) -> tuple[torch.optim.Optimizer, Any]:
    """Create optimizer and LR scheduler from model config."""
    opt_name = cfg.get("optimizer", "adam").lower()
    lr = cfg.get("learning_rate", 1e-3)
    wd = cfg.get("weight_decay", 5e-4)

    if opt_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=cfg.get("momentum", 0.9),
            weight_decay=wd,
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    sched_name = cfg.get("lr_scheduler", "cosine").lower()
    warmup_epochs = cfg.get("warmup_epochs", 0)

    if sched_name == "step":
        step_size = cfg.get("lr_step_size", 10)
        gamma = cfg.get("lr_gamma", 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    else:
        def lr_lambda(ep: int) -> float:
            if warmup_epochs > 0 and ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
            return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    return optimizer, scheduler


def train_detector(
    model: torch.nn.Module,
    loss_fn: Callable[[Any, list[dict[str, Any]]], tuple[torch.Tensor, dict[str, float]]] | None,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: dict[str, Any],
    device: str = "cpu",
    resume_path: str | Path | None = None,
    log_dir: str | Path = "results/metrics",
) -> list[dict[str, Any]]:
    """Train a detector for ``cfg['epochs']`` with per-epoch checkpoints & resume.

    Supports both:
      - Custom single-shot detectors (where ``loss_fn(outputs, targets)`` computes loss)
      - Torchvision detectors (where ``model(images, targets)`` returns a loss dict)
    """
    model_name = cfg["model_name"]
    epochs = cfg["epochs"]
    ckpt_dir = Path(cfg["checkpoint_dir"])

    model.to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, epochs)

    start_epoch = 1
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, model, optimizer, scheduler)
        start_epoch = int(ckpt["epoch"]) + 1

    use_amp = bool(cfg.get("use_amp", False)) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    logger = CSVLogger(log_dir, filename=f"{model_name}_train_log.csv")
    history: list[dict[str, Any]] = []

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_totals: dict[str, float] = {}
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"[{model_name}] Epoch {epoch}/{epochs}", leave=False)
        for images, targets in pbar:
            images_t = [img.to(device) for img in images]
            targets_d = [
                {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()}
                for t in targets
            ]

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                if loss_fn is not None:
                    outputs = model(torch.stack(images_t, dim=0))
                    loss, parts = loss_fn(outputs, targets_d)
                else:
                    loss_dict = model(images_t, targets_d)
                    loss = sum(loss_dict.values())
                    parts = {k: float(v.item()) for k, v in loss_dict.items()}
                    parts["loss_total"] = float(loss.item())

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()

            for k, v in parts.items():
                train_totals[k] = train_totals.get(k, 0.0) + v
            n_batches += 1
            pbar.set_postfix(loss=f"{parts['loss_total']:.4f}")

        scheduler.step()
        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
        }
        for k, v in train_totals.items():
            row[f"train_{k}"] = round(v / max(1, n_batches), 5)

        # Validation loss
        if val_loader is not None and len(val_loader) > 0:
            val_loss = _compute_val_loss(model, loss_fn, val_loader, device)
            row["val_loss_total"] = round(val_loss, 5)

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train_loss={row['train_loss_total']:.4f}"
            + (f" | val_loss={row['val_loss_total']:.4f}" if "val_loss_total" in row else "")
            + f" | lr={row['lr']:.6f}"
        )

        logger.log(row)
        history.append(row)

        if cfg.get("save_every_epoch", True):
            save_checkpoint(model, optimizer, epoch, row, ckpt_dir, model_name, scheduler)

    return history


@torch.no_grad()
def _compute_val_loss(
    model: torch.nn.Module,
    loss_fn: Callable | None,
    val_loader: DataLoader,
    device: str,
) -> float:
    """Compute average validation loss without gradient tracking."""
    was_training = model.training
    total_loss = 0.0
    n_batches = 0

    for images, targets in val_loader:
        images_t = [img.to(device) for img in images]
        targets_d = [
            {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()}
            for t in targets
        ]
        if loss_fn is not None:
            model.eval()
            outputs = model(torch.stack(images_t, dim=0))
            loss, _ = loss_fn(outputs, targets_d)
        else:
            # Torchvision Faster R-CNN only returns loss dict in train mode
            model.train()
            loss_dict = model(images_t, targets_d)
            loss = sum(loss_dict.values())

        total_loss += float(loss.item())
        n_batches += 1

    model.train(was_training)
    return total_loss / max(1, n_batches)


@torch.no_grad()
def evaluate_detector(
    model: torch.nn.Module,
    dataset,
    batch_size: int = 16,
    device: str = "cpu",
    conf_threshold: float = 0.25,
    eval_conf_threshold: float = 0.001,
    nms_threshold: float = 0.45,
    max_detections: int = 300,
    class_names: list[str] | None = None,
    fps_images: int = 100,
) -> DetectionMetrics:
    """Run inference on ``dataset`` and score using unified ``evaluator.py``.

    Generates predictions at ``eval_conf_threshold`` (default 0.001, up to
    ``max_detections`` = 300) for mAP calculation, while computing per-class
    Precision/Recall/F1 at ``conf_threshold`` (default 0.25).
    """
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn,
    )

    predictions: list[dict[str, Any]] = []
    ground_truths: list[dict[str, Any]] = []

    for images, targets in tqdm(loader, desc="Evaluating", leave=False):
        images_t = [img.to(device) for img in images]
        preds = model.predict(
            images_t,
            conf_threshold=eval_conf_threshold,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
        )
        for pred, tgt in zip(preds, targets):
            img_id = tgt["image_id"]
            predictions.append({
                "image_id": img_id,
                "boxes": pred["boxes"].cpu().numpy().tolist(),
                "labels": pred["labels"].cpu().numpy().tolist(),
                "scores": pred["scores"].cpu().numpy().tolist(),
            })
            ground_truths.append({
                "image_id": img_id,
                "boxes": tgt["boxes"].cpu().numpy().tolist(),
                "labels": tgt["labels"].cpu().numpy().tolist(),
            })
        del images_t, preds
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = evaluate_predictions(
        predictions=predictions,
        ground_truths=ground_truths,
        class_names=class_names,
        pr_conf_threshold=conf_threshold,
    )

    if len(dataset) > 0:
        metrics.inference_fps = benchmark_inference_speed(
            predict_fn=lambda img: model.predict(
                [img], conf_threshold=conf_threshold, nms_threshold=nms_threshold
            ),
            dataset=dataset,
            num_images=min(fps_images, len(dataset)),
            warmup=min(5, len(dataset)),
            device=device,
        )

    return metrics
