"""Unit tests for BaselineCNNDetector, loss, NMS decoding, and trainer checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.engine.evaluator import evaluate_predictions
from src.engine.trainer import find_latest_checkpoint, train_detector
from src.models.baseline_cnn import BaselineCNNDetector, BaselineDetectionLoss


class _DummyDetectionDataset(Dataset):
    def __init__(self, n: int = 4) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        img = torch.rand(3, 640, 640)
        target = {
            "boxes": torch.tensor([[100.0, 120.0, 220.0, 260.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "image_id": idx,
        }
        return img, target

    @staticmethod
    def collate_fn(batch):
        imgs, tgts = zip(*batch)
        return list(imgs), list(tgts)


def test_baseline_forward_loss_and_predict() -> None:
    model = BaselineCNNDetector(num_classes=4, image_size=640)
    loss_fn = BaselineDetectionLoss(anchors=model.anchors, image_size=640)

    x = torch.rand(2, 3, 640, 640)
    out = model(x)
    assert out.shape == (2, 3, 20, 20, 9)

    targets = [
        {"boxes": torch.tensor([[80.0, 90.0, 200.0, 220.0]]), "labels": torch.tensor([2])},
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64)},
    ]
    loss, parts = loss_fn(out, targets)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    assert set(parts.keys()) == {"loss_total", "loss_obj", "loss_box", "loss_cls"}

    loss.backward()

    preds = model.predict(x, conf_threshold=0.01, nms_threshold=0.5)
    assert len(preds) == 2
    for p in preds:
        assert p["boxes"].ndim == 2 and p["boxes"].shape[1] == 4
        if len(p["labels"]) > 0:
            assert p["labels"].min().item() >= 1
            assert p["labels"].max().item() <= 4

    # Compatible with unified evaluator
    eval_preds = [
        {
            "image_id": i,
            "boxes": preds[i]["boxes"].tolist(),
            "labels": preds[i]["labels"].tolist(),
            "scores": preds[i]["scores"].tolist(),
        }
        for i in range(2)
    ]
    eval_gts = [
        {"image_id": i, "boxes": targets[i]["boxes"].tolist(), "labels": targets[i]["labels"].tolist()}
        for i in range(2)
    ]
    m = evaluate_predictions(eval_preds, eval_gts)
    assert 0.0 <= m.mAP_50 <= 1.0


def test_trainer_saves_and_resumes_checkpoints(tmp_path: Path) -> None:
    ds = _DummyDetectionDataset(n=4)
    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)

    model = BaselineCNNDetector(num_classes=4, image_size=640)
    loss_fn = BaselineDetectionLoss(anchors=model.anchors, image_size=640)

    cfg = {
        "model_name": "baseline_cnn",
        "epochs": 1,
        "learning_rate": 1e-3,
        "optimizer": "adam",
        "weight_decay": 1e-4,
        "lr_scheduler": "cosine",
        "warmup_epochs": 0,
        "checkpoint_dir": str(tmp_path / "ckpts"),
        "save_every_epoch": True,
    }
    train_detector(model, loss_fn, loader, loader, cfg, device="cpu", log_dir=tmp_path / "logs")
    ckpt1 = find_latest_checkpoint(cfg["checkpoint_dir"], "baseline_cnn")
    assert ckpt1 is not None and ckpt1.name == "baseline_cnn_epoch001.pt"

    # Resume for epoch 2
    cfg["epochs"] = 2
    model2 = BaselineCNNDetector(num_classes=4, image_size=640)
    train_detector(model2, loss_fn, loader, loader, cfg, device="cpu", resume_path=ckpt1, log_dir=tmp_path / "logs")
    ckpt2 = find_latest_checkpoint(cfg["checkpoint_dir"], "baseline_cnn")
    assert ckpt2 is not None and ckpt2.name == "baseline_cnn_epoch002.pt"
