"""Baseline CNN object detector built from scratch (no pretrained weights).

Architecture:
  - 5-block convolutional backbone (3 -> 32 -> 64 -> 128 -> 256 -> 512 channels),
    each block downsampling 2x via strided conv (640 -> 20x20 grid).
  - Single-shot anchor-based grid detection head (no region proposals)
    outputting [B, A, S, S, 5 + C] = (tx, ty, tw, th, obj_logit, cls_logits).
  - Loss: BCE (objectness) + SmoothL1 (box offsets) + CrossEntropy (class).
  - Decoding + batched NMS producing 1-indexed predictions compatible with
    ``src/engine/evaluator.py``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms


def _make_conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Two 3x3 conv+BN+LeakyReLU layers; second layer downsamples 2x."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.1, inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.1, inplace=True),
    )


def build_anchors(
    ratios: list[float] | None = None,
    base_scale: float = 0.12,
) -> torch.Tensor:
    """Create normalized (w, h) anchor boxes for each aspect ratio.

    Returns:
        FloatTensor of shape [num_anchors, 2] with normalized (w, h) in (0, 1].
    """
    if ratios is None:
        ratios = [0.5, 1.0, 2.0]
    anchors = []
    for r in ratios:
        w = base_scale * math.sqrt(r)
        h = base_scale / math.sqrt(r)
        anchors.append([w, h])
    return torch.tensor(anchors, dtype=torch.float32)


class BaselineCNNDetector(nn.Module):
    """Single-shot grid detector trained from scratch."""

    def __init__(
        self,
        num_classes: int = 4,
        backbone_channels: list[int] | None = None,
        anchor_ratios: list[float] | None = None,
        image_size: int = 640,
    ) -> None:
        super().__init__()
        if backbone_channels is None:
            backbone_channels = [32, 64, 128, 256, 512]
        if anchor_ratios is None:
            anchor_ratios = [0.5, 1.0, 2.0]

        self.num_classes = num_classes
        self.image_size = image_size
        self.grid_size = image_size // (2 ** len(backbone_channels))  # 640 / 32 = 20

        anchors = build_anchors(anchor_ratios)
        self.register_buffer("anchors", anchors)  # [A, 2]
        self.num_anchors = len(anchors)

        # 5-block convolutional backbone (from scratch)
        layers = []
        in_ch = 3
        for out_ch in backbone_channels:
            layers.append(_make_conv_block(in_ch, out_ch))
            in_ch = out_ch
        self.backbone = nn.Sequential(*layers)

        # Single-shot grid head
        out_per_anchor = 5 + num_classes  # tx, ty, tw, th, obj, cls[C]
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, self.num_anchors * out_per_anchor, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming initialization for conv layers (no pretrained weights)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape [B, 3, H, W].

        Returns:
            Raw grid predictions of shape [B, A, S, S, 5 + C].
        """
        feat = self.backbone(x)
        raw = self.head(feat)  # [B, A*(5+C), S, S]
        b, _, s, _ = raw.shape
        raw = raw.view(b, self.num_anchors, 5 + self.num_classes, s, s)
        return raw.permute(0, 1, 3, 4, 2).contiguous()  # [B, A, S, S, 5 + C]

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor | list[torch.Tensor],
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        max_detections: int = 100,
    ) -> list[dict[str, torch.Tensor]]:
        """Decode grid output into pixel boxes and apply per-class NMS.

        Returns:
            List of dicts (one per image) with keys:
              - ``boxes``:  FloatTensor [N, 4] in [x1, y1, x2, y2] pixel coords
              - ``labels``: LongTensor  [N]    1-indexed (1..num_classes)
              - ``scores``: FloatTensor [N]
        """
        if isinstance(images, list):
            images = torch.stack(images, dim=0)

        was_training = self.training
        self.eval()
        preds = self.forward(images)
        if was_training:
            self.train()

        return decode_grid_predictions(
            preds=preds,
            anchors=self.anchors,
            image_size=self.image_size,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
        )


def decode_grid_predictions(
    preds: torch.Tensor,
    anchors: torch.Tensor,
    image_size: int = 640,
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
    max_detections: int = 100,
) -> list[dict[str, torch.Tensor]]:
    """Decode [B, A, S, S, 5 + C] grid outputs into NMS-filtered boxes."""
    b, a, s, _, _ = preds.shape
    device = preds.device

    # Grid offsets [1, 1, S, S]
    gy, gx = torch.meshgrid(
        torch.arange(s, device=device, dtype=preds.dtype),
        torch.arange(s, device=device, dtype=preds.dtype),
        indexing="ij",
    )
    gx = gx.view(1, 1, s, s)
    gy = gy.view(1, 1, s, s)

    aw = anchors[:, 0].view(1, a, 1, 1).to(device)
    ah = anchors[:, 1].view(1, a, 1, 1).to(device)

    tx = preds[..., 0]
    ty = preds[..., 1]
    tw = preds[..., 2].clamp(-4.0, 4.0)
    th = preds[..., 3].clamp(-4.0, 4.0)
    obj_prob = torch.sigmoid(preds[..., 4])
    cls_probs = F.softmax(preds[..., 5:], dim=-1)

    cx = (gx + torch.sigmoid(tx)) / s
    cy = (gy + torch.sigmoid(ty)) / s
    bw = aw * torch.exp(tw)
    bh = ah * torch.exp(th)

    # Normalized -> pixel [x1, y1, x2, y2]
    x1 = ((cx - bw / 2.0) * image_size).clamp(0.0, float(image_size))
    y1 = ((cy - bh / 2.0) * image_size).clamp(0.0, float(image_size))
    x2 = ((cx + bw / 2.0) * image_size).clamp(0.0, float(image_size))
    y2 = ((cy + bh / 2.0) * image_size).clamp(0.0, float(image_size))

    cls_conf, cls_idx = cls_probs.max(dim=-1)  # 0-indexed class
    scores = obj_prob * cls_conf

    results: list[dict[str, torch.Tensor]] = []
    for i in range(b):
        flat_scores = scores[i].reshape(-1)
        flat_labels = cls_idx[i].reshape(-1) + 1  # 1-indexed to match dataset_voc / evaluator
        flat_boxes = torch.stack(
            [x1[i].reshape(-1), y1[i].reshape(-1), x2[i].reshape(-1), y2[i].reshape(-1)],
            dim=-1,
        )

        keep_mask = (flat_scores >= conf_threshold) & (flat_boxes[:, 2] > flat_boxes[:, 0]) & (flat_boxes[:, 3] > flat_boxes[:, 1])
        boxes_i = flat_boxes[keep_mask]
        scores_i = flat_scores[keep_mask]
        labels_i = flat_labels[keep_mask]

        if len(boxes_i) > 0:
            keep_nms = batched_nms(boxes_i, scores_i, labels_i, nms_threshold)
            keep_nms = keep_nms[:max_detections]
            boxes_i = boxes_i[keep_nms]
            scores_i = scores_i[keep_nms]
            labels_i = labels_i[keep_nms]

        results.append({
            "boxes": boxes_i,
            "labels": labels_i,
            "scores": scores_i,
        })

    return results


class BaselineDetectionLoss(nn.Module):
    """Multi-part loss for BaselineCNNDetector: objectness + box + classification."""

    def __init__(
        self,
        anchors: torch.Tensor,
        image_size: int = 640,
        obj_weight: float = 1.0,
        cls_weight: float = 1.0,
        box_weight: float = 5.0,
        noobj_weight: float = 1.5,
    ) -> None:
        super().__init__()
        self.register_buffer("anchors", anchors)
        self.image_size = image_size
        self.obj_weight = obj_weight
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.noobj_weight = noobj_weight

    def forward(
        self,
        preds: torch.Tensor,
        targets: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute detection loss over a batch.

        Args:
            preds:   [B, A, S, S, 5 + C] raw network output.
            targets: List of B dicts with ``boxes`` [N, 4] and ``labels`` [N] (1-indexed).
        """
        b, a, s, _, _ = preds.shape
        device = preds.device
        anchors = self.anchors.to(device)

        obj_target = torch.zeros((b, a, s, s), device=device, dtype=preds.dtype)
        pos_mask = torch.zeros((b, a, s, s), device=device, dtype=torch.bool)
        tx_target = torch.zeros((b, a, s, s), device=device, dtype=preds.dtype)
        ty_target = torch.zeros((b, a, s, s), device=device, dtype=preds.dtype)
        tw_target = torch.zeros((b, a, s, s), device=device, dtype=preds.dtype)
        th_target = torch.zeros((b, a, s, s), device=device, dtype=preds.dtype)
        cls_target = torch.zeros((b, a, s, s), device=device, dtype=torch.long)

        for img_idx, tgt in enumerate(targets):
            boxes = tgt["boxes"].to(device)
            labels = tgt["labels"].to(device)
            if len(boxes) == 0:
                continue

            # Normalize pixel [x1, y1, x2, y2] -> [cx, cy, w, h] in (0, 1]
            cx = ((boxes[:, 0] + boxes[:, 2]) / 2.0) / self.image_size
            cy = ((boxes[:, 1] + boxes[:, 3]) / 2.0) / self.image_size
            bw = ((boxes[:, 2] - boxes[:, 0]) / self.image_size).clamp(min=1e-4)
            bh = ((boxes[:, 3] - boxes[:, 1]) / self.image_size).clamp(min=1e-4)

            gx = (cx * s).long().clamp(0, s - 1)
            gy = (cy * s).long().clamp(0, s - 1)

            # Match each GT box to best-IoU anchor (centered at origin)
            inter_w = torch.min(bw.unsqueeze(1), anchors[:, 0].unsqueeze(0))
            inter_h = torch.min(bh.unsqueeze(1), anchors[:, 1].unsqueeze(0))
            inter = inter_w * inter_h
            union = (bw * bh).unsqueeze(1) + (anchors[:, 0] * anchors[:, 1]).unsqueeze(0) - inter
            best_anchor = (inter / union.clamp(min=1e-6)).argmax(dim=1)

            for k in range(len(boxes)):
                ak = int(best_anchor[k].item())
                gi = int(gx[k].item())
                gj = int(gy[k].item())

                pos_mask[img_idx, ak, gj, gi] = True
                obj_target[img_idx, ak, gj, gi] = 1.0
                tx_target[img_idx, ak, gj, gi] = (cx[k] * s - gi).clamp(1e-4, 1.0 - 1e-4)
                ty_target[img_idx, ak, gj, gi] = (cy[k] * s - gj).clamp(1e-4, 1.0 - 1e-4)
                tw_target[img_idx, ak, gj, gi] = torch.log(bw[k] / anchors[ak, 0]).clamp(-4.0, 4.0)
                th_target[img_idx, ak, gj, gi] = torch.log(bh[k] / anchors[ak, 1]).clamp(-4.0, 4.0)
                cls_target[img_idx, ak, gj, gi] = (labels[k] - 1).clamp(0, preds.shape[-1] - 6)

        # Objectness loss: separate pos/neg means + hard-negative mining so
        # background cells do not drown out positives AND high-scoring FPs
        # are actively suppressed.
        obj_logits = preds[..., 4]
        neg_mask = ~pos_mask
        neg_bce = F.binary_cross_entropy_with_logits(
            obj_logits[neg_mask], obj_target[neg_mask], reduction="none"
        )
        n_pos = int(pos_mask.sum().item())
        k = min(len(neg_bce), max(32, n_pos * 5))
        loss_obj_neg = 0.5 * neg_bce.mean() + 0.5 * neg_bce.topk(k).values.mean()
        if pos_mask.any():
            loss_obj_pos = F.binary_cross_entropy_with_logits(
                obj_logits[pos_mask], obj_target[pos_mask]
            )
            loss_obj = loss_obj_pos + self.noobj_weight * loss_obj_neg
        else:
            loss_obj = self.noobj_weight * loss_obj_neg

        if pos_mask.any():
            pred_xy = torch.sigmoid(preds[..., :2][pos_mask])
            tgt_xy = torch.stack([tx_target[pos_mask], ty_target[pos_mask]], dim=-1)
            pred_wh = preds[..., 2:4][pos_mask].clamp(-4.0, 4.0)
            tgt_wh = torch.stack([tw_target[pos_mask], th_target[pos_mask]], dim=-1)

            loss_box = F.smooth_l1_loss(pred_xy, tgt_xy) + F.smooth_l1_loss(pred_wh, tgt_wh)
            loss_cls = F.cross_entropy(preds[..., 5:][pos_mask], cls_target[pos_mask])
        else:
            loss_box = preds[..., :4].sum() * 0.0
            loss_cls = preds[..., 5:].sum() * 0.0

        total = (
            self.obj_weight * loss_obj
            + self.box_weight * loss_box
            + self.cls_weight * loss_cls
        )
        parts = {
            "loss_total": float(total.item()),
            "loss_obj": float(loss_obj.item()),
            "loss_box": float(loss_box.item()),
            "loss_cls": float(loss_cls.item()),
        }
        return total, parts
