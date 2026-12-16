"""Model loading, image preprocessing, inference, and annotation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

MODEL_NAME = "YOLOv8s"
MODEL_IMAGE_SIZE = 640
DEFAULT_WEIGHTS_PATH = Path("app/weights/yolov8s_best.pt")

# Single source of truth for class metadata, descriptions, and colors.
CLASS_META: dict[str, dict[str, Any]] = {
    "D00": {
        "id": 0,
        "name": "Longitudinal Crack",
        "description": "Crack running parallel to the direction of traffic along the wheel path or lane.",
        "hex": "#16A34A",
        "bgr": (74, 163, 22),
    },
    "D10": {
        "id": 1,
        "name": "Transverse Crack",
        "description": "Crack running perpendicular to the road centerline across the lane.",
        "hex": "#D97706",
        "bgr": (6, 119, 217),
    },
    "D20": {
        "id": 2,
        "name": "Alligator Crack",
        "description": "Interconnected fatigue cracking forming a mesh or crocodile-skin pattern.",
        "hex": "#DC2626",
        "bgr": (38, 38, 220),
    },
    "D40": {
        "id": 3,
        "name": "Pothole",
        "description": "Bowl-shaped depression or cavity where pavement surface material has broken away.",
        "hex": "#7C3AED",
        "bgr": (237, 58, 124),
    },
}

ID_TO_CODE: dict[int, str] = {meta["id"]: code for code, meta in CLASS_META.items()}
ALL_CLASS_CODES: list[str] = list(CLASS_META.keys())


@st.cache_resource(show_spinner="Loading YOLOv8s weights...")
def load_yolo_model(weights_path: str | Path = DEFAULT_WEIGHTS_PATH):
    """Load YOLOv8s model on CPU, returning None if weights are not present."""
    path = Path(weights_path)
    if not path.exists():
        return None
    from ultralytics import YOLO

    return YOLO(str(path))


def cap_image_size(bgr_img: np.ndarray, max_side: int = 1280) -> np.ndarray:
    """Resize image proportionally so its longest side does not exceed ``max_side``."""
    h, w = bgr_img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr_img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def decode_uploaded_bytes(raw_bytes: bytes) -> np.ndarray | None:
    """Decode raw image bytes into a BGR numpy array, or None if invalid."""
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def run_inference(
    model: Any,
    bgr_img: np.ndarray,
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
    selected_classes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run CPU inference and return structured detection dicts."""
    allowed = set(selected_classes) if selected_classes is not None else set(ALL_CLASS_CODES)
    results = model.predict(
        source=bgr_img,
        imgsz=MODEL_IMAGE_SIZE,
        conf=conf_threshold,
        iou=nms_threshold,
        device="cpu",
        verbose=False,
    )
    if not results:
        return []

    boxes_obj = getattr(results[0], "boxes", None)
    if boxes_obj is None or len(boxes_obj) == 0:
        return []

    xyxy = boxes_obj.xyxy.cpu().numpy().tolist()
    cls_ids = boxes_obj.cls.cpu().numpy().tolist()
    confs = boxes_obj.conf.cpu().numpy().tolist()

    detections: list[dict[str, Any]] = []
    for box, cid, score in zip(xyxy, cls_ids, confs):
        code = ID_TO_CODE.get(int(cid))
        if code is None or code not in allowed:
            continue
        detections.append({
            "class_code": code,
            "class_name": CLASS_META[code]["name"],
            "confidence": float(score),
            "xmin": float(box[0]),
            "ymin": float(box[1]),
            "xmax": float(box[2]),
            "ymax": float(box[3]),
        })

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def annotate_image(
    bgr_img: np.ndarray,
    detections: list[dict[str, Any]],
    show_labels: bool = True,
) -> np.ndarray:
    """Draw bounding boxes (and optional labels) on a copy of ``bgr_img``."""
    canvas = bgr_img.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 320)))
    font_scale = max(0.48, min(0.85, min(h, w) / 900.0))

    for det in detections:
        code = det["class_code"]
        color = CLASS_META[code]["bgr"]
        x1 = max(0, int(round(det["xmin"])))
        y1 = max(0, int(round(det["ymin"])))
        x2 = min(w - 1, int(round(det["xmax"])))
        y2 = min(h - 1, int(round(det["ymax"])))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        if show_labels:
            label_text = f"{code} {det['confidence']:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            pill_top = max(0, y1 - th - baseline - 6)
            pill_bottom = max(th + baseline + 6, y1)
            cv2.rectangle(
                canvas,
                (x1, pill_top),
                (min(w - 1, x1 + tw + 8), pill_bottom),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                label_text,
                (x1 + 4, pill_bottom - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return canvas


def summarize_detections(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute total detections, per-class counts, top detection, and DataFrame."""
    counts = {code: 0 for code in ALL_CLASS_CODES}
    for det in detections:
        code = det["class_code"]
        if code in counts:
            counts[code] += 1

    top_det = detections[0] if detections else None
    df = pd.DataFrame(
        [
            {
                "Code": d["class_code"],
                "Damage Type": d["class_name"],
                "Confidence": round(d["confidence"], 4),
                "xmin": round(d["xmin"], 1),
                "ymin": round(d["ymin"], 1),
                "xmax": round(d["xmax"], 1),
                "ymax": round(d["ymax"], 1),
            }
            for d in detections
        ],
        columns=["Code", "Damage Type", "Confidence", "xmin", "ymin", "xmax", "ymax"],
    )
    return {
        "total": len(detections),
        "counts": counts,
        "top_detection": top_det,
        "df": df,
    }


def encode_png_bytes(bgr_img: np.ndarray) -> bytes:
    """Encode a BGR image to PNG bytes in memory (never written to disk)."""
    ok, buf = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode annotated image as PNG.")
    return buf.tobytes()
