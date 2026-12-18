"""Unit tests and headless AppTest smoke test for the Streamlit demo app."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from app.inference import (
    annotate_image,
    cap_image_size,
    decode_uploaded_bytes,
    encode_png_bytes,
    run_inference,
    summarize_detections,
)


class _FakeBoxes:
    def __init__(self, xyxy, cls_ids, confs) -> None:
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.cls = torch.tensor(cls_ids, dtype=torch.float32)
        self.conf = torch.tensor(confs, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


def test_cap_image_size_and_decode_bytes() -> None:
    big = np.zeros((1600, 2560, 3), dtype=np.uint8)
    capped = cap_image_size(big, max_side=1280)
    assert capped.shape == (800, 1280, 3)

    small = np.zeros((480, 640, 3), dtype=np.uint8)
    assert cap_image_size(small, max_side=1280).shape == (480, 640, 3)

    ok, buf = cv2.imencode(".jpg", small)
    assert ok
    decoded = decode_uploaded_bytes(buf.tobytes())
    assert decoded is not None and decoded.shape == (480, 640, 3)
    assert decode_uploaded_bytes(b"notanimage") is None


def test_run_inference_annotate_summarize_and_png() -> None:
    fake_res = SimpleNamespace(
        boxes=_FakeBoxes(
            xyxy=[[10.0, 20.0, 100.0, 120.0], [150.0, 160.0, 240.0, 260.0]],
            cls_ids=[0, 3],   # D00, D40
            confs=[0.62, 0.89],
        )
    )
    mock_model = MagicMock()
    mock_model.predict.return_value = [fake_res]

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = run_inference(mock_model, img, conf_threshold=0.25, nms_threshold=0.45, selected_classes=["D00", "D40"])
    assert len(dets) == 2
    assert dets[0]["class_code"] == "D40"  # sorted highest confidence first
    assert dets[1]["class_code"] == "D00"

    # Filtering to D40 only
    dets_filtered = run_inference(mock_model, img, selected_classes=["D40"])
    assert len(dets_filtered) == 1
    assert dets_filtered[0]["class_code"] == "D40"

    annotated = annotate_image(img, dets, show_labels=True)
    assert annotated.shape == img.shape
    assert not np.array_equal(annotated, img)

    summary = summarize_detections(dets)
    assert summary["total"] == 2
    assert summary["counts"] == {"D00": 1, "D10": 0, "D20": 0, "D40": 1}
    assert summary["top_detection"]["class_code"] == "D40"
    assert len(summary["df"]) == 2

    png_bytes = encode_png_bytes(annotated)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_streamlit_app_smoke_missing_weights(monkeypatch) -> None:
    import app.inference as inf_module

    monkeypatch.setattr(inf_module, "load_yolo_model", lambda *_args, **_kwargs: None)
    app_path = Path(__file__).resolve().parent.parent / "app" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    # Sidebar controls exist
    assert len(at.slider) == 2
    assert len(at.multiselect) == 1
    assert len(at.toggle) == 1
    # Missing weights instruction card is rendered
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Model weights not found" in markdown_text
