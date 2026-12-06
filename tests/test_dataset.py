"""Unit tests for the Stage 1 data pipeline (parse_voc, split, clean, dataset_voc, prepare_yolo)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import requests

from src.data.augment import get_train_transforms, get_val_transforms
from src.data.clean import clean_and_resize_split, letterbox_resize, rescale_boxes
from src.data.dataset_voc import RoadDamageDataset
from src.data.download import (
    _country_already_downloaded,
    _download_one_file,
    download_rdd2022,
    select_country_files,
)
from src.data.parse_voc import parse_all_countries
from src.data.parse_yolo_raw import parse_all_countries_yolo
from src.data.prepare_yolo import prepare_yolo_dataset
from src.data.split import split_annotations


def _make_synthetic_country(
    raw_dir: Path,
    country: str,
    n_images: int = 5,
    img_w: int = 800,
    img_h: int = 600,
) -> None:
    """Create synthetic JPEG images and Pascal VOC XML files for testing."""
    img_dir = raw_dir / country / "train" / "images"
    xml_dir = raw_dir / country / "train" / "annotations" / "xmls"
    img_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)

    classes = ["D00", "D10", "D20", "D40"]
    for i in range(n_images):
        img_id = f"{country}_{i:04d}"
        img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"{img_id}.jpg"), img)

        cls_name = classes[i % len(classes)]
        xml_content = f"""<annotation>
    <filename>{img_id}.jpg</filename>
    <size>
        <width>{img_w}</width>
        <height>{img_h}</height>
        <depth>3</depth>
    </size>
    <object>
        <name>{cls_name}</name>
        <bndbox>
            <xmin>50</xmin>
            <ymin>60</ymin>
            <xmax>250</xmax>
            <ymax>260</ymax>
        </bndbox>
    </object>
    <object>
        <name>D99_INVALID</name>
        <bndbox>
            <xmin>10</xmin>
            <ymin>10</ymin>
            <xmax>20</xmax>
            <ymax>20</ymax>
        </bndbox>
    </object>
    <object>
        <name>D00</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>100</ymin>
            <xmax>100</xmax>
            <ymax>150</ymax>
        </bndbox>
    </object>
</annotation>
"""
        (xml_dir / f"{img_id}.xml").write_text(xml_content, encoding="utf-8")


def test_parse_split_clean_and_yolo(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    countries = ["Japan", "Czech", "India"]

    _make_synthetic_country(raw_dir, "Japan", n_images=10)
    _make_synthetic_country(raw_dir, "Czech", n_images=10)
    _make_synthetic_country(raw_dir, "India", n_images=5)

    anns = parse_all_countries(raw_dir, countries)
    assert len(anns) == 25
    assert all(len(a["boxes"]) == 1 for a in anns)

    splits = split_annotations(
        anns,
        holdout_country="India",
        ratios={"train": 0.8, "val": 0.1, "test": 0.1},
        seed=42,
    )
    assert len(splits["test_unseen"]) == 5
    assert all(a["country"] == "India" for a in splits["test_unseen"])
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 20

    processed_splits = {}
    for name, data in splits.items():
        processed_splits[name] = clean_and_resize_split(
            data, processed_dir, name, target_size=640
        )
        out_json = processed_dir / f"{name}.json"
        out_json.write_text(json.dumps(processed_splits[name]), encoding="utf-8")

    sample = processed_splits["train"][0]
    img = cv2.imread(sample["image_path"])
    assert img.shape == (640, 640, 3)

    ds = RoadDamageDataset(processed_splits["train"])
    img_t, target = ds[0]
    assert img_t.shape == (3, 640, 640)
    assert target["boxes"].shape == (1, 4)
    assert target["labels"].shape == (1,)

    yaml_path = prepare_yolo_dataset(processed_dir, tmp_path)
    assert yaml_path.exists()
    train_labels = list((processed_dir / "yolo" / "train" / "labels").glob("*.txt"))
    assert len(train_labels) == len(processed_splits["train"])


def test_letterbox_and_rescale() -> None:
    img = np.zeros((300, 600, 3), dtype=np.uint8)
    canvas, scale, pad = letterbox_resize(img, target_size=640)
    assert canvas.shape == (640, 640, 3)
    assert abs(scale - (640 / 600)) < 1e-5
    boxes = [{"label": "D40", "xmin": 0, "ymin": 0, "xmax": 300, "ymax": 150}]
    rescaled = rescale_boxes(boxes, scale, pad, 600, 300, target_size=640)
    assert len(rescaled) == 1
    assert rescaled[0]["xmax"] > rescaled[0]["xmin"]
    assert rescaled[0]["ymax"] > rescaled[0]["ymin"]


def test_parse_yolo_raw_and_country_filter(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    for country, n in [("Czech", 4), ("India", 3)]:
        img_dir = raw_dir / country / "images"
        lbl_dir = raw_dir / country / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            stem = f"{country}_{i:06d}"
            img = np.zeros((600, 600, 3), dtype=np.uint8)
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
            # class 3 = D40 (pothole)
            (lbl_dir / f"{stem}.txt").write_text(
                "3 0.500000 0.500000 0.200000 0.100000\n", encoding="utf-8"
            )

    anns = parse_all_countries_yolo(raw_dir, ["Czech", "India"])
    assert len(anns) == 7
    assert anns[0]["boxes"][0]["label"] == "D40"
    assert anns[0]["width"] == 600 and anns[0]["height"] == 600

    splits = split_annotations(
        anns, holdout_country="India", seed=42
    )
    assert len(splits["test_unseen"]) == 3
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 4

    # Also verify splitting works cleanly when hold-out country is absent
    czech_only = [a for a in anns if a["country"] == "Czech"]
    splits_no_holdout = split_annotations(
        czech_only, holdout_country="India", seed=42
    )
    assert splits_no_holdout["test_unseen"] == []
    assert len(splits_no_holdout["train"]) + len(splits_no_holdout["val"]) + len(splits_no_holdout["test"]) == 4


def test_empty_label_file_kept_as_background_and_missing_raises(tmp_path: Path) -> None:
    """Empty .txt file is background; missing .txt file must raise FileNotFoundError."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    img_dir = raw_dir / "United_States" / "images"
    lbl_dir = raw_dir / "United_States" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Image with an EMPTY label file -> valid background frame
    cv2.imwrite(str(img_dir / "United_States_000002.jpg"), np.zeros((600, 600, 3), dtype=np.uint8))
    (lbl_dir / "United_States_000002.txt").write_text("", encoding="utf-8")

    anns = parse_all_countries_yolo(raw_dir, ["United_States"])
    assert len(anns) == 1
    assert anns[0]["boxes"] == []

    cleaned = clean_and_resize_split(anns, processed_dir, "train", target_size=640)
    assert len(cleaned) == 1
    assert cleaned[0]["boxes"] == []

    for tf in (get_train_transforms(640), get_val_transforms(640)):
        ds = RoadDamageDataset(cleaned, transforms=tf)
        assert len(ds) == 1
        img_t, target = ds[0]
        assert img_t.shape == (3, 640, 640)
        assert target["boxes"].shape == (0, 4)
        assert target["labels"].shape == (0,)

    (processed_dir / "train.json").write_text(json.dumps(cleaned), encoding="utf-8")
    prepare_yolo_dataset(processed_dir, tmp_path)
    yolo_lbls = sorted((processed_dir / "yolo" / "train" / "labels").glob("*.txt"))
    assert len(yolo_lbls) == 1
    assert yolo_lbls[0].read_text(encoding="utf-8") == ""

    # 2. Add an image with NO label file -> must raise FileNotFoundError
    cv2.imwrite(str(img_dir / "United_States_000001.jpg"), np.zeros((600, 600, 3), dtype=np.uint8))
    with pytest.raises(FileNotFoundError, match="Missing label file"):
        parse_all_countries_yolo(raw_dir, ["United_States"])


def test_country_already_downloaded_requires_matching_labels(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    img_dir = raw_dir / "United_States" / "images"
    lbl_dir = raw_dir / "United_States" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(img_dir / "United_States_000001.jpg"), np.zeros((10, 10, 3), dtype=np.uint8))
    cv2.imwrite(str(img_dir / "United_States_000002.jpg"), np.zeros((10, 10, 3), dtype=np.uint8))
    (lbl_dir / "United_States_000001.txt").write_text("", encoding="utf-8")

    # Missing 1 label file -> must return False
    assert _country_already_downloaded(raw_dir, "United_States") is False

    # Add the second label file -> must return True
    (lbl_dir / "United_States_000002.txt").write_text("", encoding="utf-8")
    assert _country_already_downloaded(raw_dir, "United_States") is True
    assert _country_already_downloaded(raw_dir, "United_States", expected_count=5) is False


def test_select_country_files_deterministic_subset() -> None:
    repo_files = []
    for i in range(10):
        repo_files.append(f"data/images/train/shard_000/Czech_{i:06d}.jpg")
        repo_files.append(f"data/labels/train/shard_000/Czech_{i:06d}.txt")
    for i in range(6):
        repo_files.append(f"data/images/valid/shard_000/India_{i:06d}.jpg")
        repo_files.append(f"data/labels/valid/shard_000/India_{i:06d}.txt")

    sel1 = select_country_files(repo_files, ["Czech", "India"], subset_counts={"Czech": 4, "India": 3}, seed=42)
    sel2 = select_country_files(repo_files, ["Czech", "India"], subset_counts={"Czech": 4, "India": 3}, seed=42)
    assert len(sel1["Czech"]) == 4
    assert len(sel1["India"]) == 3
    assert sel1 == sel2


def test_download_one_file_retries_on_429_and_skips_existing(tmp_path: Path) -> None:
    dest = tmp_path / "Czech_000001.jpg"

    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0"})
    resp_200 = MagicMock(status_code=200, content=b"fakejpgdata")
    session = MagicMock()
    session.get.side_effect = [resp_429, resp_200]

    with patch("src.data.download.time.sleep") as mock_sleep:
        status = _download_one_file(session, "https://example.com/a.jpg", dest)
        assert status == "downloaded"
        assert dest.read_bytes() == b"fakejpgdata"
        assert session.get.call_count == 2
        mock_sleep.assert_called_once()

    # Second call should skip without making any GET request
    status_again = _download_one_file(session, "https://example.com/a.jpg", dest)
    assert status_again == "skipped"
    assert session.get.call_count == 2


def test_download_one_file_retries_on_timeout_and_connection_error(tmp_path: Path) -> None:
    dest = tmp_path / "India_000001.jpg"
    resp_200 = MagicMock(status_code=200, content=b"okjpg")
    session = MagicMock()
    session.get.side_effect = [
        requests.exceptions.ReadTimeout("timed out"),
        requests.exceptions.ConnectionError("reset"),
        MagicMock(status_code=503, headers={}),
        resp_200,
    ]

    with patch("src.data.download.time.sleep") as mock_sleep:
        status = _download_one_file(session, "https://example.com/b.jpg", dest, max_retries=5)
        assert status == "downloaded"
        assert dest.read_bytes() == b"okjpg"
        assert session.get.call_count == 4
        assert mock_sleep.call_count == 3

    # When all retries fail, it must return "failed" without raising
    dest_fail = tmp_path / "India_000002.jpg"
    session_fail = MagicMock()
    session_fail.get.side_effect = requests.exceptions.ReadTimeout("still timing out")
    with patch("src.data.download.time.sleep"):
        status_fail = _download_one_file(session_fail, "https://example.com/c.jpg", dest_fail, max_retries=2)
        assert status_fail == "failed"
        assert not dest_fail.exists()


def test_download_rdd2022_mocked_uses_subset(tmp_path: Path) -> None:
    repo_files = []
    for i in range(5):
        repo_files.append(f"data/images/train/shard_000/Czech_{i:06d}.jpg")
        repo_files.append(f"data/labels/train/shard_000/Czech_{i:06d}.txt")

    fake_resp = MagicMock(status_code=200, content=b"data")
    with patch("src.data.download.HfApi") as mock_api_cls, patch("src.data.download.requests.Session") as mock_sess_cls:
        mock_api_cls.return_value.list_repo_files.return_value = repo_files
        mock_sess_cls.return_value.get.return_value = fake_resp

        download_rdd2022(
            tmp_path,
            countries=["Czech"],
            subset_counts={"Czech": 3},
            seed=42,
            max_workers=2,
        )

    assert len(list((tmp_path / "Czech" / "images").glob("*.jpg"))) == 3
    assert len(list((tmp_path / "Czech" / "labels").glob("*.txt"))) == 3
