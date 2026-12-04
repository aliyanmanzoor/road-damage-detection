"""Unit tests for the Stage 1 data pipeline (parse_voc, split, clean, dataset_voc, prepare_yolo)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.data.augment import get_train_transforms, get_val_transforms
from src.data.clean import clean_and_resize_split, letterbox_resize, rescale_boxes
from src.data.dataset_voc import RoadDamageDataset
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
    countries = ["Japan", "India", "United_States"]

    _make_synthetic_country(raw_dir, "Japan", n_images=10)
    _make_synthetic_country(raw_dir, "India", n_images=10)
    _make_synthetic_country(raw_dir, "United_States", n_images=5)

    anns = parse_all_countries(raw_dir, countries)
    assert len(anns) == 25
    assert all(len(a["boxes"]) == 1 for a in anns)

    splits = split_annotations(
        anns,
        holdout_country="United_States",
        ratios={"train": 0.8, "val": 0.1, "test": 0.1},
        seed=42,
    )
    assert len(splits["test_unseen"]) == 5
    assert all(a["country"] == "United_States" for a in splits["test_unseen"])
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
    for country, n in [("Czech", 4), ("United_States", 3)]:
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

    anns = parse_all_countries_yolo(raw_dir, ["Czech", "United_States"])
    assert len(anns) == 7
    assert anns[0]["boxes"][0]["label"] == "D40"
    assert anns[0]["width"] == 600 and anns[0]["height"] == 600

    splits = split_annotations(
        anns, holdout_country="United_States", seed=42
    )
    assert len(splits["test_unseen"]) == 3
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 4


def test_missing_and_empty_label_files_kept_as_background(tmp_path: Path) -> None:
    """Images with no .txt file or an empty .txt file must be kept as background."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    img_dir = raw_dir / "United_States" / "images"
    lbl_dir = raw_dir / "United_States" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Image with NO label file at all
    cv2.imwrite(str(img_dir / "United_States_000001.jpg"), np.zeros((600, 600, 3), dtype=np.uint8))
    # 2. Image with an EMPTY label file
    cv2.imwrite(str(img_dir / "United_States_000002.jpg"), np.zeros((600, 600, 3), dtype=np.uint8))
    (lbl_dir / "United_States_000002.txt").write_text("", encoding="utf-8")

    anns = parse_all_countries_yolo(raw_dir, ["United_States"])
    assert len(anns) == 2
    assert all(a["boxes"] == [] for a in anns)

    cleaned = clean_and_resize_split(anns, processed_dir, "test_unseen", target_size=640)
    assert len(cleaned) == 2
    assert all(c["boxes"] == [] for c in cleaned)

    # Verify RoadDamageDataset with both train & val Albumentations transforms
    for tf in (get_train_transforms(640), get_val_transforms(640)):
        ds = RoadDamageDataset(cleaned, transforms=tf)
        assert len(ds) == 2
        for i in range(len(ds)):
            img_t, target = ds[i]
            assert img_t.shape == (3, 640, 640)
            assert target["boxes"].shape == (0, 4)
            assert target["labels"].shape == (0,)

    # Verify YOLO conversion writes empty .txt files for background images
    (processed_dir / "train.json").write_text(json.dumps(cleaned), encoding="utf-8")
    prepare_yolo_dataset(processed_dir, tmp_path)
    yolo_lbls = sorted((processed_dir / "yolo" / "train" / "labels").glob("*.txt"))
    assert len(yolo_lbls) == 2
    assert all(p.read_text(encoding="utf-8") == "" for p in yolo_lbls)
