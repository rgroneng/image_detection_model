"""Unit tests for ml/synthetic_pool_data.py."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageStat

from ml.config import CLASSES, INPUT_HEIGHT, INPUT_WIDTH
from ml.synthetic_pool_data import generate_dataset


def test_generate_dataset_structure_and_determinism(tmp_path: Path) -> None:
    ds_a = tmp_path / "ds_a"
    ds_b = tmp_path / "ds_b"

    manifest_a = generate_dataset(ds_a, per_class=20, val_split=0.15, test_split=0.15, seed=123)
    generate_dataset(ds_b, per_class=20, val_split=0.15, test_split=0.15, seed=123)

    assert manifest_a["classes"] == list(CLASSES)
    saved_manifest = json.loads((ds_a / "manifest.json").read_text())
    assert saved_manifest["splits"]["train"]["clear_water"] == 14
    assert saved_manifest["splits"]["val"]["ice"] == 3
    assert saved_manifest["splits"]["test"]["snow"] == 3

    for split in ("train", "val", "test"):
        for cls_name in CLASSES:
            files_a = sorted((ds_a / split / cls_name).glob("*.jpg"))
            files_b = sorted((ds_b / split / cls_name).glob("*.jpg"))
            assert len(files_a) == saved_manifest["splits"][split][cls_name]
            assert [f.name for f in files_a] == [f.name for f in files_b]
            assert files_a[0].read_bytes() == files_b[0].read_bytes()


def test_generated_images_dimensions_and_class_separation(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    generate_dataset(ds, per_class=20, seed=7)

    mean_luma: dict[str, float] = {}
    for cls_name in CLASSES:
        lumas: list[float] = []
        for img_path in (ds / "train" / cls_name).glob("*.jpg"):
            with Image.open(img_path) as im:
                assert im.mode == "RGB"
                assert im.size == (INPUT_WIDTH, INPUT_HEIGHT)
                stat = ImageStat.Stat(im.convert("L"))
                assert stat.stddev[0] > 1.5
                lumas.append(stat.mean[0])
        mean_luma[cls_name] = sum(lumas) / len(lumas)

    # Snow should be brighter on average than clear pool water
    assert mean_luma["snow"] > mean_luma["clear_water"]
