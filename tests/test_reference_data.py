"""Unit tests for reference tank photos, anti-leakage splits, and prepare_reference_data.py."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageOps, ImageStat

from ml.config import INPUT_HEIGHT, INPUT_WIDTH
from ml.prepare_reference_data import prepare_reference_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = REPO_ROOT / "dataset" / "reference_photos"


def _boxes_overlap(a: dict[str, float], b: dict[str, float]) -> bool:
    ax0, ay0 = float(a["x_pct"]), float(a["y_pct"])
    ax1, ay1 = ax0 + float(a["w_pct"]), ay0 + float(a["h_pct"])
    bx0, by0 = float(b["x_pct"]), float(b["y_pct"])
    bx1, by1 = bx0 + float(b["w_pct"]), by0 + float(b["h_pct"])
    return (ax0 < bx1) and (bx0 < ax1) and (ay0 < by1) and (by0 < ay1)


def test_reference_photos_and_disjoint_annotations() -> None:
    ann_path = REFERENCE_DIR / "annotations.json"
    assert ann_path.is_file()
    data = json.loads(ann_path.read_text())
    photos = data["photos"]
    assert len(photos) == 4

    seen_filenames: set[str] = set()
    for entry in photos:
        fn = entry["filename"]
        seen_filenames.add(fn)
        img_path = REFERENCE_DIR / fn
        assert img_path.is_file(), f"Missing reference photo: {img_path}"
        with Image.open(img_path) as raw_im:
            rgb = ImageOps.exif_transpose(raw_im).convert("RGB")
            assert rgb.width >= 600 and rgb.height >= 600

        regions = entry["regions"]
        assert regions
        train_regs = [r for r in regions if r["split"] == "train"]
        val_regs = [r for r in regions if r["split"] == "val"]
        test_regs = [r for r in regions if r["split"] == "test"]

        if fn == "PXL_20261206_135154205.jpg":
            assert len(train_regs) == 0, "Held-out camera angle must contain zero train regions"

        for tr in train_regs:
            for vr in val_regs:
                assert not _boxes_overlap(tr, vr), f"Train/val overlap in {fn}: {tr} vs {vr}"
            for ter in test_regs:
                assert not _boxes_overlap(tr, ter), f"Train/test overlap in {fn}: {tr} vs {ter}"
        for vr in val_regs:
            for ter in test_regs:
                assert not _boxes_overlap(vr, ter), f"Val/test overlap in {fn}: {vr} vs {ter}"

    assert seen_filenames == {
        "PXL_20261206_135140984.jpg",
        "PXL_20261206_135154205.jpg",
        "PXL_20261206_135200950.MP.jpg",
        "PXL_20261206_141525932.jpg",
    }


def test_prepare_reference_dataset_deterministic_and_valid(tmp_path: Path) -> None:
    ds_a = tmp_path / "ref_a"
    ds_b = tmp_path / "ref_b"

    manifest_a = prepare_reference_dataset(
        reference_dir=REFERENCE_DIR,
        output_dir=ds_a,
        train_per_class=12,
        val_per_class=4,
        test_per_class=3,
        seed=42,
    )
    prepare_reference_dataset(
        reference_dir=REFERENCE_DIR,
        output_dir=ds_b,
        train_per_class=12,
        val_per_class=4,
        test_per_class=3,
        seed=42,
    )

    saved_manifest = json.loads((ds_a / "reference_manifest.json").read_text())
    assert manifest_a == saved_manifest
    assert saved_manifest["splits"]["train"] == {"clear_water": 12, "ice": 12, "snow": 12}
    assert saved_manifest["splits"]["val"] == {"clear_water": 4, "ice": 4, "snow": 4}
    assert saved_manifest["splits"]["test"] == {"clear_water": 3, "ice": 3, "snow": 0}

    for split in ("train", "val", "test"):
        for cls_name, expected in saved_manifest["splits"][split].items():
            cls_dir_a = ds_a / split / cls_name
            cls_dir_b = ds_b / split / cls_name
            if expected == 0:
                assert not cls_dir_a.exists() or not list(cls_dir_a.glob("*.jpg"))
                continue
            files_a = sorted(cls_dir_a.glob("ref_*.jpg"))
            files_b = sorted(cls_dir_b.glob("ref_*.jpg"))
            assert len(files_a) == expected
            assert [f.name for f in files_a] == [f.name for f in files_b]
            assert files_a[0].read_bytes() == files_b[0].read_bytes()
            for img_path in files_a:
                with Image.open(img_path) as tile:
                    assert tile.mode == "RGB"
                    assert tile.size == (INPUT_WIDTH, INPUT_HEIGHT)
                    stat = ImageStat.Stat(tile.convert("L"))
                    assert stat.stddev[0] > 2.0
