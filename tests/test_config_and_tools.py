"""Tests verifying ACAP manifest configs, Python/C ROI parity, and tools."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from ml.config import INPUT_HEIGHT, INPUT_WIDTH, ROI, compute_tile_crops
from tools.collect_pool_frames import parse_roi, slice_and_save_tiles
from tools.configure_camera_params import PARAM_NAMES, build_param_update_query

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_acap_manifests_have_required_artpec9_and_param_config() -> None:
    for suffix, expect_dlpu in (("artpec9", True), ("cpu", False)):
        manifest_path = REPO_ROOT / "acap" / "app" / f"manifest.json.{suffix}"
        data = json.loads(manifest_path.read_text())
        assert data["schemaVersion"] == "2.2.0"
        assert "video" in data["resources"]["linux"]["user"]["groups"]
        if expect_dlpu:
            assert data["resources"]["deepLearningProcessor"] == {
                "enabled": True,
                "required": True,
            }
            assert "a9-dlpu-tflite" in data["acapPackageConf"]["setup"]["runOptions"]
        else:
            assert "deepLearningProcessor" not in data["resources"]
            assert "cpu-tflite" in data["acapPackageConf"]["setup"]["runOptions"]

        params = data["acapPackageConf"]["configuration"]["paramConfig"]
        names = [p["name"] for p in params]
        assert names == list(PARAM_NAMES)


def test_python_and_c_tile_crops_match_identically(tmp_path: Path) -> None:
    gcc = shutil.which("gcc")
    assert gcc is not None, "gcc must be available to verify Python/C crop parity"

    harness_c = tmp_path / "crop_dump.c"
    harness_c.write_text(
        """
#include "pool_logic.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc != 8) return 1;
    pool_config_t cfg;
    pool_config_init_defaults(&cfg);
    unsigned int fw = (unsigned int)atoi(argv[1]);
    unsigned int fh = (unsigned int)atoi(argv[2]);
    cfg.roi_x_pct = atoi(argv[3]);
    cfg.roi_y_pct = atoi(argv[4]);
    cfg.roi_w_pct = atoi(argv[5]);
    cfg.roi_h_pct = atoi(argv[6]);
    cfg.grid_size = atoi(argv[7]);

    pool_crop_rect_t crops[POOL_MAX_TILES];
    size_t n = pool_compute_tile_crops(fw, fh, &cfg, crops, POOL_MAX_TILES);
    for (size_t i = 0; i < n; i++) {
        printf("%u,%u,%u,%u,%d,%d\\n",
               crops[i].x, crops[i].y, crops[i].w, crops[i].h, crops[i].row, crops[i].col);
    }
    return 0;
}
""".lstrip()
    )

    bin_path = tmp_path / "crop_dump"
    subprocess.run(
        [
            gcc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'acap' / 'app'}",
            str(REPO_ROOT / "acap" / "app" / "pool_logic.c"),
            str(harness_c),
            "-o",
            str(bin_path),
        ],
        check=True,
    )

    cases = [
        (640, 360, ROI(10, 15, 80, 70, 2)),
        (640, 480, ROI(7, 13, 73, 61, 3)),
        (1920, 1080, ROI(0, 0, 100, 100, 4)),
        (320, 240, ROI(93, 91, 9, 9, 3)),
    ]
    for fw, fh, roi in cases:
        py_crops = compute_tile_crops(fw, fh, roi)
        res = subprocess.run(
            [
                str(bin_path),
                str(fw),
                str(fh),
                str(roi.x_pct),
                str(roi.y_pct),
                str(roi.w_pct),
                str(roi.h_pct),
                str(roi.grid_size),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        c_rows = [
            tuple(int(v) for v in line.split(",")) for line in res.stdout.strip().splitlines()
        ]
        py_rows = [(c.x, c.y, c.w, c.h, c.row, c.col) for c in py_crops]
        assert c_rows == py_rows


def test_collect_pool_frames_slicing_and_vapix_query(tmp_path: Path) -> None:
    img = Image.new("RGB", (640, 360), (40, 120, 180))
    roi = parse_roi("10,15,80,70", grid=2)
    saved = slice_and_save_tiles(
        img=img,
        roi=roi,
        output_dir=tmp_path,
        split="train",
        label="clear_water",
        prefix="test_snap",
        save_full_frame=True,
    )
    assert len(saved) == 4
    assert (tmp_path / "raw_frames" / "clear_water" / "test_snap.jpg").is_file()
    for p in saved:
        with Image.open(p) as tile:
            assert tile.size == (INPUT_WIDTH, INPUT_HEIGHT)

    query = build_param_update_query({"RoiX": 12, "GridSize": 3})
    assert query == {
        "action": "update",
        "root.pool_snow_ice.RoiX": "12",
        "root.pool_snow_ice.GridSize": "3",
    }
