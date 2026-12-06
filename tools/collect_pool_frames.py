"""Collect labeled pool ROI tiles from an AXIS P3278-LV camera or local photos."""

from __future__ import annotations

import argparse
import hashlib
import io
import time
import urllib.request
from pathlib import Path

from PIL import Image

from ml.config import CLASSES, INPUT_HEIGHT, INPUT_WIDTH, ROI, compute_tile_crops


def parse_roi(raw: str, grid: int) -> ROI:
    parts = [int(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--roi must be 'x_pct,y_pct,w_pct,h_pct', got {raw!r}")
    return ROI(x_pct=parts[0], y_pct=parts[1], w_pct=parts[2], h_pct=parts[3], grid_size=grid)


def build_digest_opener(
    host: str,
    user: str,
    password: str,
    scheme: str = "http",
) -> urllib.request.OpenerDirector:
    mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    mgr.add_password(None, f"{scheme}://{host}/", user, password)
    handler = urllib.request.HTTPDigestAuthHandler(mgr)
    return urllib.request.build_opener(handler)


def fetch_camera_jpeg(
    opener: urllib.request.OpenerDirector, host: str, scheme: str = "http"
) -> bytes:
    url = f"{scheme}://{host}/axis-cgi/jpg/image.cgi"
    with opener.open(url, timeout=15) as resp:
        return resp.read()


def slice_and_save_tiles(
    img: Image.Image,
    roi: ROI,
    output_dir: Path,
    split: str,
    label: str,
    prefix: str,
    save_full_frame: bool = False,
) -> list[Path]:
    """Slice an image using the camera's exact ROI grid math and save 224x224 RGB tiles."""
    rgb = img.convert("RGB")
    crops = compute_tile_crops(rgb.width, rgb.height, roi)

    cls_dir = output_dir / split / label
    cls_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if save_full_frame:
        full_dir = output_dir / "raw_frames" / label
        full_dir.mkdir(parents=True, exist_ok=True)
        rgb.save(full_dir / f"{prefix}.jpg", quality=94)

    for crop in crops:
        tile = rgb.crop((crop.x, crop.y, crop.x + crop.w, crop.y + crop.h)).resize(
            (INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.LANCZOS
        )
        out_path = cls_dir / f"{prefix}_r{crop.row}c{crop.col}.jpg"
        tile.save(out_path, quality=94)
        saved.append(out_path)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture AXIS P3278-LV snapshots (or slice local images) into 224x224 tiles."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--host", type=str, help="AXIS P3278-LV hostname or IP address")
    source.add_argument("--input-image", type=Path, help="Local pool image to slice offline")

    parser.add_argument("--scheme", choices=["http", "https"], default="http")
    parser.add_argument("--user", type=str, default="root")
    parser.add_argument("--password", type=str, default="")
    parser.add_argument("--label", choices=list(CLASSES), required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--output-dir", type=Path, default=Path("data/site_pool"))
    parser.add_argument("--roi", type=str, default="10,15,80,70", help="x_pct,y_pct,w_pct,h_pct")
    parser.add_argument("--grid", type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument("--count", type=int, default=10, help="Number of snapshots to capture")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between snapshots")
    parser.add_argument("--save-full-frames", action="store_true")
    args = parser.parse_args()

    roi = parse_roi(args.roi, args.grid)

    if args.input_image is not None:
        with Image.open(args.input_image) as im:
            digest = hashlib.sha256(args.input_image.read_bytes()).hexdigest()[:10]
            paths = slice_and_save_tiles(
                im,
                roi=roi,
                output_dir=args.output_dir,
                split=args.split,
                label=args.label,
                prefix=f"local_{args.input_image.stem}_{digest}",
                save_full_frame=args.save_full_frames,
            )
        print(f"Saved {len(paths)} tile(s) under {args.output_dir / args.split / args.label}")
        return

    opener = build_digest_opener(args.host, args.user, args.password, scheme=args.scheme)
    total_tiles = 0
    for idx in range(args.count):
        jpg = fetch_camera_jpeg(opener, args.host, scheme=args.scheme)
        ts = time.strftime("%Y%m%d_%H%M%S")
        digest = hashlib.sha256(jpg).hexdigest()[:8]
        with Image.open(io.BytesIO(jpg)) as im:
            paths = slice_and_save_tiles(
                im,
                roi=roi,
                output_dir=args.output_dir,
                split=args.split,
                label=args.label,
                prefix=f"cam_{ts}_{idx:03d}_{digest}",
                save_full_frame=args.save_full_frames,
            )
        total_tiles += len(paths)
        print(f"[{idx + 1}/{args.count}] Captured {len(paths)} tiles")
        if idx + 1 < args.count:
            time.sleep(args.interval)

    print(f"Finished: {total_tiles} tiles saved to {args.output_dir / args.split / args.label}")


if __name__ == "__main__":
    main()
