"""Fetch real Creative Commons / public domain photos via Wikimedia Commons API.

Downloads real photos of swimming pool water, ice on pools/water, and snow on
pools/ice, extracts clean 224x224 training tiles, deduplicates by SHA256, and
assigns splits deterministically by source photo hash so tiles from the same
photo never leak across train/val/test.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from ml.config import CLASSES, INPUT_HEIGHT, INPUT_WIDTH

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "AxisPoolSnowIceDetector/1.0 (https://github.com/rgroneng/image_detection_model)"

CLASS_QUERIES: dict[str, tuple[str, ...]] = {
    "clear_water": (
        "dark water surface ripples",
        "still dark water reflection",
        "swimming pool water ripples",
        "water surface dark reflection",
    ),
    "ice": (
        "brash ice water",
        "slush ice on water",
        "floating ice water surface",
        "ice on pond water cracks",
        "thin ice water surface",
    ),
    "snow": (
        "snow pile winter",
        "fresh snow surface texture",
        "wet snow slush",
        "snow drifts winter",
    ),
}

ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}


def _http_get_bytes(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, params: dict[str, str], timeout: int = 20) -> dict[str, Any]:
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    raw = _http_get_bytes(full_url, timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def _strip_html(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw).strip()


def _split_for_digest(sha256_hex: str) -> str:
    bucket = int(sha256_hex[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def _extract_tiles(img: Image.Image, max_tiles: int = 3) -> list[Image.Image]:
    """Extract center + non-overlapping corner 224x224 crops from an image."""
    w, h = img.size
    if w < INPUT_WIDTH or h < INPUT_HEIGHT:
        return []

    # Resize down large photos slightly so each tile covers a representative surface patch
    max_side = 768
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        new_w = max(INPUT_WIDTH, int(round(w * scale)))
        new_h = max(INPUT_HEIGHT, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        w, h = img.size

    cx = (w - INPUT_WIDTH) // 2
    cy = (h - INPUT_HEIGHT) // 2
    candidates = [
        (cx, cy),
        (0, 0),
        (w - INPUT_WIDTH, h - INPUT_HEIGHT),
    ]
    tiles: list[Image.Image] = []
    seen_coords: set[tuple[int, int]] = set()
    for x, y in candidates:
        if (x, y) in seen_coords:
            continue
        seen_coords.add((x, y))
        tiles.append(img.crop((x, y, x + INPUT_WIDTH, y + INPUT_HEIGHT)))
        if len(tiles) >= max_tiles:
            break
    return tiles


def fetch_public_images(
    output_dir: Path,
    max_per_class: int = 30,
    tiles_per_photo: int = 3,
    best_effort: bool = True,
) -> dict[str, Any]:
    """Download CC/PD images from Wikimedia Commons and save 224x224 surface tiles."""
    attributions: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    counts: dict[str, dict[str, int]] = {
        s: {c: 0 for c in CLASSES} for s in ("train", "val", "test")
    }

    for cls_name in CLASSES:
        photos_saved = 0
        for query in CLASS_QUERIES[cls_name]:
            if photos_saved >= max_per_class:
                break
            try:
                data = _http_get_json(
                    COMMONS_API,
                    {
                        "action": "query",
                        "format": "json",
                        "generator": "search",
                        "gsrnamespace": "6",
                        "gsrsearch": query,
                        "gsrlimit": "20",
                        "prop": "imageinfo",
                        "iiprop": "url|size|mime|extmetadata",
                        "iiurlwidth": "640",
                    },
                )
            except Exception as exc:
                if not best_effort:
                    raise
                print(f"[warn] Wikimedia search failed for {query!r}: {exc}")
                continue

            pages = (data.get("query") or {}).get("pages") or {}
            for page in pages.values():
                if photos_saved >= max_per_class:
                    break
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                if info.get("mime") not in ALLOWED_MIME:
                    continue
                img_url = info.get("thumburl") or info.get("url")
                if not img_url:
                    continue
                try:
                    raw = _http_get_bytes(img_url)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest in seen_hashes:
                        continue
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb = im.convert("RGB")
                        tiles = _extract_tiles(rgb, max_tiles=tiles_per_photo)
                except Exception as exc:
                    if not best_effort:
                        raise
                    print(f"[warn] Skipping {img_url}: {exc}")
                    continue

                if not tiles:
                    continue

                seen_hashes.add(digest)
                split = _split_for_digest(digest)
                cls_dir = output_dir / split / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                for idx, tile in enumerate(tiles):
                    out_file = cls_dir / f"wiki_{cls_name}_{digest[:12]}_{idx}.jpg"
                    tile.save(out_file, quality=92)
                    counts[split][cls_name] += 1

                meta = info.get("extmetadata") or {}
                attributions.append(
                    {
                        "class": cls_name,
                        "split": split,
                        "title": page.get("title", ""),
                        "url": info.get("descriptionurl") or img_url,
                        "license": _strip_html(
                            (meta.get("LicenseShortName") or {}).get("value", "unknown")
                        ),
                        "artist": _strip_html((meta.get("Artist") or {}).get("value", "unknown")),
                        "sha256": digest,
                        "tiles_extracted": len(tiles),
                    }
                )
                photos_saved += 1
                time.sleep(0.15)

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "counts": counts,
        "photos_downloaded": len(attributions),
        "attributions": attributions,
    }
    (output_dir / "attributions.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Wikimedia Commons pool/water/ice/snow photos into 224x224 splits."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-per-class", type=int, default=30)
    parser.add_argument("--tiles-per-photo", type=int, default=3)
    parser.add_argument("--best-effort", action="store_true")
    args = parser.parse_args()

    report = fetch_public_images(
        output_dir=args.output_dir,
        max_per_class=args.max_per_class,
        tiles_per_photo=args.tiles_per_photo,
        best_effort=args.best_effort,
    )
    print(
        json.dumps(
            {"photos_downloaded": report["photos_downloaded"], "counts": report["counts"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
