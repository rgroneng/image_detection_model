"""Extract, isolate, and augment real enclosed water-tank reference photo tiles.

Reads `dataset/reference_photos/annotations.json`, extracts strictly disjoint
train/val/test crops per surface class, applies tank-specific lighting domain
normalization (warm closed-hatch tungsten vs. cool open-hatch daylight vs. AXIS
OptimizedIR monochrome), and synthesizes real-background partial-ice and
heavy-snow composites strictly from train-split source regions.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

from ml.config import CLASSES, INPUT_HEIGHT, INPUT_WIDTH


@dataclass(frozen=True)
class RegionSpec:
    """Annotated pixel region within a reference photo."""

    photo_filename: str
    split: str
    label: str
    x_pct: float
    y_pct: float
    w_pct: float
    h_pct: float


def _clamp_byte(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _scale_channel(channel: Image.Image, gain: float) -> Image.Image:
    lut = [_clamp_byte(v * gain) for v in range(256)]
    return channel.point(lut)


def _deterministic_noise_l(
    rng: random.Random,
    size: tuple[int, int],
    spread: float,
) -> Image.Image:
    w, h = size
    raw = rng.randbytes(w * h)
    scale = max(0.05, min(1.0, spread / 64.0))
    lut = [_clamp_byte(128.0 + (b - 128) * scale) for b in range(256)]
    return Image.frombytes("L", (w, h), raw).point(lut)


def _smooth_mask_l(
    rng: random.Random,
    grid_w: int,
    grid_h: int,
    target_coverage: float,
    blur_radius: float,
) -> Image.Image:
    """Create a smooth organic mask approximating `target_coverage` fraction of 255."""
    raw = bytes(rng.randint(0, 255) for _ in range(grid_w * grid_h))
    base = Image.frombytes("L", (grid_w, grid_h), raw).resize(
        (INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.BICUBIC
    )
    base = ImageOps.autocontrast(base)
    cutoff = int(round((1.0 - max(0.15, min(0.90, target_coverage))) * 255.0))
    steep = 3.2
    lut = [_clamp_byte((v - cutoff) * steep + 128.0) for v in range(256)]
    return base.point(lut).filter(ImageFilter.GaussianBlur(radius=blur_radius))


def _load_photos(reference_dir: Path, annotations: dict[str, Any]) -> tuple[
    dict[str, Image.Image],
    dict[str, dict[str, list[RegionSpec]]],
]:
    photos: dict[str, Image.Image] = {}
    regions_by_split_cls: dict[str, dict[str, list[RegionSpec]]] = {
        split: {cls_name: [] for cls_name in CLASSES}
        for split in ("train", "val", "test")
    }

    for entry in annotations.get("photos", []):
        fn = str(entry["filename"])
        photo_path = reference_dir / fn
        with Image.open(photo_path) as raw_im:
            photos[fn] = ImageOps.exif_transpose(raw_im).convert("RGB")

        for reg in entry.get("regions", []):
            split = str(reg["split"])
            label = str(reg["label"])
            if split not in regions_by_split_cls:
                raise ValueError(f"Unknown split {split!r} in {fn}")
            if label not in CLASSES:
                raise ValueError(f"Unknown class {label!r} in {fn}")
            regions_by_split_cls[split][label].append(
                RegionSpec(
                    photo_filename=fn,
                    split=split,
                    label=label,
                    x_pct=float(reg["x_pct"]),
                    y_pct=float(reg["y_pct"]),
                    w_pct=float(reg["w_pct"]),
                    h_pct=float(reg["h_pct"]),
                )
            )
    return photos, regions_by_split_cls


def _extract_random_crop(
    photos: dict[str, Image.Image],
    region: RegionSpec,
    rng: random.Random,
) -> Image.Image:
    """Extract a multi-scale square crop strictly within `region` and resize to 224x224."""
    img = photos[region.photo_filename]
    w, h = img.size

    x0 = max(0, min(w - 2, int(round(w * region.x_pct / 100.0))))
    y0 = max(0, min(h - 2, int(round(h * region.y_pct / 100.0))))
    x1 = max(x0 + 2, min(w, int(round(w * (region.x_pct + region.w_pct) / 100.0))))
    y1 = max(y0 + 2, min(h, int(round(h * (region.y_pct + region.h_pct) / 100.0))))

    rw = x1 - x0
    rh = y1 - y0
    min_dim = min(rw, rh)
    min_crop = min(96, min_dim)
    frac = rng.uniform(0.55, 1.0)
    crop_side = max(min_crop, min(min_dim, int(round(min_dim * frac))))

    max_dx = max(0, rw - crop_side)
    max_dy = max(0, rh - crop_side)
    cx = x0 + (rng.randint(0, max_dx) if max_dx > 0 else 0)
    cy = y0 + (rng.randint(0, max_dy) if max_dy > 0 else 0)

    tile = img.crop((cx, cy, cx + crop_side, cy + crop_side))
    if rng.random() < 0.5:
        tile = ImageOps.mirror(tile)
    return tile.resize((INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.LANCZOS)


def _apply_lighting_variant(
    img: Image.Image,
    mode: str,
    rng: random.Random,
) -> Image.Image:
    """Apply camera/lighting domain transforms for lighting-invariant tank classification."""
    out = img
    if mode == "natural":
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.88, 1.14))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.90, 1.14))
        return out

    if mode == "cool_daylight":
        r, g, b = out.split()
        out = Image.merge(
            "RGB",
            (
                _scale_channel(r, rng.uniform(0.82, 0.92)),
                _scale_channel(g, rng.uniform(0.95, 1.03)),
                _scale_channel(b, rng.uniform(1.08, 1.24)),
            ),
        )
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.90, 1.12))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.92, 1.12))
        return out

    if mode == "warm_indoor":
        r, g, b = out.split()
        out = Image.merge(
            "RGB",
            (
                _scale_channel(r, rng.uniform(1.10, 1.25)),
                _scale_channel(g, rng.uniform(0.96, 1.06)),
                _scale_channel(b, rng.uniform(0.72, 0.88)),
            ),
        )
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.88, 1.12))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.92, 1.12))
        return out

    if mode == "bright_sunlit":
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(1.22, 1.60))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(1.04, 1.22))
        return out

    if mode == "optimized_ir":
        gray = out.convert("L")
        gray = ImageEnhance.Brightness(gray).enhance(rng.uniform(0.85, 1.15))
        gray = ImageEnhance.Contrast(gray).enhance(rng.uniform(0.92, 1.18))
        noise = _deterministic_noise_l(rng, gray.size, rng.uniform(10.0, 20.0))
        gray = ImageChops.blend(gray, noise, rng.uniform(0.08, 0.16))
        return gray.convert("RGB")

    raise ValueError(f"Unsupported lighting mode: {mode!r}")


def _make_partial_ice_composite(
    water_tile: Image.Image,
    ice_tile: Image.Image,
    rng: random.Random,
) -> Image.Image:
    """Composite real slush/ice chunks onto real dark tank water with unified lighting."""
    coverage = rng.uniform(0.35, 0.85)
    grid = rng.randint(6, 12)
    mask = _smooth_mask_l(
        rng, grid, grid, target_coverage=coverage, blur_radius=rng.uniform(2.0, 5.0)
    )
    composed = Image.composite(ice_tile, water_tile, mask)
    mode = rng.choice(["natural", "cool_daylight", "warm_indoor", "optimized_ir"])
    return _apply_lighting_variant(composed, mode, rng)


def _make_heavy_snow_composite(
    snow_a: Image.Image,
    snow_b: Image.Image,
    rng: random.Random,
) -> Image.Image:
    """Simulate deeper/broader snow accumulation by blending real snow crops and drift shade."""
    if rng.random() < 0.5:
        snow_b = ImageOps.flip(snow_b)
    if rng.random() < 0.5:
        snow_b = snow_b.rotate(rng.choice([90, 180, 270]))

    mask_grid = rng.randint(5, 9)
    mask = _smooth_mask_l(
        rng, mask_grid, mask_grid, target_coverage=0.52, blur_radius=4.0
    )
    blended = Image.composite(snow_a, snow_b, mask)

    # Subtle snowdrift shadow hollow + sunlit crest modulation
    drift = _smooth_mask_l(rng, 4, 4, target_coverage=0.58, blur_radius=8.0)
    lit = ImageEnhance.Brightness(blended).enhance(rng.uniform(1.08, 1.28))
    shaded = ImageEnhance.Brightness(blended).enhance(rng.uniform(0.84, 0.96))
    mounded = Image.composite(lit, shaded, drift)

    sparkle = _deterministic_noise_l(rng, mounded.size, rng.uniform(12.0, 24.0)).convert("RGB")
    mounded = ImageChops.blend(mounded, sparkle, rng.uniform(0.04, 0.09))

    mode = rng.choice(["bright_sunlit", "cool_daylight", "warm_indoor", "optimized_ir"])
    return _apply_lighting_variant(mounded, mode, rng)


def _pick_region(regions: list[RegionSpec], rng: random.Random) -> RegionSpec:
    # Weight slightly by region area so larger annotated surfaces contribute proportionally
    areas = [max(1.0, r.w_pct * r.h_pct) for r in regions]
    return rng.choices(regions, weights=areas, k=1)[0]


def prepare_reference_dataset(
    reference_dir: Path,
    output_dir: Path,
    train_per_class: int = 120,
    val_per_class: int = 18,
    test_per_class: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic 224x224 reference tiles + composites into train/val/test."""
    annotations_path = reference_dir / "annotations.json"
    annotations = json.loads(annotations_path.read_text())
    photos, regions_by_split_cls = _load_photos(reference_dir, annotations)

    rng = random.Random(seed)
    counts: dict[str, dict[str, int]] = {
        s: {c: 0 for c in CLASSES} for s in ("train", "val", "test")
    }

    train_water_regions = regions_by_split_cls["train"]["clear_water"]
    train_ice_regions = regions_by_split_cls["train"]["ice"]
    train_snow_regions = regions_by_split_cls["train"]["snow"]

    # --- Train split ---
    train_modes_water = ("natural", "cool_daylight", "warm_indoor", "optimized_ir")
    cls_dir = output_dir / "train" / "clear_water"
    cls_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(train_per_class):
        reg = _pick_region(train_water_regions, rng)
        crop = _extract_random_crop(photos, reg, rng)
        mode = rng.choices(train_modes_water, weights=(0.30, 0.30, 0.25, 0.15), k=1)[0]
        tile = _apply_lighting_variant(crop, mode, rng)
        tile.save(cls_dir / f"ref_clear_water_{idx:05d}.jpg", quality=92)
        counts["train"]["clear_water"] += 1

    train_ice_dir = output_dir / "train" / "ice"
    train_ice_dir.mkdir(parents=True, exist_ok=True)
    ice_real_count = round(train_per_class * 0.55)
    ice_modes = ("natural", "cool_daylight", "warm_indoor", "bright_sunlit", "optimized_ir")
    for idx in range(train_per_class):
        if idx < ice_real_count or not train_water_regions:
            reg = _pick_region(train_ice_regions, rng)
            crop = _extract_random_crop(photos, reg, rng)
            mode = rng.choices(ice_modes, weights=(0.28, 0.22, 0.22, 0.12, 0.16), k=1)[0]
            tile = _apply_lighting_variant(crop, mode, rng)
            out_name = f"ref_ice_{idx:05d}.jpg"
        else:
            w_reg = _pick_region(train_water_regions, rng)
            i_reg = _pick_region(train_ice_regions, rng)
            w_crop = _extract_random_crop(photos, w_reg, rng)
            i_crop = _extract_random_crop(photos, i_reg, rng)
            tile = _make_partial_ice_composite(w_crop, i_crop, rng)
            out_name = f"ref_ice_comp_{idx:05d}.jpg"
        tile.save(train_ice_dir / out_name, quality=92)
        counts["train"]["ice"] += 1

    train_snow_dir = output_dir / "train" / "snow"
    train_snow_dir.mkdir(parents=True, exist_ok=True)
    snow_real_count = round(train_per_class * 0.42)
    snow_modes = ("natural", "cool_daylight", "warm_indoor", "bright_sunlit", "optimized_ir")
    for idx in range(train_per_class):
        if idx < snow_real_count:
            reg = _pick_region(train_snow_regions, rng)
            crop = _extract_random_crop(photos, reg, rng)
            mode = rng.choices(snow_modes, weights=(0.24, 0.20, 0.20, 0.22, 0.14), k=1)[0]
            tile = _apply_lighting_variant(crop, mode, rng)
            out_name = f"ref_snow_{idx:05d}.jpg"
        else:
            reg_a = _pick_region(train_snow_regions, rng)
            reg_b = _pick_region(train_snow_regions, rng)
            crop_a = _extract_random_crop(photos, reg_a, rng)
            crop_b = _extract_random_crop(photos, reg_b, rng)
            tile = _make_heavy_snow_composite(crop_a, crop_b, rng)
            out_name = f"ref_snow_comp_{idx:05d}.jpg"
        tile.save(train_snow_dir / out_name, quality=92)
        counts["train"]["snow"] += 1

    # --- Val & Test splits (strictly real disjoint crops, zero cross-split composites) ---
    eval_specs = (("val", val_per_class), ("test", test_per_class))
    for split_name, target_count in eval_specs:
        for cls_name in CLASSES:
            regs = regions_by_split_cls[split_name][cls_name]
            if not regs or target_count <= 0:
                continue
            cls_split_dir = output_dir / split_name / cls_name
            cls_split_dir.mkdir(parents=True, exist_ok=True)
            cross_mode = "cool_daylight" if cls_name == "clear_water" else "warm_indoor"
            eval_modes = ("natural", cross_mode, "optimized_ir")
            for idx in range(target_count):
                reg = _pick_region(regs, rng)
                crop = _extract_random_crop(photos, reg, rng)
                mode = eval_modes[idx % len(eval_modes)]
                tile = _apply_lighting_variant(crop, mode, rng)
                tile.save(cls_split_dir / f"ref_{cls_name}_{idx:05d}.jpg", quality=92)
                counts[split_name][cls_name] += 1

    manifest = {
        "reference_dir": str(reference_dir),
        "classes": list(CLASSES),
        "input_size": [INPUT_WIDTH, INPUT_HEIGHT],
        "seed": seed,
        "splits": counts,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "reference_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract and augment annotated water-tank reference photos into 224x224 tiles."
    )
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-class", type=int, default=120)
    parser.add_argument("--val-per-class", type=int, default=18)
    parser.add_argument("--test-per-class", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = prepare_reference_dataset(
        reference_dir=args.reference_dir,
        output_dir=args.output_dir,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
