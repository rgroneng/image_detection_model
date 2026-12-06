"""Fast, deterministic synthetic pool surface generator (clear_water, ice, snow).

Uses only Python stdlib + Pillow so datasets can be generated and tested
without TensorFlow or NumPy installed. Includes hard-negative sun-glare
sparkles on water, floating ice floes, snow shadows, and AXIS OptimizedIR
monochrome night-mode samples.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

from ml.config import CLASSES, INPUT_HEIGHT, INPUT_WIDTH

WATER_PALETTES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((18, 128, 178), (38, 172, 214)),   # bright cyan resort pool
    ((14, 72, 138), (28, 108, 182)),    # deep cobalt pool
    ((22, 92, 98), (44, 134, 132)),     # greenish/teal winterized water
    ((24, 40, 62), (46, 68, 94)),       # dark slate / evening pool
    ((48, 86, 118), (78, 118, 148)),    # overcast gray-blue water
)


def _clamp_byte(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _lerp_rgb(
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        _clamp_byte(c0[0] + (c1[0] - c0[0]) * t),
        _clamp_byte(c0[1] + (c1[1] - c0[1]) * t),
        _clamp_byte(c0[2] + (c1[2] - c0[2]) * t),
    )


def _smooth_noise_l(
    rng: random.Random,
    grid_w: int,
    grid_h: int,
    out_w: int = INPUT_WIDTH,
    out_h: int = INPUT_HEIGHT,
    low: int = 0,
    high: int = 255,
) -> Image.Image:
    raw = bytes(rng.randint(low, high) for _ in range(grid_w * grid_h))
    base = Image.frombytes("L", (grid_w, grid_h), raw)
    return base.resize((out_w, out_h), Image.Resampling.BICUBIC)


def _wave_field_l(
    rng: random.Random,
    grid: int = 36,
    out_w: int = INPUT_WIDTH,
    out_h: int = INPUT_HEIGHT,
) -> Image.Image:
    fx1 = rng.uniform(1.2, 4.0)
    fy1 = rng.uniform(1.2, 4.0)
    fx2 = rng.uniform(2.0, 6.5)
    fy2 = rng.uniform(2.0, 6.5)
    p1 = rng.uniform(0.0, math.tau)
    p2 = rng.uniform(0.0, math.tau)
    pixels = bytearray(grid * grid)
    idx = 0
    for gy in range(grid):
        ny = gy / grid * math.tau
        for gx in range(grid):
            nx = gx / grid * math.tau
            v = 0.5 + 0.25 * math.sin(nx * fx1 + ny * fy1 + p1)
            v += 0.20 * math.cos(nx * fx2 - ny * fy2 + p2)
            v += rng.uniform(-0.08, 0.08)
            pixels[idx] = _clamp_byte(v * 255.0)
            idx += 1
    return Image.frombytes("L", (grid, grid), bytes(pixels)).resize(
        (out_w, out_h), Image.Resampling.BICUBIC
    )


def _deterministic_noise_l(
    rng: random.Random,
    size: tuple[int, int],
    spread: float,
) -> Image.Image:
    w, h = size
    # Map uniform [0..255] randbytes to centered noise around 128 via Pillow C LUT
    raw = rng.randbytes(w * h)
    scale = max(0.05, min(1.0, spread / 64.0))
    lut = [_clamp_byte(128.0 + (b - 128) * scale) for b in range(256)]
    return Image.frombytes("L", (w, h), raw).point(lut)


def _apply_camera_effects(
    img: Image.Image,
    rng: random.Random,
    ir_prob: float = 0.18,
) -> Image.Image:
    # Subtle global brightness / contrast shift
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.82, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.88, 1.18))

    # Simulate AXIS P3278-LV OptimizedIR monochrome night vision
    if rng.random() < ir_prob:
        gray = img.convert("L")
        noise = _deterministic_noise_l(rng, img.size, rng.uniform(10.0, 22.0))
        gray = ImageChops.blend(gray, noise, rng.uniform(0.08, 0.16))
        img = gray.convert("RGB")
    else:
        # Subtle RGB camera sensor grain
        noise_rgb = Image.merge(
            "RGB",
            [
                _deterministic_noise_l(rng, img.size, rng.uniform(6.0, 14.0)),
                _deterministic_noise_l(rng, img.size, rng.uniform(6.0, 14.0)),
                _deterministic_noise_l(rng, img.size, rng.uniform(6.0, 14.0)),
            ],
        )
        img = ImageChops.blend(img, noise_rgb, rng.uniform(0.03, 0.07))

    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
    return img


def generate_clear_water_tile(rng: random.Random) -> Image.Image:
    """Generate a realistic clear water pool tile (with optional caustics & glare)."""
    c_dark, c_light = rng.choice(WATER_PALETTES)
    w, h = INPUT_WIDTH, INPUT_HEIGHT

    field = _wave_field_l(rng, grid=32)
    # Map grayscale wave field onto two-tone water palette
    base = ImageChops.composite(
        Image.new("RGB", (w, h), c_light),
        Image.new("RGB", (w, h), c_dark),
        field,
    )

    # Optional underwater ceramic tile grid lines
    if rng.random() < 0.65:
        tile_layer = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(tile_layer)
        step = rng.randint(24, 44)
        ox = rng.randint(0, step - 1)
        oy = rng.randint(0, step - 1)
        grout = _lerp_rgb(c_dark, (22, 42, 66), 0.5)
        for x in range(ox, w, step):
            pts = [(x + rng.randint(-2, 2), y) for y in range(0, h + 16, 28)]
            draw.line(pts, fill=grout, width=rng.randint(1, 2))
        for y in range(oy, h, step):
            pts = [(x, y + rng.randint(-2, 2)) for x in range(0, w + 16, 28)]
            draw.line(pts, fill=grout, width=rng.randint(1, 2))
        tile_layer = tile_layer.filter(ImageFilter.GaussianBlur(radius=0.8))
        base = ImageChops.blend(base, ImageChops.lighter(base, tile_layer), 0.35)

    # Underwater caustics (bright wavy light filaments)
    if rng.random() < 0.75:
        caustic_field = _wave_field_l(rng, grid=40)
        caustic_lut = [max(0, min(255, (v - 165) * 3)) for v in range(256)]
        caustic_mask = caustic_field.point(caustic_lut).filter(ImageFilter.GaussianBlur(1.2))
        caustic_rgb = Image.new("RGB", (w, h), _lerp_rgb(c_light, (210, 245, 255), 0.55))
        base = Image.composite(caustic_rgb, base, caustic_mask)

    # Hard negative: bright sun-glare streaks & sparkles on open water
    if rng.random() < 0.35:
        glare = Image.new("L", (w, h), 0)
        gdraw = ImageDraw.Draw(glare)
        for _ in range(rng.randint(6, 20)):
            cx = rng.randint(8, w - 8)
            cy = rng.randint(8, h - 8)
            rx = rng.randint(3, 18)
            ry = rng.randint(1, 5)
            gdraw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=rng.randint(140, 245))
        glare = glare.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.8)))
        white = Image.new("RGB", (w, h), (250, 252, 255))
        base = Image.composite(white, base, glare)

    # Optional cast shadow across corner of pool
    if rng.random() < 0.30:
        shadow_mask = _smooth_noise_l(rng, 4, 4, low=40, high=190)
        shaded = ImageEnhance.Brightness(base).enhance(0.58)
        base = Image.composite(shaded, base, shadow_mask)

    return _apply_camera_effects(base, rng)


def generate_ice_tile(rng: random.Random) -> Image.Image:
    """Generate a realistic frozen pool / ice surface tile (cracks, bubbles, floes)."""
    w, h = INPUT_WIDTH, INPUT_HEIGHT
    c_dark, c_light = rng.choice(WATER_PALETTES)
    under_water = _lerp_rgb(c_dark, (30, 52, 74), 0.55)
    milky_ice = rng.choice(
        [
            (185, 212, 232),
            (168, 198, 220),
            (204, 222, 236),
            (152, 178, 198),
        ]
    )

    # Mode A: floating ice floes / slush chunks over dark water (~35%)
    # Mode B: continuous ice sheet with fractures and trapped bubbles (~65%)
    floating_mode = rng.random() < 0.35
    if floating_mode:
        water_bg = ImageChops.composite(
            Image.new("RGB", (w, h), _lerp_rgb(c_light, (45, 80, 105), 0.4)),
            Image.new("RGB", (w, h), under_water),
            _wave_field_l(rng, grid=28),
        )
        ice_sheet = ImageChops.composite(
            Image.new("RGB", (w, h), _lerp_rgb(milky_ice, (238, 246, 252), 0.45)),
            Image.new("RGB", (w, h), milky_ice),
            _smooth_noise_l(rng, 18, 18, low=60, high=230),
        )
        floe_mask = Image.new("L", (w, h), 0)
        fdraw = ImageDraw.Draw(floe_mask)
        for _ in range(rng.randint(3, 8)):
            cx = rng.randint(15, w - 15)
            cy = rng.randint(15, h - 15)
            sides = rng.randint(5, 9)
            rad = rng.randint(24, 64)
            poly = []
            for s in range(sides):
                ang = (s / sides) * math.tau + rng.uniform(-0.2, 0.2)
                r = rad * rng.uniform(0.65, 1.25)
                poly.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
            fdraw.polygon(poly, fill=rng.randint(195, 250))
        floe_mask = floe_mask.filter(ImageFilter.GaussianBlur(radius=1.4))
        base = Image.composite(ice_sheet, water_bg, floe_mask)
    else:
        frost_field = _smooth_noise_l(rng, 14, 14, low=55, high=245)
        base = ImageChops.composite(
            Image.new("RGB", (w, h), _lerp_rgb(milky_ice, (236, 245, 252), 0.35)),
            Image.new("RGB", (w, h), _lerp_rgb(under_water, milky_ice, 0.55)),
            frost_field,
        )

    # Branching fracture / crack lines (characteristic of pool ice)
    crack_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(crack_layer)
    num_cracks = rng.randint(5, 13)
    for _ in range(num_cracks):
        x = float(rng.randint(-10, w + 10))
        y = float(rng.randint(-10, h + 10))
        angle = rng.uniform(0, math.tau)
        pts = [(x, y)]
        for _step in range(rng.randint(5, 11)):
            angle += rng.uniform(-0.65, 0.65)
            seg_len = rng.uniform(14.0, 34.0)
            x += math.cos(angle) * seg_len
            y += math.sin(angle) * seg_len
            pts.append((x, y))
        # Dark fracture shadow + bright ice edge
        cdraw.line(pts, fill=(85, 115, 140, rng.randint(110, 185)), width=rng.randint(1, 2))
        shifted = [(px + 1.2, py + 1.2) for px, py in pts]
        cdraw.line(shifted, fill=(235, 246, 255, rng.randint(150, 225)), width=1)

    # Trapped air bubbles under/inside the ice
    for _ in range(rng.randint(15, 45)):
        bx = rng.randint(4, w - 4)
        by = rng.randint(4, h - 4)
        br = rng.randint(1, 4)
        cdraw.ellipse(
            (bx - br, by - br, bx + br, by + br),
            fill=(238, 248, 255, rng.randint(110, 210)),
        )

    base = Image.alpha_composite(base.convert("RGBA"), crack_layer).convert("RGB")

    # Fine crystalline surface roughness
    frost_noise = _deterministic_noise_l(rng, (w, h), rng.uniform(14.0, 26.0)).convert("RGB")
    base = ImageChops.blend(base, frost_noise, rng.uniform(0.06, 0.13))
    return _apply_camera_effects(base, rng)


def generate_snow_tile(rng: random.Random) -> Image.Image:
    """Generate a realistic snow / wet-slush blanket tile with drifts & shadows."""
    w, h = INPUT_WIDTH, INPUT_HEIGHT
    snow_lit = rng.choice(
        [
            (244, 248, 253),
            (236, 242, 249),
            (226, 234, 244),
        ]
    )
    snow_shadow = rng.choice(
        [
            (172, 192, 218),
            (184, 198, 216),
            (156, 174, 196),
        ]
    )

    drift = _wave_field_l(rng, grid=20)
    fine_drift = _smooth_noise_l(rng, 16, 16, low=70, high=240)
    combined = ImageChops.blend(drift, fine_drift, 0.45)

    base = ImageChops.composite(
        Image.new("RGB", (w, h), snow_lit),
        Image.new("RGB", (w, h), snow_shadow),
        combined,
    )

    # ~30% wet snow / heavy slush patches on frozen pool
    if rng.random() < 0.30:
        slush_mask = _smooth_noise_l(rng, 10, 10, low=0, high=210)
        slush_mask = slush_mask.point(
            [0 if v < 130 else min(220, (v - 130) * 3) for v in range(256)]
        )
        slush_rgb = Image.new("RGB", (w, h), (138, 158, 178))
        base = Image.composite(slush_rgb, base, slush_mask)

    # Optional cast shadow band across snow (fence/tree/roof)
    if rng.random() < 0.45:
        sh = Image.new("L", (w, h), 0)
        sdraw = ImageDraw.Draw(sh)
        y0 = rng.randint(-20, h // 2)
        y1 = y0 + rng.randint(45, 110)
        sdraw.polygon(
            [(0, y0), (w, y0 + rng.randint(-40, 40)), (w, y1 + rng.randint(-40, 40)), (0, y1)],
            fill=rng.randint(110, 185),
        )
        sh = sh.filter(ImageFilter.GaussianBlur(radius=rng.uniform(4.0, 10.0)))
        shaded_snow = Image.new("RGB", (w, h), _lerp_rgb(snow_shadow, (125, 146, 176), 0.45))
        base = Image.composite(shaded_snow, base, sh)

    # Powder crystal sparkle / granular surface
    sparkle = _deterministic_noise_l(rng, (w, h), rng.uniform(22.0, 42.0)).convert("RGB")
    base = ImageChops.blend(base, sparkle, rng.uniform(0.08, 0.16))
    return _apply_camera_effects(base, rng)


GENERATORS = {
    "clear_water": generate_clear_water_tile,
    "ice": generate_ice_tile,
    "snow": generate_snow_tile,
}


def generate_dataset(
    output_dir: Path,
    per_class: int = 300,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> dict[str, object]:
    """Generate a balanced train/val/test dataset of pool surface tiles."""
    if per_class < 3:
        raise ValueError("per_class must be at least 3 so train, val, and test can be populated")
    if val_split <= 0 or test_split <= 0 or (val_split + test_split) >= 0.8:
        raise ValueError("val_split and test_split must be positive and sum to < 0.8")

    rng = random.Random(seed)
    val_count = max(1, int(round(per_class * val_split)))
    test_count = max(1, int(round(per_class * test_split)))
    train_count = per_class - val_count - test_count
    if train_count < 1:
        raise ValueError("per_class too small for requested val/test splits")

    split_counts = {"train": train_count, "val": val_count, "test": test_count}
    summary: dict[str, dict[str, int]] = {s: {} for s in split_counts}

    for cls_name in CLASSES:
        gen_fn = GENERATORS[cls_name]
        for split_name, count in split_counts.items():
            cls_dir = output_dir / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                img = gen_fn(rng)
                img.save(cls_dir / f"synth_{cls_name}_{idx:05d}.jpg", quality=92)
            summary[split_name][cls_name] = count

    manifest = {
        "classes": list(CLASSES),
        "input_size": [INPUT_WIDTH, INPUT_HEIGHT],
        "per_class": per_class,
        "seed": seed,
        "splits": summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic 224x224 pool clear_water/ice/snow dataset."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = generate_dataset(
        output_dir=args.output_dir,
        per_class=args.per_class,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
