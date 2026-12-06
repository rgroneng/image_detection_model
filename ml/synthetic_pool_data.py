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

DARK_TANK_WATER_PALETTES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((22, 26, 22), (48, 52, 46)),       # charcoal-olive enclosed tank water
    ((16, 20, 22), (42, 46, 44)),       # deep tank slate
    ((18, 28, 38), (46, 58, 72)),       # dark tank blue-gray (blue baffle ambient)
    ((12, 15, 14), (32, 36, 34)),       # shaded dark enclosed tank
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


def _apply_color_temperature(img: Image.Image, mode: str, rng: random.Random) -> Image.Image:
    if mode == "warm":
        gains = (rng.uniform(1.06, 1.22), rng.uniform(0.96, 1.04), rng.uniform(0.76, 0.90))
    elif mode == "cool":
        gains = (rng.uniform(0.84, 0.94), rng.uniform(0.96, 1.04), rng.uniform(1.06, 1.20))
    else:
        return img
    channels = img.split()
    out_ch = [
        ch.point([_clamp_byte(v * g) for v in range(256)])
        for ch, g in zip(channels, gains, strict=True)
    ]
    return Image.merge("RGB", tuple(out_ch))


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


def _render_tank_water_base(rng: random.Random, full_hard_negatives: bool = True) -> Image.Image:
    """Render enclosed dark tank water with submerged square grating and reflections."""
    w, h = INPUT_WIDTH, INPUT_HEIGHT
    c_dark, c_light = rng.choice(DARK_TANK_WATER_PALETTES)
    field = _wave_field_l(rng, grid=28)
    base = ImageChops.composite(
        Image.new("RGB", (w, h), c_light),
        Image.new("RGB", (w, h), c_dark),
        field,
    )

    # Submerged metallic square grating (~80%)
    if rng.random() < 0.80:
        grid_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(grid_layer)
        step = rng.randint(14, 30)
        ox = rng.randint(0, step - 1)
        oy = rng.randint(0, step - 1)
        bar_c = _lerp_rgb(c_light, (112, 118, 110), rng.uniform(0.22, 0.48))
        alpha = rng.randint(75, 145)
        slope = rng.randint(-5, 5)
        for x in range(ox - 10, w + 10, step):
            gdraw.line([(x, 0), (x + slope, h)], fill=(*bar_c, alpha), width=rng.randint(1, 2))
        for y in range(oy - 10, h + 10, step):
            gdraw.line([(0, y), (w, y + slope // 2)], fill=(*bar_c, alpha), width=rng.randint(1, 2))
        grid_layer = grid_layer.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 1.6)))
        base = Image.alpha_composite(base.convert("RGBA"), grid_layer).convert("RGB")

    if full_hard_negatives:
        # Hard negative: horizontal / slightly angled brushed-aluminum cross-bar (~35%)
        if rng.random() < 0.35:
            bar_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            bdraw = ImageDraw.Draw(bar_layer)
            y0 = rng.randint(25, h - 55)
            bar_h = rng.randint(14, 32)
            dy = rng.randint(-6, 6)
            mid_tone = rng.randint(72, 118)
            bar_rgb = (mid_tone, _clamp_byte(mid_tone * 0.99), _clamp_byte(mid_tone * 0.94))
            bdraw.polygon(
                [(0, y0), (w, y0 + dy), (w, y0 + dy + bar_h), (0, y0 + bar_h)],
                fill=(*bar_rgb, rng.randint(135, 195)),
            )
            hi = _clamp_byte(mid_tone + 26)
            bdraw.line([(0, y0 + 2), (w, y0 + dy + 2)], fill=(hi, hi, hi, 110), width=2)
            bar_layer = bar_layer.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 1.5)))
            base = Image.alpha_composite(base.convert("RGBA"), bar_layer).convert("RGB")

        # Hard negative: soft blue baffle mirror reflection along upper tank edge (~35%)
        if rng.random() < 0.35:
            baffle = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            bdraw = ImageDraw.Draw(baffle)
            y_bot = rng.randint(36, 95)
            blue_ref = (rng.randint(35, 65), rng.randint(72, 108), rng.randint(118, 162))
            bdraw.rectangle((0, 0, w, y_bot), fill=(*blue_ref, rng.randint(85, 145)))
            baffle = baffle.filter(ImageFilter.GaussianBlur(radius=rng.uniform(4.0, 9.0)))
            base = Image.alpha_composite(base.convert("RGBA"), baffle).convert("RGB")

        # Hard negative: soft specular reflection from metal chute or overhead lamp (~35%)
        if rng.random() < 0.35:
            sheen = Image.new("L", (w, h), 0)
            sdraw = ImageDraw.Draw(sheen)
            cx = rng.randint(w // 4, (3 * w) // 4)
            cy = rng.randint(h // 4, (3 * h) // 4)
            rx = rng.randint(35, 95)
            ry = rng.randint(18, 55)
            sdraw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=rng.randint(60, 125))
            sheen = sheen.filter(ImageFilter.GaussianBlur(radius=rng.uniform(6.0, 12.0)))
            lit_patch = ImageEnhance.Brightness(base).enhance(rng.uniform(1.35, 1.85))
            base = Image.composite(lit_patch, base, sheen)

    return base


def generate_clear_water_tile(rng: random.Random) -> Image.Image:
    """Generate a realistic clear water pool tile (~75% enclosed dark tank, ~25% general)."""
    w, h = INPUT_WIDTH, INPUT_HEIGHT

    if rng.random() < 0.75:
        base = _render_tank_water_base(rng, full_hard_negatives=True)
        temp = rng.choices(["warm", "cool", "neutral"], weights=(0.40, 0.35, 0.25), k=1)[0]
        base = _apply_color_temperature(base, temp, rng)
        return _apply_camera_effects(base, rng)

    c_dark, c_light = rng.choice(WATER_PALETTES)
    field = _wave_field_l(rng, grid=32)
    base = ImageChops.composite(
        Image.new("RGB", (w, h), c_light),
        Image.new("RGB", (w, h), c_dark),
        field,
    )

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

    if rng.random() < 0.75:
        caustic_field = _wave_field_l(rng, grid=40)
        caustic_lut = [max(0, min(255, (v - 165) * 3)) for v in range(256)]
        caustic_mask = caustic_field.point(caustic_lut).filter(ImageFilter.GaussianBlur(1.2))
        caustic_rgb = Image.new("RGB", (w, h), _lerp_rgb(c_light, (210, 245, 255), 0.55))
        base = Image.composite(caustic_rgb, base, caustic_mask)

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

    if rng.random() < 0.30:
        shadow_mask = _smooth_noise_l(rng, 4, 4, low=40, high=190)
        shaded = ImageEnhance.Brightness(base).enhance(0.58)
        base = Image.composite(shaded, base, shadow_mask)

    return _apply_camera_effects(base, rng)


def generate_ice_tile(rng: random.Random) -> Image.Image:
    """Generate a frozen pool / crushed-ice / wet-slush tile matching tank & open water."""
    w, h = INPUT_WIDTH, INPUT_HEIGHT
    mode_roll = rng.random()

    # Mode C (~55%): granular wet slush & crushed floating ice chunks over dark tank water
    if mode_roll < 0.55:
        water_bg = _render_tank_water_base(rng, full_hard_negatives=False)
        slush_tone = rng.choice(
            [
                (148, 166, 184),
                (168, 188, 208),
                (188, 208, 224),
                (132, 152, 174),
            ]
        )
        mottle = _smooth_noise_l(rng, 22, 22, low=35, high=245)
        slush_sheet = ImageChops.composite(
            Image.new("RGB", (w, h), _lerp_rgb(slush_tone, (232, 242, 250), 0.55)),
            Image.new("RGB", (w, h), _lerp_rgb(slush_tone, (78, 94, 112), 0.45)),
            mottle,
        )

        # Draw overlapping irregular translucent crushed-ice chunks into coverage mask
        chunk_mask = Image.new("L", (w, h), 0)
        cdraw = ImageDraw.Draw(chunk_mask)
        num_chunks = rng.randint(18, 45)
        for _ in range(num_chunks):
            cx = rng.randint(0, w)
            cy = rng.randint(0, h)
            rad = rng.randint(14, 46)
            sides = rng.randint(5, 8)
            poly = []
            for s in range(sides):
                ang = (s / sides) * math.tau + rng.uniform(-0.25, 0.25)
                r = rad * rng.uniform(0.55, 1.2)
                poly.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
            cdraw.polygon(poly, fill=rng.randint(175, 245))
        chunk_mask = chunk_mask.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.2)))
        base = Image.composite(slush_sheet, water_bg, chunk_mask)

        # Granular crystal facets + glossy wet specular highlights
        crystal_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        kdraw = ImageDraw.Draw(crystal_layer)
        for _ in range(rng.randint(40, 95)):
            px = rng.randint(2, w - 3)
            py = rng.randint(2, h - 3)
            pr = rng.randint(1, 5)
            bright = rng.randint(200, 250)
            kdraw.ellipse(
                (px - pr, py - pr, px + pr, py + pr),
                fill=(bright, _clamp_byte(bright + 4), 255, rng.randint(85, 175)),
            )
        base = Image.alpha_composite(base.convert("RGBA"), crystal_layer).convert("RGB")
        grain = _deterministic_noise_l(rng, (w, h), rng.uniform(22.0, 36.0)).convert("RGB")
        base = ImageChops.blend(base, grain, rng.uniform(0.08, 0.16))

        temp = rng.choices(["cool", "warm", "neutral"], weights=(0.45, 0.30, 0.25), k=1)[0]
        base = _apply_color_temperature(base, temp, rng)
        return _apply_camera_effects(base, rng)

    # Modes A (~25%) & B (~20%): floating floes / continuous fractured sheet
    if rng.random() < 0.70:
        c_dark, c_light = rng.choice(DARK_TANK_WATER_PALETTES)
    else:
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

    floating_mode = mode_roll < 0.80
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
        cdraw.line(pts, fill=(85, 115, 140, rng.randint(110, 185)), width=rng.randint(1, 2))
        shifted = [(px + 1.2, py + 1.2) for px, py in pts]
        cdraw.line(shifted, fill=(235, 246, 255, rng.randint(150, 225)), width=1)

    for _ in range(rng.randint(15, 45)):
        bx = rng.randint(4, w - 4)
        by = rng.randint(4, h - 4)
        br = rng.randint(1, 4)
        cdraw.ellipse(
            (bx - br, by - br, bx + br, by + br),
            fill=(238, 248, 255, rng.randint(110, 210)),
        )

    base = Image.alpha_composite(base.convert("RGBA"), crack_layer).convert("RGB")
    frost_noise = _deterministic_noise_l(rng, (w, h), rng.uniform(14.0, 26.0)).convert("RGB")
    base = ImageChops.blend(base, frost_noise, rng.uniform(0.06, 0.13))
    return _apply_camera_effects(base, rng)


def generate_snow_tile(rng: random.Random) -> Image.Image:
    """Generate a heavy piled snow / shadowed drift / wet-slush tank snow tile."""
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

    heavy_mound_mode = rng.random() < 0.65
    if heavy_mound_mode:
        # Deep billowing snowpack / piled drifts filling tank surface
        hill = _smooth_noise_l(rng, 5, 5, low=60, high=245)
        micro = _smooth_noise_l(rng, 18, 18, low=80, high=235)
        combined = ImageChops.blend(hill, micro, 0.35)
    else:
        drift = _wave_field_l(rng, grid=20)
        fine_drift = _smooth_noise_l(rng, 16, 16, low=70, high=240)
        combined = ImageChops.blend(drift, fine_drift, 0.45)

    base = ImageChops.composite(
        Image.new("RGB", (w, h), snow_lit),
        Image.new("RGB", (w, h), snow_shadow),
        combined,
    )

    # Wet/slushy underside patches (~35% outside heavy pure mounds)
    if not heavy_mound_mode or rng.random() < 0.25:
        slush_mask = _smooth_noise_l(rng, 10, 10, low=0, high=210)
        slush_mask = slush_mask.point(
            [0 if v < 135 else min(215, (v - 135) * 3) for v in range(256)]
        )
        slush_rgb = Image.new("RGB", (w, h), (138, 158, 178))
        base = Image.composite(slush_rgb, base, slush_mask)

    # Optional cast shadow band across tank snow (open hatch wall / overhang)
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

    # Granular snow crystal texture
    sparkle = _deterministic_noise_l(rng, (w, h), rng.uniform(22.0, 42.0)).convert("RGB")
    base = ImageChops.blend(base, sparkle, rng.uniform(0.08, 0.16))

    # Vary lighting across bright sunlit white, cool open-hatch shade, and warm closed-hatch lamp
    temp = rng.choices(["neutral", "cool", "warm"], weights=(0.45, 0.35, 0.20), k=1)[0]
    base = _apply_color_temperature(base, temp, rng)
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
