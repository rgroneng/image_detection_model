"""Shared constants, class labels, and ROI grid tiling geometry."""

from __future__ import annotations

from dataclasses import dataclass

CLASSES: tuple[str, ...] = ("clear_water", "ice", "snow")
CLASS_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}

INPUT_HEIGHT: int = 224
INPUT_WIDTH: int = 224
INPUT_CHANNELS: int = 3
INPUT_SHAPE: tuple[int, int, int, int] = (1, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS)

LAROD_DEVICE_ARTPEC9: str = "a9-dlpu-tflite"
LAROD_DEVICE_CPU: str = "cpu-tflite"
DEFAULT_QUANT_METHOD: str = "per_channel"
DEFAULT_QUANT_DTYPE: str = "uint8"

MAX_GRID_SIZE: int = 4
MIN_CROP_SIZE: int = 16


@dataclass(frozen=True)
class ROI:
    """Normalized pool region-of-interest configuration in percentages [0..100]."""

    x_pct: int = 10
    y_pct: int = 15
    w_pct: int = 80
    h_pct: int = 70
    grid_size: int = 2

    def clamped(self) -> ROI:
        x = max(0, min(95, int(self.x_pct)))
        y = max(0, min(95, int(self.y_pct)))
        w = max(5, min(100 - x, int(self.w_pct)))
        h = max(5, min(100 - y, int(self.h_pct)))
        g = max(1, min(MAX_GRID_SIZE, int(self.grid_size)))
        return ROI(x_pct=x, y_pct=y, w_pct=w, h_pct=h, grid_size=g)


@dataclass(frozen=True)
class CropRect:
    """Pixel crop rectangle aligned to even dimensions for libyuv NV12 preprocessing."""

    x: int
    y: int
    w: int
    h: int
    row: int
    col: int


def compute_tile_crops(frame_w: int, frame_h: int, roi: ROI) -> list[CropRect]:
    """Compute even-aligned tile crop rectangles inside the pool ROI.

    Mirrors `pool_compute_tile_crops` in `acap/app/pool_logic.c` identically so
    offline Python evaluation/collection crops the exact same pixels as the camera.
    """
    if frame_w < MIN_CROP_SIZE or frame_h < MIN_CROP_SIZE:
        raise ValueError(
            f"Frame dimensions {frame_w}x{frame_h} must be >= {MIN_CROP_SIZE}x{MIN_CROP_SIZE}"
        )

    c = roi.clamped()
    roi_x = (frame_w * c.x_pct) // 100
    roi_y = (frame_h * c.y_pct) // 100
    roi_w = (frame_w * c.w_pct) // 100
    roi_h = (frame_h * c.h_pct) // 100

    if roi_x > frame_w - MIN_CROP_SIZE:
        roi_x = frame_w - MIN_CROP_SIZE
    if roi_y > frame_h - MIN_CROP_SIZE:
        roi_y = frame_h - MIN_CROP_SIZE

    roi_w = max(MIN_CROP_SIZE, min(roi_w, frame_w - roi_x))
    roi_h = max(MIN_CROP_SIZE, min(roi_h, frame_h - roi_y))

    roi_x &= ~1
    roi_y &= ~1
    roi_w = max(MIN_CROP_SIZE, roi_w & ~1)
    roi_h = max(MIN_CROP_SIZE, roi_h & ~1)

    if roi_x + roi_w > frame_w:
        roi_w = (frame_w - roi_x) & ~1
    if roi_y + roi_h > frame_h:
        roi_h = (frame_h - roi_y) & ~1

    crops: list[CropRect] = []
    grid = c.grid_size
    for row in range(grid):
        for col in range(grid):
            x0 = roi_x + (roi_w * col) // grid
            x1 = roi_x + (roi_w * (col + 1)) // grid
            y0 = roi_y + (roi_h * row) // grid
            y1 = roi_y + (roi_h * (row + 1)) // grid

            x = x0 & ~1
            y = y0 & ~1
            w = max(MIN_CROP_SIZE, (x1 - x) & ~1)
            h = max(MIN_CROP_SIZE, (y1 - y) & ~1)

            if x + w > frame_w:
                x = max(0, (frame_w - w) & ~1)
                if x + w > frame_w:
                    w = (frame_w - x) & ~1
            if y + h > frame_h:
                y = max(0, (frame_h - h) & ~1)
                if y + h > frame_h:
                    h = (frame_h - y) & ~1

            crops.append(CropRect(x=x, y=y, w=w, h=h, row=row, col=col))
    return crops
