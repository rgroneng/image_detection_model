"""Run quantized .tflite pool surface inference on a local image with ROI grid tiling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from ml.config import CLASSES, ROI, compute_tile_crops

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "clear_water": (30, 175, 240),
    "ice": (255, 195, 45),
    "snow": (235, 65, 65),
}


def parse_roi_arg(raw: str, grid: int) -> ROI:
    parts = [int(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--roi must be 'x_pct,y_pct,w_pct,h_pct', got {raw!r}")
    return ROI(x_pct=parts[0], y_pct=parts[1], w_pct=parts[2], h_pct=parts[3], grid_size=grid)


def evaluate_pool_image(
    tflite_path: Path,
    image_path: Path,
    roi: ROI,
    conf_threshold: float = 0.60,
    min_coverage_pct: int = 15,
    overlay_out: Path | None = None,
) -> dict[str, object]:
    """Run tile-by-tile inference matching the AXIS P3278-LV ACAP pipeline."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_h, in_w = int(in_det["shape"][1]), int(in_det["shape"][2])
    in_dtype = np.dtype(in_det["dtype"])
    in_q = in_det["quantization_parameters"]
    in_scale = float(in_q["scales"][0]) if len(in_q["scales"]) else 1.0 / 127.5
    in_zp = int(in_q["zero_points"][0]) if len(in_q["zero_points"]) else 128

    out_q = out_det["quantization_parameters"]
    out_scale = float(out_q["scales"][0]) if len(out_q["scales"]) else 1.0 / 256.0
    out_zp = int(out_q["zero_points"][0]) if len(out_q["zero_points"]) else 0

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")

    crops = compute_tile_crops(rgb.width, rgb.height, roi)
    tile_results: list[dict[str, object]] = []
    affected_tiles = 0
    best_hazard_conf = 0.0
    ice_tiles = 0
    snow_tiles = 0

    for crop in crops:
        tile = rgb.crop((crop.x, crop.y, crop.x + crop.w, crop.y + crop.h)).resize(
            (in_w, in_h), Image.Resampling.BILINEAR
        )
        raw_u8 = np.asarray(tile, dtype=np.uint8)
        if in_dtype == np.uint8:
            tensor_in = np.expand_dims(raw_u8, axis=0)
        else:
            norm_f = (raw_u8.astype(np.float32) / 127.5) - 1.0
            q_val = np.round(norm_f / in_scale + in_zp)
            tensor_in = np.expand_dims(np.clip(q_val, -128, 127).astype(np.int8), axis=0)

        interpreter.set_tensor(in_det["index"], tensor_in)
        interpreter.invoke()
        raw_out = interpreter.get_tensor(out_det["index"])[0]
        probs = np.clip((raw_out.astype(np.float32) - out_zp) * out_scale, 0.0, 1.0)
        total = float(np.sum(probs))
        if total > 0.0:
            probs = probs / total

        pred_idx = int(np.argmax(probs))
        pred_cls = CLASSES[pred_idx]
        ice_snow_score = float(probs[1] + probs[2])

        if (pred_idx > 0 and float(probs[pred_idx]) >= conf_threshold) or (
            ice_snow_score >= conf_threshold
        ):
            affected_tiles += 1
            best_hazard_conf = max(best_hazard_conf, ice_snow_score)
            if float(probs[2]) >= float(probs[1]):
                snow_tiles += 1
            else:
                ice_tiles += 1

        tile_results.append(
            {
                "row": crop.row,
                "col": crop.col,
                "crop": {"x": crop.x, "y": crop.y, "w": crop.w, "h": crop.h},
                "predicted_class": pred_cls,
                "probabilities": {
                    cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(CLASSES)
                },
            }
        )

    coverage_pct = (100.0 * affected_tiles) / len(crops)
    alert_active = coverage_pct >= float(min_coverage_pct)
    if not alert_active:
        dominant_surface = "clear_water"
    elif snow_tiles > ice_tiles:
        dominant_surface = "snow"
    else:
        dominant_surface = "ice"

    if overlay_out is not None:
        vis = rgb.copy()
        draw = ImageDraw.Draw(vis)
        for t in tile_results:
            c = t["crop"]
            cls_name = str(t["predicted_class"])
            color = CLASS_COLORS[cls_name]
            probs_map = t["probabilities"]
            draw.rectangle(
                [c["x"], c["y"], c["x"] + c["w"] - 1, c["y"] + c["h"] - 1],
                outline=color,
                width=3,
            )
            label = f"{cls_name} ({probs_map[cls_name]:.2f})"
            draw.text((c["x"] + 6, c["y"] + 6), label, fill=color)
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        vis.save(overlay_out)

    return {
        "image": str(image_path),
        "frame_size": [rgb.width, rgb.height],
        "dominant_surface": dominant_surface,
        "snow_or_ice_detected": alert_active,
        "coverage_pct": round(coverage_pct, 2),
        "best_hazard_confidence": round(best_hazard_conf, 4),
        "tiles": tile_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate quantized pool snow/ice .tflite model on a camera image."
    )
    parser.add_argument("--tflite", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--roi", type=str, default="10,15,80,70", help="x_pct,y_pct,w_pct,h_pct")
    parser.add_argument("--grid", type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument("--conf-threshold", type=float, default=0.60)
    parser.add_argument("--min-coverage-pct", type=int, default=15)
    parser.add_argument("--overlay-out", type=Path, default=None)
    args = parser.parse_args()

    roi = parse_roi_arg(args.roi, args.grid)
    summary = evaluate_pool_image(
        tflite_path=args.tflite,
        image_path=args.image,
        roi=roi,
        conf_threshold=args.conf_threshold,
        min_coverage_pct=args.min_coverage_pct,
        overlay_out=args.overlay_out,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
