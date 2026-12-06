"""Convert SavedModel to INT8/UINT8 quantized .tflite for AXIS P3278-LV ARTPEC-9 DLPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from ml.config import (
    CLASSES,
    DEFAULT_QUANT_DTYPE,
    DEFAULT_QUANT_METHOD,
    INPUT_CHANNELS,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    LAROD_DEVICE_ARTPEC9,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _gather_image_paths(calibration_source: Path, max_samples: int = 180) -> list[Path]:
    if calibration_source.is_file() and calibration_source.suffix == ".json":
        paths = [Path(p) for p in json.loads(calibration_source.read_text())]
        return [p for p in paths if p.is_file()][:max_samples]

    paths = [
        p
        for p in sorted(calibration_source.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    if len(paths) > max_samples:
        indices = np.linspace(0, len(paths) - 1, max_samples, dtype=int)
        paths = [paths[int(i)] for i in indices]
    return paths


def _representative_dataset_generator(
    image_paths: list[Path],
) -> Iterable[list[np.ndarray]]:
    # Include exact [-1.0, 1.0] bounds so uint8 [0..255] never clips on dark IR or bright snow
    yield [np.full((1, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS), -1.0, dtype=np.float32)]
    yield [np.full((1, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS), 1.0, dtype=np.float32)]

    for path in image_paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB").resize(
                (INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.BILINEAR
            )
            arr = (np.asarray(rgb, dtype=np.float32) / 127.5) - 1.0
            yield [np.expand_dims(arr, axis=0)]


def convert_to_artpec9_tflite(
    saved_model_dir: Path,
    calibration_source: Path,
    output_tflite: Path,
    quant_method: str = DEFAULT_QUANT_METHOD,
    quant_dtype: str = DEFAULT_QUANT_DTYPE,
    max_calib_samples: int = 180,
) -> dict[str, object]:
    """Quantize SavedModel to full-integer .tflite compatible with a9-dlpu-tflite."""
    image_paths = _gather_image_paths(calibration_source, max_samples=max_calib_samples)
    if not image_paths:
        raise RuntimeError(f"No calibration images found at {calibration_source}")

    loaded = tf.saved_model.load(str(saved_model_dir))
    sig_key = "serving_default" if "serving_default" in loaded.signatures else "serve"
    sig = loaded.signatures[sig_key]
    in_spec = sig.structured_input_signature[1]
    first_tensor_spec = next(iter(in_spec.values()))
    if first_tensor_spec.shape[0] == 1:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    else:

        @tf.function(
            input_signature=[
                tf.TensorSpec(
                    shape=[1, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS],
                    dtype=tf.float32,
                    name="images",
                )
            ]
        )
        def static_serve(images: tf.Tensor) -> tf.Tensor:
            return loaded.serve(images)

        converter = tf.lite.TFLiteConverter.from_concrete_functions(
            [static_serve.get_concrete_function()], loaded
        )

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _representative_dataset_generator(image_paths)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

    if quant_dtype == "uint8":
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
    elif quant_dtype == "int8":
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    else:
        raise ValueError(f"Unsupported quant_dtype {quant_dtype!r}; use 'uint8' or 'int8'")

    if quant_method == "per_tensor":
        converter._experimental_disable_per_channel = True
    elif quant_method != "per_channel":
        raise ValueError(
            f"Unsupported quant_method {quant_method!r}; use 'per_channel' or 'per_tensor'"
        )

    tflite_bytes = converter.convert()
    output_tflite.parent.mkdir(parents=True, exist_ok=True)
    output_tflite.write_bytes(tflite_bytes)

    # Inspect finalized tensor quantization parameters
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_q = in_det["quantization_parameters"]
    out_q = out_det["quantization_parameters"]

    out_scale = float(out_q["scales"][0]) if len(out_q["scales"]) else 1.0 / 256.0
    out_zp = int(out_q["zero_points"][0]) if len(out_q["zero_points"]) else 0
    in_scale = float(in_q["scales"][0]) if len(in_q["scales"]) else 1.0 / 127.5
    in_zp = int(in_q["zero_points"][0]) if len(in_q["zero_points"]) else 128

    sha256 = hashlib.sha256(tflite_bytes).hexdigest()
    metadata = {
        "target_backend": LAROD_DEVICE_ARTPEC9,
        "quant_method": quant_method,
        "quant_dtype": quant_dtype,
        "calibration_images": len(image_paths),
        "classes": list(CLASSES),
        "tflite_path": str(output_tflite),
        "tflite_size_bytes": len(tflite_bytes),
        "tflite_sha256": sha256,
        "input": {
            "shape": [int(x) for x in in_det["shape"]],
            "dtype": str(np.dtype(in_det["dtype"]).name),
            "scale": in_scale,
            "zero_point": in_zp,
        },
        "output": {
            "shape": [int(x) for x in out_det["shape"]],
            "dtype": str(np.dtype(out_det["dtype"]).name),
            "scale": out_scale,
            "zero_point": out_zp,
        },
    }

    meta_json_path = output_tflite.parent / "model_metadata.json"
    meta_json_path.write_text(json.dumps(metadata, indent=2) + "\n")

    is_int8 = 1 if quant_dtype == "int8" else 0
    meta_txt_path = output_tflite.parent / "model_meta.txt"
    meta_txt_path.write_text(
        "\n".join(
            [
                f"scale={out_scale:.10g}",
                f"zero_point={out_zp}",
                f"is_int8={is_int8}",
                f"input_width={int(in_det['shape'][2])}",
                f"input_height={int(in_det['shape'][1])}",
                f"num_classes={int(out_det['shape'][1])}",
                "",
            ]
        )
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize SavedModel to ARTPEC-9 DLPU .tflite format."
    )
    parser.add_argument("--saved-model-dir", type=Path, required=True)
    parser.add_argument(
        "--calibration-source",
        type=Path,
        required=True,
        help="Path to calibration_manifest.json or calibration image directory.",
    )
    parser.add_argument("--output-tflite", type=Path, required=True)
    parser.add_argument(
        "--quant-method",
        choices=["per_channel", "per_tensor"],
        default=DEFAULT_QUANT_METHOD,
    )
    parser.add_argument(
        "--quant-dtype",
        choices=["uint8", "int8"],
        default=DEFAULT_QUANT_DTYPE,
    )
    parser.add_argument("--max-calib-samples", type=int, default=180)
    args = parser.parse_args()

    meta = convert_to_artpec9_tflite(
        saved_model_dir=args.saved_model_dir,
        calibration_source=args.calibration_source,
        output_tflite=args.output_tflite,
        quant_method=args.quant_method,
        quant_dtype=args.quant_dtype,
        max_calib_samples=args.max_calib_samples,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
