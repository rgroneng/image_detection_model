"""Validate a quantized .tflite model against ARTPEC-9 DLPU rules and test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from ml.artpec9_spec import audit_model_spec
from ml.config import CLASSES

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_tflite_model(
    tflite_path: Path,
    test_dir: Path,
    min_accuracy: float = 0.85,
    report_path: Path | None = None,
) -> dict[str, object]:
    """Audit ARTPEC-9 DLPU compatibility and evaluate quantized accuracy on test/."""
    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_preserve_all_tensors=False,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )
    interpreter.allocate_tensors()

    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    ops = [op["op_name"] for op in interpreter._get_ops_details()]

    spec_audit = audit_model_spec(
        input_shape=in_det["shape"],
        input_dtype=np.dtype(in_det["dtype"]).name,
        output_shape=out_det["shape"],
        output_dtype=np.dtype(out_det["dtype"]).name,
        op_names=ops,
    )

    in_h, in_w = int(in_det["shape"][1]), int(in_det["shape"][2])
    in_dtype = np.dtype(in_det["dtype"])
    in_q = in_det["quantization_parameters"]
    in_scale = float(in_q["scales"][0]) if len(in_q["scales"]) else 1.0 / 127.5
    in_zp = int(in_q["zero_points"][0]) if len(in_q["zero_points"]) else 128

    out_q = out_det["quantization_parameters"]
    out_scale = float(out_q["scales"][0]) if len(out_q["scales"]) else 1.0 / 256.0
    out_zp = int(out_q["zero_points"][0]) if len(out_q["zero_points"]) else 0

    y_true: list[int] = []
    y_pred: list[int] = []

    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = test_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            with Image.open(img_path) as img:
                rgb = img.convert("RGB").resize((in_w, in_h), Image.Resampling.BILINEAR)
                raw_u8 = np.asarray(rgb, dtype=np.uint8)

            if in_dtype == np.uint8:
                tensor_in = np.expand_dims(raw_u8, axis=0)
            else:
                norm_f = (raw_u8.astype(np.float32) / 127.5) - 1.0
                q_val = np.round(norm_f / in_scale + in_zp)
                tensor_in = np.expand_dims(np.clip(q_val, -128, 127).astype(np.int8), axis=0)

            interpreter.set_tensor(in_det["index"], tensor_in)
            interpreter.invoke()
            raw_out = interpreter.get_tensor(out_det["index"])[0]
            probs = (raw_out.astype(np.float32) - out_zp) * out_scale
            y_true.append(cls_idx)
            y_pred.append(int(np.argmax(probs)))

    if not y_true:
        raise RuntimeError(f"No test images found under {test_dir}")

    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    accuracy = float(np.mean(y_t == y_p))

    # Binary hazard check: snow or ice (classes 1, 2) vs clear water (class 0)
    hazard_true = y_t > 0
    hazard_pred = y_p > 0
    tp = int(np.sum(hazard_true & hazard_pred))
    fn = int(np.sum(hazard_true & ~hazard_pred))
    tn = int(np.sum(~hazard_true & ~hazard_pred))
    fp = int(np.sum(~hazard_true & hazard_pred))
    hazard_sensitivity = tp / max(1, tp + fn)
    water_specificity = tn / max(1, tn + fp)

    cls_report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()

    result = {
        "tflite_path": str(tflite_path),
        "artpec9_spec_audit": spec_audit,
        "test_samples": len(y_true),
        "int8_accuracy": round(accuracy, 4),
        "min_accuracy_threshold": min_accuracy,
        "snow_or_ice_sensitivity": round(hazard_sensitivity, 4),
        "clear_water_specificity": round(water_specificity, 4),
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "passed": bool(spec_audit["compatible"] and accuracy >= min_accuracy),
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit .tflite for ARTPEC-9 DLPU and evaluate quantized test accuracy."
    )
    parser.add_argument("--tflite", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    result = validate_tflite_model(
        tflite_path=args.tflite,
        test_dir=args.test_dir,
        min_accuracy=args.min_accuracy,
        report_path=args.report,
    )
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
