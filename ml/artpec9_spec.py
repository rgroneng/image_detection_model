"""AXIS ARTPEC-9 DLPU compatibility specification and model graph auditor."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ml.config import CLASSES, INPUT_CHANNELS, INPUT_HEIGHT, INPUT_WIDTH

# Operators natively accelerated by the ARTPEC-9 DLPU (`a9-dlpu-tflite`),
# derived from Axis Developer Documentation -> ARTPEC-9 Supported Ops.
ARTPEC9_DLPU_NATIVE_OPS: frozenset[str] = frozenset(
    {
        "ADD",
        "AVERAGE_POOL_2D",
        "CONCATENATION",
        "CONV_2D",
        "DEPTH_TO_SPACE",
        "DEPTHWISE_CONV_2D",
        "FULLY_CONNECTED",
        "LEAKY_RELU",
        "LOGISTIC",
        "MAX_POOL_2D",
        "MEAN",
        "MUL",
        "PAD",
        "QUANTIZE",
        "RELU",
        "RELU6",
        "RESHAPE",
        "RESIZE_BILINEAR",
        "RESIZE_NEAREST_NEIGHBOR",
        "SPLIT",
        "TANH",
        "TRANSPOSE",
        "TRANSPOSE_CONV",
    }
)

# Operators typically executed on CPU at the final output boundary without
# splitting the main DLPU feature-extraction graph.
ARTPEC9_CPU_TAIL_ALLOWED_OPS: frozenset[str] = frozenset(
    {
        "DEQUANTIZE",
        "SOFTMAX",
    }
)

QUANTIZED_DTYPES: frozenset[str] = frozenset({"uint8", "int8"})


def normalize_dtype_name(dtype: Any) -> str:
    """Normalize numpy/TF dtype objects or strings to canonical lowercase names."""
    if hasattr(dtype, "__name__"):
        name = str(dtype.__name__)
    elif hasattr(dtype, "name"):
        name = str(dtype.name)
    else:
        name = str(dtype)
    return name.strip().lower().removeprefix("numpy.").removeprefix("<class '").removesuffix("'>")


def audit_model_spec(
    input_shape: Sequence[int],
    input_dtype: Any,
    output_shape: Sequence[int],
    output_dtype: Any,
    op_names: Sequence[str],
    expected_num_classes: int = len(CLASSES),
) -> dict[str, Any]:
    """Audit a quantized TFLite model signature and op graph for ARTPEC-9 DLPU."""
    errors: list[str] = []
    warnings: list[str] = []

    in_shape = [int(d) for d in input_shape]
    out_shape = [int(d) for d in output_shape]
    in_dtype_str = normalize_dtype_name(input_dtype)
    out_dtype_str = normalize_dtype_name(output_dtype)

    if len(in_shape) != 4:
        errors.append(f"Input tensor must be 4D NHWC, got shape {in_shape}")
    else:
        if in_shape[0] != 1:
            errors.append(
                f"Static batch dimension 1 is required for ARTPEC-9 DLPU, got {in_shape}"
            )
        if in_shape[1] <= 0 or in_shape[2] <= 0:
            errors.append(f"Dynamic H/W dimensions are not supported on DLPU, got {in_shape}")
        else:
            if in_shape[1] % 2 != 0 or in_shape[2] % 2 != 0:
                errors.append(
                    f"Input H/W must be even for libyuv preprocessing, got {in_shape}"
                )
            if (in_shape[1], in_shape[2]) != (INPUT_HEIGHT, INPUT_WIDTH):
                warnings.append(
                    f"Input resolution {in_shape[1]}x{in_shape[2]} differs from default "
                    f"{INPUT_WIDTH}x{INPUT_HEIGHT}"
                )
        if in_shape[3] != INPUT_CHANNELS:
            errors.append(
                f"Input channels must be {INPUT_CHANNELS} (RGB), got {in_shape[3]}"
            )

    if in_dtype_str not in QUANTIZED_DTYPES:
        errors.append(
            f"Input dtype must be uint8 or int8 for ARTPEC-9 DLPU, got {in_dtype_str!r}"
        )

    if len(out_shape) != 2 or out_shape[0] != 1 or out_shape[1] != expected_num_classes:
        errors.append(
            f"Expected output shape [1, {expected_num_classes}], got {out_shape}"
        )

    if out_dtype_str not in QUANTIZED_DTYPES:
        errors.append(
            f"Output dtype must be uint8 or int8 for ARTPEC-9 DLPU, got {out_dtype_str!r}"
        )

    dlpu_ops: list[str] = []
    cpu_fallback_ops: list[str] = []
    unsupported_ops: list[str] = []

    normalized_ops = [str(op).strip().upper() for op in op_names]
    if not normalized_ops:
        errors.append("Model operator list is empty.")

    total_ops = len(normalized_ops)
    for idx, op in enumerate(normalized_ops):
        if op in ARTPEC9_DLPU_NATIVE_OPS:
            dlpu_ops.append(op)
        elif op in ARTPEC9_CPU_TAIL_ALLOWED_OPS:
            cpu_fallback_ops.append(op)
            if idx < total_ops - 2:
                warnings.append(
                    f"Op {op!r} at index {idx}/{total_ops - 1} is outside the graph tail and "
                    "may cause DLPU/CPU graph partitioning."
                )
        else:
            unsupported_ops.append(op)

    if unsupported_ops:
        unique_bad = sorted(set(unsupported_ops))
        errors.append(
            f"Unsupported operator(s) for ARTPEC-9 DLPU: {', '.join(unique_bad)}"
        )

    return {
        "compatible": len(errors) == 0,
        "target_backend": "a9-dlpu-tflite",
        "input_shape": in_shape,
        "input_dtype": in_dtype_str,
        "output_shape": out_shape,
        "output_dtype": out_dtype_str,
        "total_ops": total_ops,
        "dlpu_native_op_count": len(dlpu_ops),
        "cpu_tail_op_count": len(cpu_fallback_ops),
        "unsupported_ops": sorted(set(unsupported_ops)),
        "warnings": warnings,
        "errors": errors,
    }
