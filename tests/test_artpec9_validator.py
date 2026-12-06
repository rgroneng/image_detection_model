"""Unit tests for ml/artpec9_spec.py."""

from __future__ import annotations

from ml.artpec9_spec import audit_model_spec


def test_audit_valid_mobilenetv2_artpec9() -> None:
    ops = [
        "QUANTIZE",
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "ADD",
        "AVERAGE_POOL_2D",
        "CONV_2D",
        "RESHAPE",
        "SOFTMAX",
        "QUANTIZE",
    ]
    report = audit_model_spec(
        input_shape=[1, 224, 224, 3],
        input_dtype="uint8",
        output_shape=[1, 3],
        output_dtype="uint8",
        op_names=ops,
    )
    assert report["compatible"] is True
    assert report["errors"] == []
    assert report["warnings"] == []
    assert report["unsupported_ops"] == []


def test_audit_rejects_dynamic_batch_float32_and_unsupported_ops() -> None:
    report = audit_model_spec(
        input_shape=[-1, 225, 224, 3],
        input_dtype="float32",
        output_shape=[1, 2],
        output_dtype="float32",
        op_names=["CONV_2D", "SOFTMAX", "GATHER_ND", "RESHAPE"],
    )
    assert report["compatible"] is False
    assert len(report["errors"]) >= 5
    assert "GATHER_ND" in report["unsupported_ops"]
    assert len(report["warnings"]) >= 1
