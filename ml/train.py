"""Train a pool surface classifier (clear_water, ice, snow) and export a static SavedModel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from ml.config import CLASSES, INPUT_CHANNELS, INPUT_HEIGHT, INPUT_WIDTH
from ml.model_arch import build_model

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class StaticBatchServingModule(tf.Module):
    """SavedModel wrapper enforcing static [1, 224, 224, 3] input shape for ARTPEC-9."""

    def __init__(self, model: tf.keras.Model) -> None:
        super().__init__()
        self.model = model

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=[1, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS],
                dtype=tf.float32,
                name="images",
            )
        ]
    )
    def __call__(self, images: tf.Tensor) -> dict[str, tf.Tensor]:
        return {"probabilities": self.model(images, training=False)}


def _augment_and_preprocess(image: tf.Tensor, label: tf.Tensor, training: bool) -> tuple:
    img = tf.cast(image, tf.float32)
    if training:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, max_delta=24.0)
        img = tf.image.random_contrast(img, lower=0.82, upper=1.18)
        img = tf.image.random_saturation(img, lower=0.75, upper=1.25)

        # Randomly convert 15% of frames to grayscale to reinforce OptimizedIR night robustness
        def _to_gray(x: tf.Tensor) -> tf.Tensor:
            g = tf.image.rgb_to_grayscale(x)
            return tf.image.grayscale_to_rgb(g)

        do_gray = tf.random.uniform(()) < 0.15
        img = tf.cond(do_gray, lambda: _to_gray(img), lambda: img)
        img = tf.clip_by_value(img, 0.0, 255.0)

    # Scale [0, 255] -> [-1.0, 1.0]
    img = (img / 127.5) - 1.0
    return img, label


def _load_split(split_dir: Path, batch_size: int, training: bool, seed: int) -> tf.data.Dataset:
    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        class_names=list(CLASSES),
        color_mode="rgb",
        batch_size=batch_size,
        image_size=(INPUT_HEIGHT, INPUT_WIDTH),
        shuffle=training,
        seed=seed,
    )
    ds = ds.map(
        lambda x, y: _augment_and_preprocess(x, y, training=training),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def _collect_calibration_images(train_dir: Path, max_total: int = 180) -> list[str]:
    per_class = max(1, max_total // len(CLASSES))
    selected: list[str] = []
    for cls_name in CLASSES:
        cls_dir = train_dir / cls_name
        if not cls_dir.is_dir():
            continue
        files = [
            str(p)
            for p in sorted(cls_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
        if len(files) > per_class:
            indices = np.linspace(0, len(files) - 1, per_class, dtype=int)
            files = [files[int(i)] for i in indices]
        selected.extend(files)
    return selected


def _compute_balanced_weights(train_dir: Path) -> dict[int, float]:
    labels: list[int] = []
    for idx, cls_name in enumerate(CLASSES):
        cls_dir = train_dir / cls_name
        if not cls_dir.is_dir():
            continue
        count = sum(
            1 for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        labels.extend([idx] * count)

    if not labels:
        raise RuntimeError(f"No training images found under {train_dir}")

    unique = np.unique(labels)
    weights = compute_class_weight("balanced", classes=unique, y=np.array(labels))
    return {int(cls_idx): float(w) for cls_idx, w in zip(unique, weights, strict=True)}


def train(
    data_dir: Path,
    output_dir: Path,
    backbone: str = "mobilenet_v2",
    alpha: float = 1.0,
    weights: str | None = "imagenet",
    epochs: int = 8,
    fine_tune_epochs: int = 4,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    fine_tune_lr: float = 1e-4,
    seed: int = 42,
) -> dict[str, object]:
    tf.keras.utils.set_random_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    train_ds = _load_split(train_dir, batch_size=batch_size, training=True, seed=seed)
    val_ds = _load_split(val_dir, batch_size=batch_size, training=False, seed=seed)
    test_ds = _load_split(test_dir, batch_size=batch_size, training=False, seed=seed)

    class_weights = _compute_balanced_weights(train_dir)
    weight_arg = None if weights == "none" else weights
    model, backbone_model = build_model(
        backbone=backbone,
        num_classes=len(CLASSES),
        alpha=alpha,
        weights=weight_arg,
    )

    if backbone_model is not None:
        backbone_model.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    best_weights_path = output_dir / "best.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    history_stage2 = None
    if backbone_model is not None and fine_tune_epochs > 0:
        backbone_model.trainable = True
        for layer in backbone_model.layers[:-35]:
            layer.trainable = False
        # Keep BatchNorm frozen so activation quantization statistics remain stable
        for layer in backbone_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )
        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=2,
        )

    if best_weights_path.exists():
        model.load_weights(str(best_weights_path))

    # Evaluate FP32 test accuracy and confusion matrix
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch_x, batch_y in test_ds:
        preds = model.predict(batch_x, verbose=0)
        y_true.extend(batch_y.numpy().astype(int).tolist())
        y_pred.extend(np.argmax(preds, axis=1).astype(int).tolist())

    fp32_acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()

    # Export static-batch-1 SavedModel for ARTPEC-9 TFLite quantization
    saved_model_dir = output_dir / "saved_model"
    serving = StaticBatchServingModule(model)
    tf.saved_model.save(
        serving,
        str(saved_model_dir),
        signatures={"serving_default": serving.__call__.get_concrete_function()},
    )

    (output_dir / "labels.txt").write_text("\n".join(CLASSES) + "\n")
    calib_files = _collect_calibration_images(train_dir, max_total=180)
    (output_dir / "calibration_manifest.json").write_text(json.dumps(calib_files, indent=2) + "\n")

    metrics = {
        "backbone": backbone,
        "alpha": alpha,
        "classes": list(CLASSES),
        "fp32_test_accuracy": round(fp32_acc, 4),
        "test_samples": len(y_true),
        "confusion_matrix": cm,
        "classification_report": report,
        "stage1_best_val_accuracy": round(
            float(max(history_stage1.history.get("val_accuracy", [0.0]))), 4
        ),
        "stage2_best_val_accuracy": (
            round(float(max(history_stage2.history.get("val_accuracy", [0.0]))), 4)
            if history_stage2 is not None
            else None
        ),
        "saved_model_dir": str(saved_model_dir),
    }
    (output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train pool snow/ice/water classifier and export SavedModel."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v2", "pool_convnet"],
        default="mobilenet_v2",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metrics = train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        backbone=args.backbone,
        alpha=args.alpha,
        weights=args.weights,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fine_tune_lr=args.fine_tune_lr,
        seed=args.seed,
    )
    print(json.dumps({"fp32_test_accuracy": metrics["fp32_test_accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
