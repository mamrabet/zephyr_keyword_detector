#!/usr/bin/env python3
"""Train a compact DS-CNN in TensorFlow/Keras and export a full-INT8 TFLite model.

Outputs:
    ml/artifacts/kws_tf_fp32.keras  - Best validation checkpoint (FP32)
    ml/artifacts/kws_tf_int8.tflite - Full-integer INT8 model for TFLite Micro
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from features import (
    DIRECTORY_ML_ARTIFACTS,
    JSON_PATH,
    PARENT_ML_FOLDER,
    build_hann_window,
    build_mel_filterbank,
    extract_log_mel,
)


def load_dataset_split(
    split_dir: Path,
    classes: list[str],
    config: dict,
    mel_fb: np.ndarray,
    window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Load all WAV clips in a split directory and compute NHWC Log-Mel spectrograms."""
    specs: list[np.ndarray] = []
    labels: list[int] = []
    for idx, cls in enumerate(classes):
        cls_dir = split_dir / cls
        for file in sorted(cls_dir.glob("*.wav")):
            audio, _ = sf.read(file, dtype="int16")
            log_mel = extract_log_mel(audio, config, mel_fb, window)
            # Keras Conv2D expects NHWC format: add trailing channel axis -> (61, 32, 1).
            specs.append(log_mel[..., np.newaxis])
            labels.append(idx)

    # Stack once after all classes are collected -> X: (N, 61, 32, 1), Y: (N,).
    X = np.stack(specs, axis=0).astype(np.float32)
    Y = np.array(labels, dtype=np.int32)
    return X, Y


def ds_block(
    x: tf.Tensor,
    pointwise_filters: int,
    strides: int = 1,
    name_prefix: str = "ds",
) -> tf.Tensor:
    """Depthwise Separable Conv block: Depthwise 3x3 -> BN -> ReLU -> Pointwise 1x1 -> BN -> ReLU."""
    # Spatial filtering per channel; use_bias=False because BatchNorm supplies its own shift (folded at export).
    x = layers.DepthwiseConv2D(
        kernel_size=(3, 3),
        strides=strides,
        padding="same",
        use_bias=False,
        name=f"{name_prefix}_dw",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_dw_bn")(x)
    x = layers.ReLU(name=f"{name_prefix}_dw_relu")(x)

    # 1x1 pointwise convolution mixes information across channels at a fraction of standard Conv2D cost.
    x = layers.Conv2D(
        filters=pointwise_filters,
        kernel_size=(1, 1),
        strides=1,
        padding="same",
        use_bias=False,
        name=f"{name_prefix}_pw",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_pw_bn")(x)
    x = layers.ReLU(name=f"{name_prefix}_pw_relu")(x)
    return x


def build_ds_cnn(
    input_shape: tuple[int, int, int] = (61, 32, 1),
    num_classes: int = 6,
) -> tf.keras.Model:
    """Build a compact MCU-friendly DS-CNN (~20k params, 100% CMSIS-NN / NPU ops)."""
    inputs = layers.Input(shape=input_shape, name="input")

    # Initial Conv with strides=2 shrinks (61, 32, 1) -> (31, 16, 16), cutting peak RAM 4x.
    x = layers.Conv2D(
        filters=16,
        kernel_size=(3, 3),
        strides=2,
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(inputs)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    # DS-Block 1: (31, 16, 16) -> (31, 16, 32)
    x = ds_block(x, pointwise_filters=32, strides=1, name_prefix="ds1")

    # DS-Block 2: (31, 16, 32) -> (16, 8, 64) — second downsample widens receptive field to full word.
    x = ds_block(x, pointwise_filters=64, strides=2, name_prefix="ds2")

    # DS-Block 3: (16, 8, 64) -> (16, 8, 64)
    x = ds_block(x, pointwise_filters=64, strides=1, name_prefix="ds3")

    # GlobalAveragePooling replaces Flatten to stay shift-invariant and avoid ~50k Dense weights.
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.25, name="dropout")(x)  # Stripped automatically at TFLite export.
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return Model(inputs=inputs, outputs=outputs, name="mcu_ds_cnn")


def export_int8_tflite(
    model: tf.keras.Model, x_train: np.ndarray, out_path: Path
) -> int:
    """Quantize a trained Keras model to full-integer INT8 TFLite and save to disk."""
    # 1. Sample 150 random spectrograms across ALL 6 classes for activation range calibration.
    rng = np.random.default_rng(42)
    indices = rng.choice(len(x_train), size=min(150, len(x_train)), replace=False)

    def representative_dataset():
        for idx in indices:
            # Must yield a 1-element list with batch_size=1: shape (1, 61, 32, 1).
            yield [x_train[idx : idx + 1].astype(np.float32)]

    # 2. Configure TFLiteConverter for strict full-integer INT8 quantization.
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    # 3. Folds BatchNorm into Conv, calibrates scales/zero_points, serializes FlatBuffer bytes.
    tflite_bytes = converter.convert()

    # 4. Save binary .tflite file and return its size in bytes.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    return len(tflite_bytes)


def main() -> int:
    """Load dataset splits, train the Keras DS-CNN, evaluate FP32, and export INT8 TFLite."""
    tf.keras.utils.set_random_seed(42)
    with open(JSON_PATH, mode="r", encoding="utf-8") as json_file:
        config = json.load(json_file)

    classes = config["classes"]
    fft_size = config["dsp"]["fft_size"]
    num_mel_bins = config["dsp"]["num_mel_bins"]
    f_min_hz = config["dsp"]["f_min_hz"]
    f_max_hz = config["dsp"]["f_max_hz"]
    sample_rate_hz = config["audio"]["sample_rate_hz"]
    window = build_hann_window(fft_size)
    mel_fb = build_mel_filterbank(
        sample_rate_hz,
        fft_size,
        num_mel_bins,
        f_min_hz,
        f_max_hz,
    )

    processed_root = PARENT_ML_FOLDER / "data" / "processed"
    X_train, Y_train = load_dataset_split(processed_root / "train", classes, config, mel_fb, window)
    X_val, Y_val = load_dataset_split(processed_root / "val", classes, config, mel_fb, window)
    X_test, Y_test = load_dataset_split(processed_root / "test", classes, config, mel_fb, window)
    print(f"Loaded splits: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    model = build_ds_cnn(
        input_shape=(config["dsp"]["num_frames"], num_mel_bins, 1),
        num_classes=len(classes),
    )
    model.summary()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    DIRECTORY_ML_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=12,
        min_delta=1e-4,
        restore_best_weights=True,
        verbose=1,
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-5,
        verbose=1,
    )
    checkpoint = ModelCheckpoint(
        filepath=str(DIRECTORY_ML_ARTIFACTS / "kws_tf_fp32.keras"),
        monitor="val_loss",
        save_best_only=True,
    )

    # Lightweight SpecAugment on training data only (never enters exported TFLite graph).
    def spec_augment(spec: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        # Random frequency mask (up to 4 Mel bins) + random time mask (up to 6 frames).
        f_width = tf.random.uniform([], 0, 5, dtype=tf.int32)
        f0 = tf.random.uniform([], 0, num_mel_bins - f_width, dtype=tf.int32)
        f_mask = tf.concat(
            [
                tf.ones((1, f0, 1)),
                tf.zeros((1, f_width, 1)),
                tf.ones((1, num_mel_bins - f0 - f_width, 1)),
            ],
            axis=1,
        )
        t_len = config["dsp"]["num_frames"]
        t_width = tf.random.uniform([], 0, 7, dtype=tf.int32)
        t0 = tf.random.uniform([], 0, t_len - t_width, dtype=tf.int32)
        t_mask = tf.concat(
            [
                tf.ones((t0, 1, 1)),
                tf.zeros((t_width, 1, 1)),
                tf.ones((t_len - t0 - t_width, 1, 1)),
            ],
            axis=0,
        )
        mean_val = tf.reduce_mean(spec)
        mask = f_mask * t_mask
        aug_spec = spec * mask + mean_val * (1.0 - mask)
        return aug_spec, label

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, Y_train))
        .shuffle(len(X_train), seed=42)
        .map(spec_augment, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(32)
        .prefetch(tf.data.AUTOTUNE)
    )

    model.fit(
        train_ds,
        validation_data=(X_val, Y_val),
        epochs=60,
        callbacks=[early_stop, reduce_lr, checkpoint],
    )

    test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=0)
    print(f"\nFP32 Test Loss: {test_loss:.4f} | FP32 Test Accuracy: {test_acc * 100:.2f}%")

    tflite_path = DIRECTORY_ML_ARTIFACTS / "kws_tf_int8.tflite"
    size_bytes = export_int8_tflite(model, X_train, tflite_path)
    print(f"Exported INT8 TFLite model: {tflite_path} ({size_bytes / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
