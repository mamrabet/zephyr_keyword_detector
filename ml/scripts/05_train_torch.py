#!/usr/bin/env python3
"""Train a compact DS-CNN in PyTorch and export a full-INT8 TFLite model via ONNX.

Outputs:
    ml/artifacts/kws_torch_fp32.pt     - Best validation checkpoint (FP32)
    ml/artifacts/kws_torch.onnx        - Intermediate ONNX graph (NCHW)
    ml/artifacts/kws_torch_int8.tflite - Full-integer INT8 model for TFLite Micro
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import onnx2tf
import soundfile as sf
import tensorflow as tf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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
    """Load all WAV clips in a split directory and compute NCHW Log-Mel spectrograms."""
    specs: list[np.ndarray] = []
    labels: list[int] = []
    for idx, cls in enumerate(classes):
        cls_dir = split_dir / cls
        for file in sorted(cls_dir.glob("*.wav")):
            audio, _ = sf.read(file, dtype="int16")
            log_mel = extract_log_mel(audio, config, mel_fb, window)
            # PyTorch Conv2d expects NCHW format: add leading channel axis -> (1, 61, 32).
            specs.append(log_mel[np.newaxis, ...])
            labels.append(idx)

    X = np.stack(specs, axis=0).astype(np.float32)
    # CrossEntropyLoss requires int64 (torch.long) class indices.
    Y = np.array(labels, dtype=np.int64)
    return X, Y


class DSBlock(nn.Module):
    """Depthwise Separable Conv block: Depthwise 3x3 -> BN -> ReLU -> Pointwise 1x1 -> BN -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        # groups=in_ch makes Conv2d depthwise (one 3x3 spatial filter per channel).
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        # 1x1 pointwise convolution mixes features across channels cheaply.
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class DSCNN(nn.Module):
    """Compact MCU-friendly DS-CNN matching the Keras architecture (~5.7k params)."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # stride=2 immediately shrinks (1, 61, 32) -> (16, 31, 16) to cut peak RAM 4x.
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DSBlock(16, 32, stride=1),
            DSBlock(32, 32, stride=2),
            DSBlock(32, 64, stride=1),
        )
        # Returns raw logits (no Softmax) because nn.CrossEntropyLoss applies LogSoftmax internally.
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module
) -> tuple[float, float]:
    """Compute average loss and classification accuracy without tracking gradients."""
    model.eval()
    device = next(model.parameters()).device

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size

            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += batch_size

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0

    return avg_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    patience: int = 8,
) -> nn.Module:
    """Train with Adam + early stopping and restore the best validation weights."""
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(epochs):
        # 1. Set model to training mode
        model.train()

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            # 2. Clear gradients
            optimizer.zero_grad()

            # 3. Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 4. Backward pass
            loss.backward()

            # 5. Update weights
            optimizer.step()

        # Validation phase (uses the evaluate function defined earlier)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        # Early stopping & checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping triggered after {epoch + 1} epochs. Best Val Loss: {best_val_loss:.4f}"
                )
                break

    # Restore best model weights before returning
    model.load_state_dict(best_weights)
    return model


def export_torch_to_int8_tflite(
    model: nn.Module,
    x_train_nchw: np.ndarray,
    onnx_path: str | Path,
    saved_model_dir: str | Path,
    tflite_path: str | Path,
) -> int:
    """Export PyTorch model via ONNX -> NHWC SavedModel -> full-INT8 TFLite."""
    onnx_path = Path(onnx_path)
    saved_model_dir = Path(saved_model_dir)
    tflite_path = Path(tflite_path)

    # Ensure parent directories exist
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Clone to CPU so original training model/device stays untouched, then append Softmax
    base_model = copy.deepcopy(model).cpu().eval()
    export_model = nn.Sequential(base_model, nn.Softmax(dim=1)).eval()

    # 2. Export PyTorch model to ONNX
    dummy_input = torch.randn(1, 1, x_train_nchw.shape[2], x_train_nchw.shape[3])
    torch.onnx.export(
        export_model,
        dummy_input,
        str(onnx_path),
        opset_version=13,
        input_names=["input"],
        output_names=["output"],
    )

    # 3. Convert ONNX -> TensorFlow SavedModel (handles NCHW -> NHWC layout automatically)
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(saved_model_dir),
        non_verbose=True,
    )

    # 4. Prepare 150-sample NHWC calibration dataset
    x_train_nhwc = np.transpose(x_train_nchw, (0, 2, 3, 1)).astype(np.float32)
    rng = np.random.default_rng(42)
    indices = rng.choice(
        len(x_train_nhwc), size=min(150, len(x_train_nhwc)), replace=False
    )

    def representative_dataset():
        for idx in indices:
            yield [x_train_nhwc[idx : idx + 1]]

    # 5. Convert SavedModel -> Full Integer (INT8) TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    # 6. Write to disk and return byte size
    tflite_path.write_bytes(tflite_model)
    return len(tflite_model)


def main() -> int:
    """Load dataset splits, train PyTorch DS-CNN, evaluate FP32, and export INT8 TFLite."""
    # 1. Reproducibility & device selection
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    x_train, y_train = load_dataset_split(
        processed_root / "train", classes, config, mel_fb, window
    )
    x_val, y_val = load_dataset_split(
        processed_root / "val", classes, config, mel_fb, window
    )
    x_test, y_test = load_dataset_split(
        processed_root / "test", classes, config, mel_fb, window
    )

    train_ds = TensorDataset(
        torch.from_numpy(x_train).float(), torch.from_numpy(y_train).long()
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_val).float(), torch.from_numpy(y_val).long()
    )
    test_ds = TensorDataset(
        torch.from_numpy(x_test).float(), torch.from_numpy(y_test).long()
    )

    # 3. Build DataLoaders (shuffle=True for train only)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # 4. Initialize model on target device & report parameter count
    model = DSCNN(num_classes=len(classes)).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameter count: {param_count:,}")

    # 5. Train with early stopping (restores best validation weights)
    model = train_model(model, train_loader, val_loader, epochs=40, patience=8)

    # 6. Save best FP32 checkpoint
    artifacts_dir = DIRECTORY_ML_ARTIFACTS
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = artifacts_dir / "kws_torch_fp32.pt"
    torch.save(model.state_dict(), fp32_path)
    print(f"Saved FP32 weights to {fp32_path}")

    # 7. Evaluate FP32 test accuracy
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(
        f"FP32 Test Loss: {test_loss:.4f} | FP32 Test Accuracy: {test_acc * 100:.2f}%"
    )

    # 8. Export INT8 TFLite model and print size in KB
    onnx_path = artifacts_dir / "kws_torch.onnx"
    saved_model_dir = artifacts_dir / "kws_tf_saved_model"
    tflite_path = artifacts_dir / "kws_torch_int8.tflite"

    tflite_bytes = export_torch_to_int8_tflite(
        model=model,
        x_train_nchw=x_train,
        onnx_path=onnx_path,
        saved_model_dir=saved_model_dir,
        tflite_path=tflite_path,
    )
    print(f"Exported INT8 TFLite model to {tflite_path} ({tflite_bytes / 1024:.2f} KB)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
