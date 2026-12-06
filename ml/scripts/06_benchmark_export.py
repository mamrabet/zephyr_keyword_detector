#!/usr/bin/env python3
"""Benchmark INT8 TFLite models (TF/Keras vs. PyTorch) and generate C headers for Zephyr.

Job A — Evaluates both full-integer INT8 .tflite models on the held-out test split
        (overall accuracy, macro-F1, confusion matrices, and Flash footprint).
Job B — Auto-generates C headers in ml/artifacts/c_headers/ directly from config.json,
        the Mel filterbank, a real test clip, and both .tflite binaries so Python and
        C firmware stay 100% synchronized.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from features import (
    DIRECTORY_ML_ARTIFACTS,
    JSON_PATH,
    PARENT_ML_FOLDER,
    build_hann_window,
    build_mel_filterbank,
    extract_log_mel,
)

C_HEADERS_DIR = DIRECTORY_ML_ARTIFACTS / "c_headers"


def load_test_split(
    test_dir: Path,
    classes: list[str],
    config: dict,
    mel_fb: np.ndarray,
    window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Load test WAV clips, returning NHWC spectrograms, labels, and raw int16 PCM clips."""
    specs: list[np.ndarray] = []
    labels: list[int] = []
    raw_pcms: list[np.ndarray] = []

    for idx, cls in enumerate(classes):
        cls_dir = test_dir / cls
        for wav_path in sorted(cls_dir.glob("*.wav")):
            pcm, _ = sf.read(wav_path, dtype="int16")
            log_mel = extract_log_mel(pcm, config, mel_fb, window)
            specs.append(log_mel[..., np.newaxis])
            labels.append(idx)
            raw_pcms.append(pcm)

    x_test = np.stack(specs, axis=0).astype(np.float32)
    y_test = np.array(labels, dtype=np.int32)
    return x_test, y_test, raw_pcms


def evaluate_int8_tflite(
    tflite_path: Path, x_test_nhwc: np.ndarray, y_test: np.ndarray
) -> dict[str, object]:
    """Run full-integer INT8 inference over the entire test split and collect metrics."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]
    in_scale, in_zero = in_detail["quantization"]
    out_scale, out_zero = out_detail["quantization"]

    preds: list[int] = []
    for i in range(len(x_test_nhwc)):
        # Quantize float32 spectrogram -> int8 using the exact formula our C firmware will run.
        q_in = np.clip(
            np.round(x_test_nhwc[i : i + 1] / in_scale) + in_zero, -128, 127
        ).astype(np.int8)
        interpreter.set_tensor(in_detail["index"], q_in)
        interpreter.invoke()
        q_out = interpreter.get_tensor(out_detail["index"])[0]
        probs = (q_out.astype(np.float32) - out_zero) * out_scale
        preds.append(int(np.argmax(probs)))

    y_pred = np.array(preds, dtype=np.int32)
    return {
        "name": tflite_path.stem,
        "path": tflite_path,
        "size_kb": tflite_path.stat().st_size / 1024.0,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "cm": confusion_matrix(y_test, y_pred),
        "in_scale": float(in_scale),
        "in_zero": int(in_zero),
        "out_scale": float(out_scale),
        "out_zero": int(out_zero),
    }


def plot_confusion_matrices(
    results: list[dict[str, object]], classes: list[str], out_path: Path
) -> None:
    """Save side-by-side annotated confusion matrices for all evaluated INT8 models."""
    fig, axes = plt.subplots(
        1, len(results), figsize=(6 * len(results), 5), constrained_layout=True
    )
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = res["cm"]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(
            f"{res['name']}\nAcc={res['accuracy']*100:.2f}% | Macro-F1={res['macro_f1']*100:.2f}%"
        )
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        thresh = cm.max() / 2.0
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                val = int(cm[row, col])
                color = "white" if val > thresh else "black"
                ax.text(col, row, str(val), ha="center", va="center", color=color)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def format_c_array(values: np.ndarray, fmt: str, per_line: int = 12) -> str:
    """Format a 1D NumPy array into neatly wrapped C initializer lines."""
    items = [fmt.format(v) for v in values]
    lines = [
        "    " + ", ".join(items[i : i + per_line])
        for i in range(0, len(items), per_line)
    ]
    return ",\n".join(lines)


def export_model_config_h(config: dict, out_path: Path) -> None:
    """Generate model_config.h from ml/config.json (Single Source of Truth for C)."""
    classes = config["classes"]
    class_list = ", ".join(f'"{c}"' for c in classes)
    content = f"""/* Auto-generated by 06_benchmark_export.py from ml/config.json — DO NOT EDIT. */
#ifndef KWS_MODEL_CONFIG_H_
#define KWS_MODEL_CONFIG_H_

#define KWS_SAMPLE_RATE_HZ       {config["audio"]["sample_rate_hz"]}
#define KWS_NUM_SAMPLES          {config["audio"]["num_samples"]}

#define KWS_FFT_SIZE             {config["dsp"]["fft_size"]}
#define KWS_NUM_FFT_BINS         ({config["dsp"]["fft_size"]} / 2 + 1)
#define KWS_HOP_LENGTH           {config["dsp"]["hop_length"]}
#define KWS_NUM_FRAMES           {config["dsp"]["num_frames"]}
#define KWS_NUM_MEL_BINS         {config["dsp"]["num_mel_bins"]}
#define KWS_LOG_EPSILON          {config["dsp"]["log_epsilon"]}f

#define KWS_NUM_CLASSES          {len(classes)}
#define KWS_CONFIDENCE_THRESHOLD {config["inference"]["confidence_threshold"]}f

static const char *const kws_class_names[KWS_NUM_CLASSES] = {{
    {class_list}
}};

#endif /* KWS_MODEL_CONFIG_H_ */
"""
    out_path.write_text(content, encoding="utf-8")


def export_mel_filterbank_h(
    window: np.ndarray, mel_fb: np.ndarray, out_path: Path
) -> tuple[int, int]:
    """Export Hann window and sparse Mel filterbank (non-zero triangle weights only)."""
    start_bins: list[int] = []
    weight_lens: list[int] = []
    weight_offsets: list[int] = []
    flat_weights: list[float] = []

    for m in range(mel_fb.shape[0]):
        nz = np.nonzero(mel_fb[m])[0]
        if len(nz) == 0:
            start_bins.append(0)
            weight_lens.append(0)
            weight_offsets.append(len(flat_weights))
        else:
            start = int(nz[0])
            end = int(nz[-1]) + 1
            start_bins.append(start)
            weight_lens.append(end - start)
            weight_offsets.append(len(flat_weights))
            flat_weights.extend(mel_fb[m, start:end].tolist())

    weights_arr = np.array(flat_weights, dtype=np.float32)
    content = f"""/* Auto-generated by 06_benchmark_export.py — DO NOT EDIT. */
#ifndef KWS_MEL_FILTERBANK_H_
#define KWS_MEL_FILTERBANK_H_

#include <stdint.h>
#include "model_config.h"

/* Periodic Hann window (length = KWS_FFT_SIZE = {len(window)}). */
static const float kws_hann_window[KWS_FFT_SIZE] = {{
{format_c_array(window, "{:.7e}f", per_line=6)}
}};

/* Sparse triangular Mel filterbank: stores only non-zero weights ({len(weights_arr)} vs {mel_fb.size} dense). */
static const uint16_t kws_mel_start_bin[KWS_NUM_MEL_BINS] = {{
{format_c_array(np.array(start_bins, dtype=np.uint16), "{:d}", per_line=16)}
}};

static const uint16_t kws_mel_weight_len[KWS_NUM_MEL_BINS] = {{
{format_c_array(np.array(weight_lens, dtype=np.uint16), "{:d}", per_line=16)}
}};

static const uint16_t kws_mel_weight_offset[KWS_NUM_MEL_BINS] = {{
{format_c_array(np.array(weight_offsets, dtype=np.uint16), "{:d}", per_line=16)}
}};

#define KWS_MEL_NUM_NONZERO_WEIGHTS {len(weights_arr)}

static const float kws_mel_weights[KWS_MEL_NUM_NONZERO_WEIGHTS] = {{
{format_c_array(weights_arr, "{:.7e}f", per_line=6)}
}};

#endif /* KWS_MEL_FILTERBANK_H_ */
"""
    out_path.write_text(content, encoding="utf-8")
    return len(weights_arr), mel_fb.size


def export_test_vector_h(
    pcm_int16: np.ndarray,
    log_mel: np.ndarray,
    expected_cls: int,
    expected_name: str,
    out_path: Path,
) -> None:
    """Export one real test clip's raw PCM and Python Log-Mel output for on-MCU DSP parity checks."""
    flat_mel = log_mel.reshape(-1)
    content = f"""/* Auto-generated by 06_benchmark_export.py — DO NOT EDIT. */
#ifndef KWS_TEST_VECTOR_H_
#define KWS_TEST_VECTOR_H_

#include <stdint.h>
#include "model_config.h"

#define KWS_TEST_EXPECTED_CLASS {expected_cls}
#define KWS_TEST_EXPECTED_NAME  "{expected_name}"

static const int16_t kws_test_pcm[KWS_NUM_SAMPLES] = {{
{format_c_array(pcm_int16, "{:d}", per_line=16)}
}};

static const float kws_test_expected_log_mel[KWS_NUM_FRAMES * KWS_NUM_MEL_BINS] = {{
{format_c_array(flat_mel, "{:.6e}f", per_line=6)}
}};

#endif /* KWS_TEST_VECTOR_H_ */
"""
    out_path.write_text(content, encoding="utf-8")


def export_tflite_to_c_header(
    res: dict[str, object], out_path: Path, guard_name: str
) -> None:
    """Serialize a .tflite FlatBuffer into a 16-byte-aligned C byte array header."""
    raw = np.frombuffer(Path(res["path"]).read_bytes(), dtype=np.uint8)
    content = f"""/* Auto-generated by 06_benchmark_export.py from {Path(res["path"]).name} — DO NOT EDIT. */
#ifndef {guard_name}
#define {guard_name}

#include <stdint.h>

#define KWS_MODEL_INPUT_SCALE       {res["in_scale"]:.9e}f
#define KWS_MODEL_INPUT_ZERO_POINT  ({res["in_zero"]})
#define KWS_MODEL_OUTPUT_SCALE      {res["out_scale"]:.9e}f
#define KWS_MODEL_OUTPUT_ZERO_POINT ({res["out_zero"]})

/* 16-byte alignment is required by TFLite Micro / CMSIS-NN FlatBuffer reader. */
static const unsigned char g_kws_model_data[] __attribute__((aligned(16))) = {{
{format_c_array(raw, "0x{:02x}", per_line=12)}
}};

static const unsigned int g_kws_model_data_len = {len(raw)}u;

#endif /* {guard_name} */
"""
    out_path.write_text(content, encoding="utf-8")


def main() -> int:
    """Run INT8 TFLite benchmark (TF vs. PyTorch) and generate all C firmware headers."""
    with open(JSON_PATH, mode="r", encoding="utf-8") as json_file:
        config = json.load(json_file)

    classes = config["classes"]
    fft_size = config["dsp"]["fft_size"]
    num_mel_bins = config["dsp"]["num_mel_bins"]
    sample_rate_hz = config["audio"]["sample_rate_hz"]

    window = build_hann_window(fft_size)
    mel_fb = build_mel_filterbank(
        sample_rate_hz,
        fft_size,
        num_mel_bins,
        config["dsp"]["f_min_hz"],
        config["dsp"]["f_max_hz"],
    )

    test_dir = PARENT_ML_FOLDER / "data" / "processed" / "test"
    x_test, y_test, raw_pcms = load_test_split(test_dir, classes, config, mel_fb, window)
    print(f"Loaded held-out test set: {x_test.shape[0]} clips across {len(classes)} classes.\n")

    model_paths = [
        DIRECTORY_ML_ARTIFACTS / "kws_tf_int8.tflite",
        DIRECTORY_ML_ARTIFACTS / "kws_torch_int8.tflite",
    ]

    results: list[dict[str, object]] = []
    for path in model_paths:
        if not path.exists():
            print(f"Warning: {path} not found, skipping.", file=sys.stderr)
            continue
        results.append(evaluate_int8_tflite(path, x_test, y_test))

    if not results:
        print("Error: no .tflite models found to benchmark.", file=sys.stderr)
        return 1

    # Print side-by-side INT8 benchmark table.
    print(f"{'Model':<22} {'Size (KB)':>10} {'INT8 Acc':>10} {'Macro-F1':>10} {'In Scale':>12} {'In Zero':>8}")
    print("-" * 78)
    for res in results:
        print(
            f"{res['name']:<22} {res['size_kb']:>10.2f} "
            f"{res['accuracy']*100:>9.2f}% {res['macro_f1']*100:>9.2f}% "
            f"{res['in_scale']:>12.6f} {res['in_zero']:>8d}"
        )

    cm_plot_path = DIRECTORY_ML_ARTIFACTS / "benchmark_confusion_matrices.png"
    plot_confusion_matrices(results, classes, cm_plot_path)
    print(f"\nSaved confusion matrices to: {cm_plot_path}")

    # Generate C headers for Phase 3 & 4 firmware.
    C_HEADERS_DIR.mkdir(parents=True, exist_ok=True)
    export_model_config_h(config, C_HEADERS_DIR / "model_config.h")
    nz_count, dense_count = export_mel_filterbank_h(
        window, mel_fb, C_HEADERS_DIR / "mel_filterbank.h"
    )
    print(
        f"Sparse Mel filterbank saved: {nz_count} weights vs {dense_count} dense "
        f"({100.0 * (1.0 - nz_count / dense_count):.1f}% Flash reduction!)"
    )

    # Export the first test clip (class 0 = "blue") as our Python-vs-C DSP parity vector.
    export_test_vector_h(
        raw_pcms[0],
        x_test[0, :, :, 0],
        int(y_test[0]),
        classes[int(y_test[0])],
        C_HEADERS_DIR / "test_vector.h",
    )

    for res in results:
        if "tf" in str(res["name"]):
            export_tflite_to_c_header(
                res, C_HEADERS_DIR / "model_tf_data.h", "KWS_MODEL_TF_DATA_H_"
            )
            # If the Neutron NPU-compiled variant exists, export it with identical I/O quant params.
            npu_path = DIRECTORY_ML_ARTIFACTS / "kws_tf_npu.tflite"
            if npu_path.exists():
                npu_res = dict(res, path=npu_path, name=npu_path.stem)
                export_tflite_to_c_header(
                    npu_res, C_HEADERS_DIR / "model_npu_data.h", "KWS_MODEL_NPU_DATA_H_"
                )
                print(
                    f"Exported NPU C header: model_npu_data.h ({npu_path.stat().st_size / 1024:.2f} KB)"
                )
        elif "torch" in str(res["name"]):
            export_tflite_to_c_header(
                res, C_HEADERS_DIR / "model_torch_data.h", "KWS_MODEL_TORCH_DATA_H_"
            )

    print(f"Generated all C headers in: {C_HEADERS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
