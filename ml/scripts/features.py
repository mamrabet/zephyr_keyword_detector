#!/usr/bin/env python3
"""Pure NumPy Log-Mel spectrogram feature extractor matching on-MCU CMSIS-DSP.

Can be imported by training/export scripts or run directly to visually verify
sample spectrograms for all classes in ml/artifacts/sample_spectrograms.png.
"""

import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

random.seed(42)

PARENT_ML_FOLDER = Path(__file__).resolve().parents[1]
JSON_PATH = PARENT_ML_FOLDER / "config.json"
PROCESSED_DIR = PARENT_ML_FOLDER / "data" / "processed" / "train"
DIRECTORY_ML_ARTIFACTS = PARENT_ML_FOLDER / "artifacts"


def build_hann_window(fft_size: int) -> np.ndarray:
    """Build a periodic Hann window to suppress spectral leakage at frame edges."""
    # Drop the duplicate endpoint so overlapping frames sum cleanly (periodic window).
    return np.hanning(fft_size + 1)[:-1].astype(np.float32)


def build_mel_filterbank(
    sample_rate_hz: int,
    fft_size: int,
    num_mel_bins: int,
    f_min_hz: float,
    f_max_hz: float,
) -> np.ndarray:
    """Build a (num_mel_bins, fft_size // 2 + 1) triangular Mel filterbank matrix."""
    # Convert Hz bounds to perceptual Mel scale (HTK formula) for finer low-freq resolution.
    mel_min = 2595.0 * np.log10(1.0 + f_min_hz / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max_hz / 700.0)

    # num_mel_bins + 2 edges define left, center (peak=1.0), and right bins for each triangle.
    mel_points = np.linspace(mel_min, mel_max, num_mel_bins + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bins = np.floor((fft_size + 1) * hz_points / sample_rate_hz).astype(int)

    fb = np.zeros((num_mel_bins, fft_size // 2 + 1), dtype=np.float32)
    for m in range(num_mel_bins):
        left, center, right = bins[m], bins[m + 1], bins[m + 2]
        for k in range(left, center):
            fb[m, k] = (k - left) / (center - left)
        for k in range(center, right):
            fb[m, k] = (right - k) / (right - center)
    return fb


def extract_log_mel(
    audio_int16: np.ndarray, config: dict, mel_fb: np.ndarray, window: np.ndarray
) -> np.ndarray:
    """Convert a 1-second int16 PCM clip into a (num_frames, num_mel_bins) Log-Mel spectrogram."""
    num_frames = config["dsp"]["num_frames"]
    hop = config["dsp"]["hop_length"]
    fft_size = config["dsp"]["fft_size"]
    log_epsilon = config["dsp"]["log_epsilon"]

    # Normalize int16 PCM to [-1.0, +1.0] so squared power values stay numerically well-scaled.
    x = audio_int16.astype(np.float32) / 32768.0
    power_frames = np.empty(
        (num_frames, fft_size // 2 + 1),
        dtype=np.float32,
    )
    for t in range(num_frames):
        frame = x[t * hop : t * hop + fft_size] * window
        spec = np.fft.rfft(frame)  # Real FFT keeps only the unique 0..Nyquist frequency bins.
        # Discard phase (speech depends on spectral energy, which is shift-invariant).
        power_frames[t] = (spec.real**2 + spec.imag**2).astype(np.float32)

    # Pool 257 linear FFT bins into 32 perceptual Mel bands, then log-compress loudness.
    mel_energies = power_frames @ mel_fb.T
    # log_epsilon prevents log(0) = -inf on pure digital silence.
    return np.log(mel_energies + log_epsilon).astype(np.float32)


def main() -> int:
    """Generate a 2x3 visual sanity-check plot and stats table across all 6 classes."""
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

    DIRECTORY_ML_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, object]] = {}

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)

    for ax, cls in zip(axes.flat, classes):
        class_folder = PROCESSED_DIR / cls
        sample_file = random.choice(sorted(class_folder.glob("*.wav")))
        audio_int16, _ = sf.read(sample_file, dtype="int16")
        log_mel = extract_log_mel(audio_int16, config, mel_fb, window)
        summary[cls] = {
            "shape": np.shape(log_mel),
            "min": np.min(log_mel),
            "max": np.max(log_mel),
        }
        im = ax.imshow(log_mel.T, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(cls)
        ax.set_xlabel("Time frame (16 ms/step)")
        ax.set_ylabel("Mel bin (80–7600 Hz)")
        fig.colorbar(im, ax=ax, shrink=0.8)

    out_path = DIRECTORY_ML_ARTIFACTS / "sample_spectrograms.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"{'Class':<10} {'Shape':>8} {'Min':>8} {'Max':>8}")
    print("-" * 38)
    for cls, counts in summary.items():
        print(
            f"{cls:<10} {str(counts['shape']):>10} {counts['min']:>8.2f} {counts['max']:>8.2f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
