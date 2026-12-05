#!/usr/bin/env python3
"""Interactive CLI to record 1-second 16 kHz mono PCM voice samples.

Example:
    python ml/scripts/01_record_words.py --word blue --count 40
"""

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

# Resolve paths relative to this script so it works from any working directory.
PARENT_ML_FOLDER = Path(__file__).resolve().parents[1]
JSON_PATH = PARENT_ML_FOLDER / "config.json"
CHANNELS = 1
SAMPLE_WIDTH = 2  # 2 bytes = 16-bit signed PCM (matches Google Speech Commands WAV format).


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for target word and sample count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-w",
        "--word",
        help="Word to record audio for. Possible values red, blue, green, silence",
        required=True,
    )
    parser.add_argument(
        "-c", "--count", default=40, help="Number of recordings.", type=int
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Record, quality-check, and save raw PCM WAV clips for a target class."""
    args = parse_args(argv)
    with open(JSON_PATH, mode="r", encoding="utf-8") as json_file:
        config = json.load(json_file)

    if args.word not in config["classes"]:
        print(f"Error: --word must be one of {config['classes']}", file=sys.stderr)
        return 2

    sample_rate_hz = config["audio"]["sample_rate_hz"]
    num_samples = config["audio"]["num_samples"]

    # Keep raw recordings immutable and separate from downloaded/augmented datasets.
    out_dir = PARENT_ML_FOLDER / "data" / "raw_custom" / args.word
    out_dir.mkdir(parents=True, exist_ok=True)

    rec_count = 1
    while rec_count <= args.count:
        input(
            f"[{rec_count}/{args.count}] Press Enter, then say '{args.word}', or remain silent if you chose 'silence'..."
        )
        # sd.rec() is non-blocking; sd.wait() blocks until all 1.0 s samples are captured.
        audio = sd.rec(
            num_samples, samplerate=sample_rate_hz, channels=CHANNELS, dtype="int16"
        )
        sd.wait()
        audio = audio.squeeze()  # Convert (num_samples, 1) to a 1D (num_samples,) array.

        # Widen to int32 before abs() because abs(int16(-32768)) overflows in 16-bit signed math.
        peak = np.abs(audio.astype(np.int32)).max() / 32768.0
        print(f"Peak level: {peak:.2f}")
        if (peak < 0.02) and (args.word != "silence"):
            print("Too quiet — check mic!")
            continue
        if peak >= 0.99:
            print("Clipping detected — move slightly back from mic!")
            continue

        redo = input("Do you want to redo this step? (type r): ").strip().lower()
        if redo == "r":
            continue

        # Timestamp + counter ensures repeat runs append new takes instead of overwriting.
        filename = out_dir / f"{args.word}_{int(time.time())}_{rec_count:03d}.wav"

        with wave.open(str(filename), "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(SAMPLE_WIDTH)
            wav.setframerate(sample_rate_hz)
            wav.writeframes(audio.tobytes())

        rec_count += 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
