#!/usr/bin/env python3
"""PC microphone (Push-to-Talk or Continuous Hands-Free) / WAV streamer to FRDM-MCXN947.

Examples:
    python ml/host/stream_audio.py --port COM5 --continuous
    python ml/host/stream_audio.py --port COM5
    python ml/host/stream_audio.py --port COM5 --file ml/data/processed/test/red/red_0000.wav
"""

import argparse
import json
import queue
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import serial
import sounddevice as sd
import soundfile as sf

PARENT_ML_FOLDER = Path(__file__).resolve().parents[1]
JSON_PATH = PARENT_ML_FOLDER / "config.json"

SYNC_BYTES = b"\xaa\x55"
DEFAULT_BAUD = 921600
CHUNK_SAMPLES = (
    1600  # 100 ms @ 16 kHz (matches KWS_CHUNK_SAMPLES in firmware/src/main.c).
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for serial port, baud rate, and optional test WAV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-p", "--port", required=True, help="MCU-Link COM port (e.g., COM5)"
    )
    parser.add_argument(
        "-b", "--baud", type=int, default=DEFAULT_BAUD, help="UART baud rate"
    )
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        default=None,
        help="Optional .wav file to stream once",
    )
    parser.add_argument(
        "-c",
        "--continuous",
        action="store_true",
        help="Stream 200 ms chunks continuously (hands-free sliding-window mode)",
    )
    return parser.parse_args(argv)


def pack_audio_frame(pcm_int16: np.ndarray) -> bytes:
    """Pack a 1D int16 PCM array into [0xAA, 0x55] + uint16 len + payload + uint16 sum16."""
    payload = pcm_int16.astype("<i2").tobytes()
    sum16 = sum(payload) & 0xFFFF
    return (
        SYNC_BYTES
        + struct.pack("<H", len(pcm_int16))
        + payload
        + struct.pack("<H", sum16)
    )


def record_clip(sample_rate_hz: int, num_samples: int) -> np.ndarray:
    """Record one 1-second mono int16 clip from the PC microphone."""
    audio = sd.rec(num_samples, samplerate=sample_rate_hz, channels=1, dtype="int16")
    sd.wait()
    return audio.squeeze()


def send_and_wait_result(ser: serial.Serial, pcm_int16: np.ndarray) -> None:
    """Transmit one framed PCM packet and print board responses until a RESULT line arrives."""
    # Flush any old boot/log bytes before starting a fresh request.
    ser.reset_input_buffer()

    packet = pack_audio_frame(pcm_int16)
    ser.write(packet)
    ser.flush()

    while True:
        raw_line = ser.readline()
        if not raw_line:
            print("Timed out waiting for board RESULT.", file=sys.stderr)
            return
        line = raw_line.decode("utf-8", errors="replace").strip()
        if line:
            print(f"[BOARD] {line}")
        if "RESULT" in line:
            return


def run_continuous_mode(
    ser: serial.Serial, sample_rate_hz: int, chunk_samples: int
) -> None:
    """Stream 200 ms microphone chunks continuously while printing live board responses."""
    audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
    stop_event = threading.Event()

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"[AUDIO] {status}", file=sys.stderr)
        try:
            # Copy out of PortAudio's reused buffer; drop oldest if queue ever backs up.
            audio_q.put_nowait(indata.copy().squeeze())
        except queue.Full:
            pass

    def serial_reader() -> None:
        while not stop_event.is_set():
            raw_line = ser.readline()
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if "TRIGGER" in line:
                print(f"\n>>> [BOARD] {line} <<<")
            else:
                print(f"[BOARD] {line}")

    ser.reset_input_buffer()
    rx_thread = threading.Thread(target=serial_reader, daemon=True)
    rx_thread.start()

    print(
        "Hands-free continuous mode active! Speak 'blue', 'green', 'red', or 'off' "
        "(press Ctrl+C to stop)."
    )
    try:
        with sd.InputStream(
            samplerate=sample_rate_hz,
            channels=1,
            dtype="int16",
            blocksize=chunk_samples,
            callback=audio_callback,
        ):
            while not stop_event.is_set():
                chunk = audio_q.get()
                ser.write(pack_audio_frame(chunk))
    except KeyboardInterrupt:
        print("\nStopping continuous stream...")
    finally:
        stop_event.set()
        rx_thread.join(timeout=1.0)


def main(argv: list[str] | None = None) -> int:
    """Connect to FRDM-MCXN947, stream framed PCM clips, and print board RESULT lines."""
    args = parse_args(argv)
    with open(JSON_PATH, mode="r", encoding="utf-8") as json_file:
        config = json.load(json_file)

    sample_rate_hz = config["audio"]["sample_rate_hz"]
    num_samples = config["audio"]["num_samples"]

    with serial.Serial(args.port, args.baud, timeout=1.0) as ser:
        print(f"Connected to {args.port} at {args.baud} baud.")

        if args.continuous:
            run_continuous_mode(ser, sample_rate_hz, CHUNK_SAMPLES)
            return 0

        if args.file is not None:
            pcm, sr = sf.read(args.file, dtype="int16")
            if sr != sample_rate_hz:
                print(
                    f"Error: WAV sample rate {sr} != {sample_rate_hz} Hz",
                    file=sys.stderr,
                )
                return 1
            if len(pcm) < num_samples:
                pcm = np.pad(pcm, (0, num_samples - len(pcm)), mode="constant")
            else:
                pcm = pcm[:num_samples]
            print(f"Streaming {args.file} ({len(pcm)} samples)...")
            send_and_wait_result(ser, pcm)
            return 0

        print("Push-to-Talk ready! Press Enter to record 1.0 s (or type 'q' to quit).")
        while True:
            cmd = input(
                "\nPress Enter, then say 'blue' / 'green' / 'red' / 'off' (q to quit): "
            )
            if cmd.strip().lower() == "q":
                break
            print("Recording 1.0 s...")
            pcm = record_clip(sample_rate_hz, num_samples)
            peak = np.abs(pcm.astype(np.int32)).max() / 32768.0
            print(f"Captured (peak={peak:.2f}), sending to FRDM-MCXN947...")
            send_and_wait_result(ser, pcm)

    return 0


if __name__ == "__main__":
    sys.exit(main())
