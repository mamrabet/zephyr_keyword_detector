#!/usr/bin/env python3
"""Enrich custom keyword classes ('blue', 'green', 'red', 'off') from two sources:

1. Multi-Voice Neural TTS (edge-tts + PyAV) — ~90 diverse synthetic voices/accents per word.
2. MLCommons Multilingual Spoken Words Corpus (MSWC, Hugging Face streaming) — real
   multi-speaker 16 kHz human recordings of 'blue', 'green', 'red', 'off' without
   downloading the full multi-GB corpus.

Outputs 16 kHz, mono, 1.0 s int16 WAV files into:
    ml/data/raw_enriched/<word>/{tts_*, mswc_*}.wav

Usage:
    pip install edge-tts av datasets
    python ml/scripts/02b_enrich_dataset.py
"""

import argparse
import asyncio
import io
import json
import sys
from pathlib import Path

import av
import edge_tts
import numpy as np
import soundfile as sf

PARENT_ML_FOLDER = Path(__file__).resolve().parents[1]
JSON_PATH = PARENT_ML_FOLDER / "config.json"
ENRICHED_DIR = PARENT_ML_FOLDER / "data" / "raw_enriched"

TARGET_WORDS = ["blue", "green", "red", "off"]

# Diverse English neural voices (US, UK, AU, CA, IE, IN, NZ, ZA — male & female).
TTS_VOICES = [
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-ChristopherNeural",
    "en-US-EricNeural",
    "en-US-MichelleNeural",
    "en-US-RogerNeural",
    "en-US-SteffanNeural",
    "en-US-AnaNeural",
    "en-GB-SoniaNeural",
    "en-GB-RyanNeural",
    "en-GB-LibbyNeural",
    "en-GB-ThomasNeural",
    "en-AU-NatashaNeural",
    "en-AU-WilliamNeural",
    "en-CA-ClaraNeural",
    "en-CA-LiamNeural",
    "en-IE-EmilyNeural",
    "en-IE-ConnorNeural",
    "en-IN-NeerjaNeural",
    "en-IN-PrabhatNeural",
    "en-NZ-MollyNeural",
    "en-NZ-MitchellNeural",
    "en-ZA-LeahNeural",
    "en-ZA-LukeNeural",
]
TTS_RATES = ["-10%", "+0%", "+10%"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for TTS and MSWC enrichment counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-tts", action="store_true", help="Skip edge-tts synthetic voice generation"
    )
    parser.add_argument(
        "--skip-mswc", action="store_true", help="Skip Hugging Face MSWC streaming"
    )
    parser.add_argument(
        "--mswc-per-word",
        type=int,
        default=100,
        help="Target real human clips per word from MSWC (default: 100)",
    )
    parser.add_argument(
        "--mswc-max-scan",
        type=int,
        default=150000,
        help="Max MSWC streamed rows to scan before stopping (default: 150000)",
    )
    return parser.parse_args(argv)


def center_to_fixed_length(audio_f32: np.ndarray, num_samples: int) -> np.ndarray:
    """Trim leading/trailing silence, center speech in a 1.0 s window, and convert to int16."""
    # Trim very quiet leading/trailing padding added by TTS encoders.
    peak = float(np.max(np.abs(audio_f32))) if len(audio_f32) > 0 else 0.0
    if peak > 1e-4:
        active = np.where(np.abs(audio_f32) > 0.02 * peak)[0]
        if len(active) > 0:
            margin = 800  # 50 ms margin on each side
            s = max(0, int(active[0]) - margin)
            e = min(len(audio_f32), int(active[-1]) + margin)
            audio_f32 = audio_f32[s:e]

    out = np.zeros(num_samples, dtype=np.float32)
    if len(audio_f32) >= num_samples:
        start = (len(audio_f32) - num_samples) // 2
        out[:] = audio_f32[start : start + num_samples]
    else:
        offset = (num_samples - len(audio_f32)) // 2
        out[offset : offset + len(audio_f32)] = audio_f32

    return np.clip(out * 32767.0, -32768, 32767).astype(np.int16)


def decode_mp3_to_pcm16k(mp3_bytes: bytes, target_sr: int, num_samples: int) -> np.ndarray:
    """Decode MP3 bytes in memory via PyAV and resample to mono 16 kHz int16."""
    container = av.open(io.BytesIO(mp3_bytes), format="mp3")
    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="mono", rate=target_sr
    )
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            chunks.append(resampled.to_ndarray().reshape(-1))
    container.close()

    audio_f32 = np.concatenate(chunks) if chunks else np.zeros(num_samples, dtype=np.float32)
    return center_to_fixed_length(audio_f32, num_samples)


async def generate_tts_dataset(target_sr: int, num_samples: int) -> None:
    """Generate multi-voice neural TTS WAV clips for all target command words."""
    print(
        f"\n[1/2] Generating multi-voice TTS ({len(TTS_VOICES)} voices x {len(TTS_RATES)} rates "
        f"= {len(TTS_VOICES) * len(TTS_RATES)} clips/word)..."
    )
    sem = asyncio.Semaphore(6)  # Gentle concurrency to avoid throttling

    async def synth_one(word: str, voice: str, rate: str, out_path: Path) -> bool:
        if out_path.exists():
            return True
        async with sem:
            try:
                communicate = edge_tts.Communicate(word, voice=voice, rate=rate)
                buf = bytearray()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                pcm = decode_mp3_to_pcm16k(bytes(buf), target_sr, num_samples)
                sf.write(out_path, pcm, target_sr, subtype="PCM_16")
                return True
            except Exception as exc:
                print(f"  [WARN] TTS failed ({word}, {voice}, {rate}): {exc}", file=sys.stderr)
                return False

    for word in TARGET_WORDS:
        out_dir = ENRICHED_DIR / word
        out_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        idx = 0
        for voice in TTS_VOICES:
            for rate in TTS_RATES:
                out_path = out_dir / f"tts_{word}_{idx:03d}.wav"
                tasks.append(synth_one(word, voice, rate, out_path))
                idx += 1
        results = await asyncio.gather(*tasks)
        print(f"  TTS '{word}': {sum(results)}/{len(results)} clips ready in {out_dir}")


def fetch_mswc_clips(
    target_sr: int, num_samples: int, per_word: int, max_scan: int
) -> None:
    """Stream real human speakers saying TARGET_WORDS from MLCommons MSWC on Hugging Face."""
    print(f"\n[2/2] Streaming MLCommons MSWC ('en_wav') for {TARGET_WORDS} (target {per_word}/word)...")
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "  [SKIP] 'datasets' package not installed. Run `pip install datasets` to enable MSWC.",
            file=sys.stderr,
        )
        return

    counts = {
        w: len(list((ENRICHED_DIR / w).glob("mswc_*.wav"))) if (ENRICHED_DIR / w).exists() else 0
        for w in TARGET_WORDS
    }
    if all(c >= per_word for c in counts.values()):
        print(f"  MSWC already cached: {counts}")
        return

    for w in TARGET_WORDS:
        (ENRICHED_DIR / w).mkdir(parents=True, exist_ok=True)

    try:
        ds = load_dataset("MLCommons/ml_spoken_words", "en_wav", split="train", streaming=True)
    except Exception as exc:
        print(f"  [WARN] Could not open MSWC stream ({exc}). Continuing with TTS clips.", file=sys.stderr)
        return

    target_set = set(TARGET_WORDS)
    for scanned, row in enumerate(ds, start=1):
        kw = str(row.get("keyword", "")).strip().lower()
        if kw in target_set and counts[kw] < per_word:
            audio_info = row["audio"]
            arr = np.asarray(audio_info["array"], dtype=np.float32)
            sr = int(audio_info["sampling_rate"])
            if sr == target_sr:
                pcm = center_to_fixed_length(arr, num_samples)
                out_path = ENRICHED_DIR / kw / f"mswc_{kw}_{counts[kw]:04d}.wav"
                sf.write(out_path, pcm, target_sr, subtype="PCM_16")
                counts[kw] += 1

        if scanned % 10000 == 0:
            print(f"  Scanned {scanned:,} rows | collected: {counts}")
        if all(c >= per_word for c in counts.values()) or scanned >= max_scan:
            break

    print(f"  MSWC finished: {counts}")


def main(argv: list[str] | None = None) -> int:
    """Run TTS + MSWC enrichment pipelines and print final per-word totals."""
    args = parse_args(argv)
    with open(JSON_PATH, mode="r", encoding="utf-8") as f:
        config = json.load(f)

    sample_rate_hz = config["audio"]["sample_rate_hz"]
    num_samples = config["audio"]["num_samples"]

    if not args.skip_tts:
        asyncio.run(generate_tts_dataset(sample_rate_hz, num_samples))
    if not args.skip_mswc:
        fetch_mswc_clips(sample_rate_hz, num_samples, args.mswc_per_word, args.mswc_max_scan)

    print("\nEnriched dataset summary (ml/data/raw_enriched/):")
    for word in TARGET_WORDS:
        out_dir = ENRICHED_DIR / word
        n = len(list(out_dir.glob("*.wav"))) if out_dir.exists() else 0
        print(f"  {word:<8}: {n} clips")
    return 0


if __name__ == "__main__":
    sys.exit(main())
