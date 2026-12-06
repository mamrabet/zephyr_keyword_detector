import json
import random
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from sklearn.model_selection import train_test_split

PARENT_ML_FOLDER = Path(__file__).resolve().parents[1]
RAW_CUSTOM_DIR = PARENT_ML_FOLDER / "data" / "raw_custom"
RAW_ENRICHED_DIR = PARENT_ML_FOLDER / "data" / "raw_enriched"
DOWNLOAD_DIR = PARENT_ML_FOLDER / "data" / "speech_commands"
PROCESSED_DIR = PARENT_ML_FOLDER / "data" / "processed"
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DESTINATION = DOWNLOAD_DIR / "speech_commands.tar.gz"
# Exclude "left"/"right" (phonetically very close to "red") so unknown doesn't steal "red".
UNKNOWN_WORDS = ["yes", "no", "up", "down", "stop", "go", "on", "cat"]
SELECTED_KEYWORDS = [*UNKNOWN_WORDS, "off", "_background_noise_"]

BACKGROUND_NOISE_DIR = DOWNLOAD_DIR / "_background_noise_"
JSON_PATH = PARENT_ML_FOLDER / "config.json"

TARGET_TRAIN_PER_CLASS = 500
MAX_PUBLIC_CLIPS = 380  # ~266 raw train (augmented to 500) + 57 val + 57 test

random.seed(42)


def download_and_extract_speech_commands(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    if not DESTINATION.exists():
        print("Start download ....")
        with requests.get(URL, stream=True, timeout=30) as response:
            response.raise_for_status()
            with open(DESTINATION, "wb") as file:
                file.writelines(response.iter_content(chunk_size=8192))
        print("Download Finished.")
    if not BACKGROUND_NOISE_DIR.exists():
        print("Start extraction ....")
        with tarfile.open(DESTINATION, "r:gz") as tar:
            selected_members = [
                m
                for m in tar.getmembers()
                if m.isfile()
                and m.name.endswith(".wav")
                and Path(m.name).parts[0] in SELECTED_KEYWORDS
            ]
            tar.extractall(path=data_dir, members=selected_members, filter="data")
        print("Extraction Finished.")


def load_fixed_length(wav_path, target_sr, num_samples) -> np.ndarray:
    audio, sr = sf.read(wav_path, dtype="int16")
    if sr != target_sr:
        raise ValueError("Sample rate does not match the target sample rate")
    if len(audio) > num_samples:
        audio = audio[:num_samples]
    if len(audio) < num_samples:
        pad_amount = num_samples - len(audio)
        pad_width = (0, pad_amount)
        audio = np.pad(audio, pad_width, mode="constant", constant_values=0)
    return audio


def load_noise_clips(noise_dir, target_sr) -> list[np.ndarray]:
    wav_filenames = noise_dir.glob("*.wav")
    wav_files = []
    for wav_file in wav_filenames:
        audio, sr = sf.read(wav_file, dtype="float32")
        if sr == target_sr:
            wav_files.append(audio)
    return wav_files


def augment_audio(audio_int16: np.ndarray, noise_clips: list[np.ndarray]) -> np.ndarray:
    """Apply random time-shift, gain scaling, and background noise mixing."""
    shift = random.randint(-1600, 1600)
    audio = audio_int16.astype(np.float32) / 32768.0
    shifted = np.zeros_like(audio)
    if shift > 0:
        shifted[shift:] = audio[:-shift]
    elif shift < 0:
        shifted[:shift] = audio[-shift:]
    else:
        shifted[:] = audio

    aug = shifted * random.uniform(0.7, 1.3)

    # Slice a random 1-second window from a random background noise clip.
    full_noise = random.choice(noise_clips)
    start = random.randint(0, len(full_noise) - len(audio))
    noise_slice = full_noise[start : start + len(audio)]
    aug = aug + random.uniform(0.02, 0.15) * noise_slice

    return np.clip(aug * 32768.0, -32768, 32767).astype(np.int16)


def generate_silence_clips(
    custom_silence_paths: list[Path],
    noise_clips: list[np.ndarray],
    target_sr: int,
    num_samples: int,
    total_count: int,
) -> list[np.ndarray]:
    """Combine custom room silence with scaled 1-second slices of background noise."""
    clips = [load_fixed_length(p, target_sr, num_samples) for p in custom_silence_paths]
    while len(clips) < total_count:
        if random.random() < 0.10:
            # Include a small fraction of near-zero digital silence.
            clip = np.zeros(num_samples, dtype=np.int16)
        else:
            full_noise = random.choice(noise_clips)
            start = random.randint(0, len(full_noise) - num_samples)
            noise_slice = full_noise[start : start + num_samples] * random.uniform(
                0.01, 0.25
            )
            clip = np.clip(noise_slice * 32768.0, -32768, 32767).astype(np.int16)
        clips.append(clip)
    return clips


def save_clips(
    clips: list[np.ndarray], out_dir: Path, prefix: str, sample_rate_hz: int
) -> None:
    """Write a list of fixed-length int16 PCM clips to disk as WAV files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, audio in enumerate(clips):
        out_path = out_dir / f"{prefix}_{idx:04d}.wav"
        sf.write(out_path, audio, sample_rate_hz, subtype="PCM_16")


def main() -> int:
    with open(JSON_PATH, mode="r", encoding="utf-8") as json_file:
        config = json.load(json_file)

    sample_rate_hz = config["audio"]["sample_rate_hz"]
    num_samples = config["audio"]["num_samples"]
    classes = config["classes"]

    download_and_extract_speech_commands(DOWNLOAD_DIR)
    noise_clips = load_noise_clips(BACKGROUND_NOISE_DIR, sample_rate_hz)
    if not noise_clips:
        print(
            f"Error: no background noise WAVs found in {BACKGROUND_NOISE_DIR}",
            file=sys.stderr,
        )
        return 1

    # Clear previous processed splits so stale files from older configs never leak in.
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    summary: dict[str, dict[str, int]] = {}

    for cls in classes:
        # 1. Gather raw fixed-length int16 clips for this class.
        if cls in ("blue", "green", "red"):
            wav_paths = sorted((RAW_CUSTOM_DIR / cls).glob("*.wav"))
            enriched_dir = RAW_ENRICHED_DIR / cls
            if enriched_dir.exists():
                wav_paths.extend(sorted(enriched_dir.glob("*.wav")))
            if len(wav_paths) < 10:
                print(
                    f"Error: expected >=10 recordings in {RAW_CUSTOM_DIR / cls}, found {len(wav_paths)}",
                    file=sys.stderr,
                )
                return 1
            raw_clips = [
                load_fixed_length(p, sample_rate_hz, num_samples) for p in wav_paths
            ]
        elif cls == "off":
            wav_paths = sorted((DOWNLOAD_DIR / "off").glob("*.wav"))
            random.shuffle(wav_paths)
            wav_paths = wav_paths[:MAX_PUBLIC_CLIPS]
            enriched_dir = RAW_ENRICHED_DIR / "off"
            if enriched_dir.exists():
                wav_paths.extend(sorted(enriched_dir.glob("*.wav")))
            raw_clips = [
                load_fixed_length(p, sample_rate_hz, num_samples) for p in wav_paths
            ]
        elif cls == "unknown":
            per_word = MAX_PUBLIC_CLIPS // len(UNKNOWN_WORDS)
            wav_paths = []
            for word in UNKNOWN_WORDS:
                word_paths = sorted((DOWNLOAD_DIR / word).glob("*.wav"))
                random.shuffle(word_paths)
                wav_paths.extend(word_paths[:per_word])
            # Include user's own PC-mic "unknown" clips to prevent mic-channel shortcuts.
            custom_unknown = RAW_CUSTOM_DIR / "unknown"
            if custom_unknown.exists():
                wav_paths.extend(sorted(custom_unknown.glob("*.wav")))
            raw_clips = [
                load_fixed_length(p, sample_rate_hz, num_samples) for p in wav_paths
            ]
        elif cls == "silence":
            custom_silence = sorted((RAW_CUSTOM_DIR / "silence").glob("*.wav"))
            raw_clips = generate_silence_clips(
                custom_silence,
                noise_clips,
                sample_rate_hz,
                num_samples,
                MAX_PUBLIC_CLIPS,
            )
        else:
            print(f"Warning: unhandled class '{cls}', skipping.", file=sys.stderr)
            continue

        # 2. Split raw clips FIRST (70% train / 15% val / 15% test) to prevent data leakage.
        train_raw, temp_raw = train_test_split(
            raw_clips, test_size=0.30, random_state=42
        )
        val_raw, test_raw = train_test_split(temp_raw, test_size=0.50, random_state=42)

        # 3. Save val and test splits completely unaugmented for honest evaluation.
        save_clips(val_raw, PROCESSED_DIR / "val" / cls, cls, sample_rate_hz)
        save_clips(test_raw, PROCESSED_DIR / "test" / cls, cls, sample_rate_hz)

        # 4. Keep all raw train clips, then augment ONLY train up to TARGET_TRAIN_PER_CLASS.
        train_clips = list(train_raw)
        if cls != "silence":
            while len(train_clips) < TARGET_TRAIN_PER_CLASS:
                base_clip = random.choice(train_raw)
                train_clips.append(augment_audio(base_clip, noise_clips))
        else:
            # Top up silence train split with additional background slices if needed.
            extra_needed = max(0, TARGET_TRAIN_PER_CLASS - len(train_clips))
            if extra_needed > 0:
                train_clips.extend(
                    generate_silence_clips(
                        [], noise_clips, sample_rate_hz, num_samples, extra_needed
                    )
                )

        save_clips(train_clips, PROCESSED_DIR / "train" / cls, cls, sample_rate_hz)
        summary[cls] = {
            "train": len(train_clips),
            "val": len(val_raw),
            "test": len(test_raw),
        }

    # 5. Print a clean summary table to verify class balance.
    print("\nDataset preparation complete:")
    print(f"{'Class':<10} {'Train':>8} {'Val':>8} {'Test':>8}")
    print("-" * 38)
    for cls, counts in summary.items():
        print(f"{cls:<10} {counts['train']:>8} {counts['val']:>8} {counts['test']:>8}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
