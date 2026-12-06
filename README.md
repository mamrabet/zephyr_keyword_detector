# FRDM-MCXN947 Audio Keyword Detector

End-to-end Edge AI keyword spotter (**"blue"**, **"green"**, **"red"**, **"off"**) running on the **NXP FRDM-MCXN947** with **Zephyr RTOS**, on-MCU **Arm CMSIS-DSP** Log-Mel preprocessing, and **TensorFlow Lite for Microcontrollers (TFLM)** accelerated by the **NXP eIQ® Neutron NPU** (**`1.20 ms` inference — `393×` faster than Reference C++**) to control the onboard RGB LED hands-free.

---

## System Architecture

```text
PC Mic / .wav (16 kHz, int16 PCM, 100 ms chunks = 3.2 KB @ 10 Hz)
   │  Framed Binary UART @ 921600 baud: [0xAA, 0x55 | len | PCM | sum16]
   ▼
FRDM-MCXN947 (Zephyr RTOS, Dual Cortex-M33 @ 150 MHz + eIQ Neutron NPU)
   ├── audio_source.c  : UART RX ISR → 8 KB ring_buf → semaphore wakeup (swappable for I2S mic)
   ├── main.c          : 1.0 s sliding window (100 ms hop, 10 Hz) + 2-frame smoother + 1.0 s cooldown
   ├── dsp_features.c  : CMSIS-DSP 512-pt rFFT + sparse 32-band Mel + log → 61×32 int8 (~21.3 ms)
   ├── inference.cpp   : TFLite Micro + eIQ Neutron NPU (15/16 ops offloaded, 1.20 ms!)
   └── led_ctrl.c      : Confidence-gated onboard RGB LED control
```

---

## Silicon Benchmarks (FRDM-MCXN947 @ 150 MHz)

### 1. Hardware Acceleration Progression (Same MCU, Same INT8 DS-CNN Family)

| Execution Backend | Inference Latency | Speedup vs. Ref C++ | Speedup vs. CMSIS-NN |
| :--- | :---: | :---: | :---: |
| **TFLite Micro Reference C++ (`-Os`)** | `471.3 ms` (`471,271 µs`) | `1×` | — |
| **TFLite Micro + CMSIS-NN SIMD (`-O2`, SpecAugment model)** | `45.8 ms` (`45,800 µs`) | **`10.3×`** | `1×` |
| **TFLite Micro + NXP eIQ Neutron NPU (`NeutronGraph`, 15/16 ops)** | **`1.20 ms` (`1,200 µs`)** | **`393×`** | **`38.2×`** |

- **On-Chip DSP (`CMSIS-DSP` 61-frame Log-Mel):** **`21.3 ms`** *(max absolute error vs. Python NumPy: **`1.7 × 10⁻⁵`**)*
- **Sparse Mel Filterbank Compression:** `430` non-zero weights vs. `8,224` dense (**94.8% Flash savings**)
- **Peak `main` Thread Stack:** **`1,384 B`** *(measured on-chip via Zephyr Thread Analyzer)*

### 2. Framework Comparison (TensorFlow/Keras vs. PyTorch → ONNX → `onnx2tf`)

Identical 5,286-parameter baseline DS-CNN trained on 1,800 balanced clips (300/class) and evaluated on the held-out raw test split + FRDM-MCXN947 (CMSIS-NN, `-O2`):

| Metric | **TensorFlow / Keras (INT8)** *(Selected)* | PyTorch → ONNX → `onnx2tf` (INT8) |
| :--- | :---: | :---: |
| FP32 Test Accuracy | 89.95% | **90.48%** |
| **INT8 Test Accuracy** | **92.12%** *(multi-voice enriched + SpecAug)* | 88.89% *(75.1% on multi-speaker)* |
| **INT8 Macro-F1** | **91.56%** *(multi-voice enriched + SpecAug)* | 85.24% *(64.2% on multi-speaker)* |
| `.tflite` Flash Size | 18.10 KB *(23.13 KB w/ wider DS-Block 2)* | **17.45 KB** |
| **On-Chip Tensor Arena RAM** | **`27,636 B` (27.0 KB)** | `38,948 B` (38.0 KB — extra `PAD` op) |
| **On-Chip Latency (CMSIS-NN)** | **`38.2 ms`** | `38.5 ms` |
| Windows Export Friction | Native (0 extra packages) | High (6 extra packages) |

---

## Hardware & Toolchain
- **Board:** NXP FRDM-MCXN947 (`frdm_mcxn947/mcxn947/cpu0`)
- **RTOS & SDK:** Zephyr RTOS 4.5.0 + Zephyr SDK 1.0.1 + NXP LinkServer
- **NPU Compiler:** NXP eIQ Neutron SDK (`neutron-compiler.exe --target mcxn94x`)
- **ML Stack:** Python 3.11 (`ml/requirements.txt`), TensorFlow/Keras, PyTorch, ONNX/`onnx2tf`, `sounddevice`, `pyserial`

---

## Repository Layout
```text
keyword-detector/
├── firmware/                          # Freestanding Zephyr RTOS application
│   ├── CMakeLists.txt
│   ├── prj.conf
│   ├── boards/frdm_mcxn947_mcxn947_cpu0.overlay
│   └── src/
│       ├── main.c                     # 200 ms sliding window + 2-frame smoother + LED control
│       ├── audio_source.h / .c        # UART IRQ + ring_buf framed PCM receiver
│       ├── dsp_features.h / .c        # CMSIS-DSP 512-pt rFFT + sparse Mel + INT8 quant
│       ├── inference.h / .cpp         # TFLite Micro + CMSIS-NN / eIQ Neutron NPU wrapper
│       └── led_ctrl.h / .c            # Stateless Devicetree RGB LED driver
└── ml/
    ├── config.json                    # Single source of truth for audio/DSP/class params
    ├── requirements.txt
    ├── scripts/
    │   ├── 01_record_words.py         # Custom 16 kHz voice recorder CLI
    │   ├── 02_prepare_dataset.py      # Speech Commands download + leakage-free split/augment
    │   ├── 02b_enrich_dataset.py      # Multi-voice edge-tts + MLCommons MSWC streaming enrichment
    │   ├── features.py                # Pure NumPy Log-Mel extractor (matches C CMSIS-DSP)
    │   ├── 04_train_tf.py             # Keras DS-CNN + SpecAugment + INT8 TFLite export
    │   ├── 05_train_torch.py          # PyTorch DS-CNN + ONNX -> INT8 TFLite export
    │   └── 06_benchmark_export.py     # INT8 evaluation + auto-generation of C headers (CPU + NPU)
    └── host/
        └── stream_audio.py            # Continuous hands-free / Push-to-Talk / .wav UART streamer
```

---

## Quickstart

### 1. Record Custom Voice Samples & Enrich Dataset
```powershell
. C:\venvs\kws-ml\Scripts\Activate.ps1

# Record your own voice (vary speed, volume, and mic distance):
python ml\scripts\01_record_words.py --word blue --count 40
python ml\scripts\01_record_words.py --word green --count 40
python ml\scripts\01_record_words.py --word red --count 80       # Short 1-syllable word: extra takes greatly boost live accuracy!
python ml\scripts\01_record_words.py --word unknown --count 30   # Random words on the same mic prevent mic-channel shortcuts
python ml\scripts\01_record_words.py --word silence --count 10   # Quiet room background

# Enrich with multi-voice neural TTS (edge-tts) + real human speakers (MLCommons MSWC):
python ml\scripts\02b_enrich_dataset.py
```

> **Tip for `"red"` accuracy:** Because `"red"` is a very short (~250 ms) 1-syllable word inside a 1.0 s window, recording ~80 natural takes of `"red"` (paired with the 10 Hz `100 ms` NPU hop) makes live detection noticeably more reliable.

### 2. Prepare Dataset, Train, Compile for Neutron NPU & Export C Headers
```powershell
python ml\scripts\02_prepare_dataset.py
python ml\scripts\04_train_tf.py
C:\NXP\eIQ_Neutron_SDK\bin\neutron-compiler.exe --input ml\artifacts\kws_tf_int8.tflite --output ml\artifacts\kws_tf_npu.tflite --target mcxn94x
python ml\scripts\06_benchmark_export.py
```

### 3. Build & Flash Firmware (Zephyr)
```powershell
. "$HOME\.zinstaller\.venv\Scripts\Activate.ps1"
$env:PATH = "C:\nxp\LinkServer_26.5.59;" + $env:PATH
cd C:\zephyrproject

west build -b frdm_mcxn947/mcxn947/cpu0 <path-to-repo>\firmware -d C:\zephyr_builds\kws -p always
west flash -d C:\zephyr_builds\kws
```
*(Toggle `CONFIG_TFLM_NXP_NEUTRON=y` in `firmware/prj.conf` to switch between **eIQ Neutron NPU** and **Cortex-M33 CMSIS-NN CPU**.)*

### 4. Run Live Hands-Free Voice Control (PC → FRDM-MCXN947)
```powershell
. C:\venvs\kws-ml\Scripts\Activate.ps1

# Hands-free continuous sliding-window mode (100 ms hop @ 10 Hz):
python ml\host\stream_audio.py --port COMx --continuous

# Single .wav file test:
python ml\host\stream_audio.py --port COMx --file ml\data\processed\test\red\red_0000.wav
```

---

## Roadmap
- [x] **Phase 0:** Zephyr setup & RGB LED Devicetree smoke test
- [x] **Phase 1:** Custom voice recording, Speech Commands dataset & Log-Mel features
- [x] **Phase 2:** DS-CNN training & INT8 quantization benchmark (TF/Keras vs. PyTorch)
- [x] **Phase 3:** On-MCU CMSIS-DSP feature extractor & Python-vs-C parity check (`1.7e-5`)
- [x] **Phase 4:** TFLite Micro + CMSIS-NN on-chip inference & RAM/latency benchmark (`38.2 ms`)
- [x] **Phase 5:** Live Push-to-Talk USB serial streaming & RGB LED control
- [x] **Bonus A:** Continuous hands-free sliding-window streaming with 2-frame probability smoothing & SpecAugment
- [x] **Bonus B:** NXP eIQ Neutron NPU acceleration & CPU vs. NPU benchmark (**`1.20 ms` — `393×` speedup!**)
- [x] **Bonus C:** Model accuracy & live tuning (multi-voice `edge-tts` + MSWC, PC-mic `unknown`, **`92.12%`** INT8 acc, **10 Hz `100 ms` NPU hop**)
- [ ] **Bonus D:** Hardware I2S/PDM MEMS microphone drop-in (`audio_source.c` swap)
