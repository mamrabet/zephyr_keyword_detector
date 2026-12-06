# FRDM-MCXN947 Audio Keyword Detector

End-to-end Edge AI keyword spotter (**"blue"**, **"green"**, **"red"**, **"off"**) running on the **NXP FRDM-MCXN947** with **Zephyr RTOS**, on-MCU **Arm CMSIS-DSP** Log-Mel preprocessing, and **TensorFlow Lite for Microcontrollers (TFLM) + CMSIS-NN** to control the onboard RGB LED.

---

## System Architecture

```text
PC Mic / .wav (16 kHz, int16 PCM, 1.0 s = 32 KB)
   │  Framed Binary UART @ 921600 baud: [0xAA, 0x55 | len | PCM | sum16]
   ▼
FRDM-MCXN947 (Zephyr RTOS, Cortex-M33 @ 150 MHz)
   ├── audio_source.c  : UART RX ISR → 4 KB ring_buf → semaphore wakeup (swappable for I2S mic)
   ├── dsp_features.c  : CMSIS-DSP 512-pt rFFT + sparse 32-band Mel + log → 61×32 int8 (~21.4 ms)
   ├── inference.cpp   : TFLite Micro + CMSIS-NN INT8 DS-CNN (18.1 KB Flash, 27.6 KB RAM, ~38.2 ms)
   └── led_ctrl.c      : Confidence-gated (≥ 0.75) onboard RGB LED control
```

---

## On-Chip Silicon Benchmark (TensorFlow/Keras vs. PyTorch)

Identical 5,286-parameter **DS-CNN** trained on 1,800 balanced clips (300/class across `blue`, `green`, `red`, `off`, `unknown`, `silence`) and evaluated on the held-out raw test split + FRDM-MCXN947 hardware:

| Metric | **TensorFlow / Keras (INT8)** *(Selected)* | PyTorch → ONNX → `onnx2tf` (INT8) |
| :--- | :---: | :---: |
| FP32 Test Accuracy | 89.95% | **90.48%** |
| **INT8 Test Accuracy** | **91.53%** | 88.89% |
| **INT8 Macro-F1** | **89.66%** | 85.24% |
| `.tflite` Flash Size | 18.10 KB | **17.45 KB** |
| **On-Chip Tensor Arena RAM** | **`27,636 B` (27.0 KB)** | `38,948 B` (38.0 KB — extra `PAD` op) |
| **On-Chip Inference (CMSIS-NN, `-O2`)** | **`38.2 ms`** *(471 ms w/o CMSIS-NN: **12.3× speedup**)* | `38.5 ms` |
| On-Chip DSP (`CMSIS-DSP` Log-Mel) | **`21.4 ms`** *(max error vs Python: `1.7e-5`)* | **`21.4 ms`** |
| Peak `main` Thread Stack | **`1,384 B`** *(measured via Thread Analyzer)* | `1,384 B` |

---

## Hardware & Toolchain
- **Board:** NXP FRDM-MCXN947 (`frdm_mcxn947/mcxn947/cpu0`)
- **RTOS & SDK:** Zephyr RTOS 4.5.0 + Zephyr SDK 1.0.1 + NXP LinkServer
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
│       ├── main.c                     # Live audio → DSP → inference → LED loop
│       ├── audio_source.h / .c        # UART IRQ + ring_buf framed PCM receiver
│       ├── dsp_features.h / .c        # CMSIS-DSP 512-pt rFFT + sparse Mel + INT8 quant
│       ├── inference.h / .cpp         # TFLite Micro + CMSIS-NN C++17 wrapper
│       └── led_ctrl.h / .c            # Stateless Devicetree RGB LED driver
└── ml/
    ├── config.json                    # Single source of truth for audio/DSP/class params
    ├── requirements.txt
    ├── scripts/
    │   ├── 01_record_words.py         # Custom 16 kHz voice recorder CLI
    │   ├── 02_prepare_dataset.py      # Speech Commands download + leakage-free split/augment
    │   ├── features.py                # Pure NumPy Log-Mel extractor (matches C CMSIS-DSP)
    │   ├── 04_train_tf.py             # Keras DS-CNN training + INT8 TFLite export
    │   ├── 05_train_torch.py          # PyTorch DS-CNN training + ONNX -> INT8 TFLite export
    │   └── 06_benchmark_export.py     # INT8 evaluation + auto-generation of C headers
    └── host/
        └── stream_audio.py            # Push-to-Talk PC mic / .wav streamer over USB serial
```

---

## Quickstart

### 1. Build & Flash Firmware (Zephyr)
```powershell
. "$HOME\.zinstaller\.venv\Scripts\Activate.ps1"
$env:PATH = "C:\nxp\LinkServer_26.5.59;" + $env:PATH
cd C:\zephyrproject

west build -b frdm_mcxn947/mcxn947/cpu0 <path-to-repo>\firmware -d C:\zephyr_builds\kws -p always
west flash -d C:\zephyr_builds\kws
```

### 2. Run Live Voice Control (PC → FRDM-MCXN947)
```powershell
. C:\venvs\kws-ml\Scripts\Activate.ps1

# Test with a single .wav clip:
python ml\host\stream_audio.py --port COMx --file ml\data\processed\test\red\red_0000.wav

# Live Push-to-Talk with PC microphone:
python ml\host\stream_audio.py --port COMx
```

---

## Roadmap
- [x] **Phase 0:** Zephyr setup & RGB LED Devicetree smoke test
- [x] **Phase 1:** Custom voice recording, Speech Commands dataset & Log-Mel features
- [x] **Phase 2:** DS-CNN training & INT8 quantization benchmark (TF/Keras vs. PyTorch)
- [x] **Phase 3:** On-MCU CMSIS-DSP feature extractor & Python-vs-C parity check (`1.7e-5`)
- [x] **Phase 4:** TFLite Micro + CMSIS-NN on-chip inference & RAM/latency benchmark (`38.2 ms`)
- [x] **Phase 5:** Live Push-to-Talk USB serial streaming & RGB LED control
- [ ] **Bonus A:** Continuous hands-free sliding-window streaming with majority-vote smoothing
- [ ] **Bonus B:** NXP eIQ Neutron NPU acceleration & CPU vs. NPU benchmark
- [ ] **Bonus C:** Hardware I2S/PDM MEMS microphone drop-in (`audio_source.c` swap)
