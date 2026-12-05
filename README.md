# FRDM-MCXN947 Audio Keyword Detector

End-to-end Edge AI keyword spotter (**"blue"**, **"green"**, **"red"**, **"off"**) running on the **NXP FRDM-MCXN947** with **Zephyr RTOS**, on-MCU **CMSIS-DSP** Log-Mel preprocessing, and **TensorFlow Lite for Microcontrollers (TFLM)** to control the onboard RGB LED.

## Hardware & Toolchain
- **Board:** NXP FRDM-MCXN947 (`frdm_mcxn947/mcxn947/cpu0`)
- **RTOS:** Zephyr RTOS 4.5.0 + Zephyr SDK 1.0.1 + NXP LinkServer
- **ML Stack:** Python 3.11 (`ml/requirements.txt`), benchmarking TensorFlow/Keras vs. PyTorch → INT8 `.tflite`

## Repository Layout
- `firmware/` — Freestanding Zephyr RTOS application (C/C++, Devicetree overlay, Kconfig)
- `ml/` — Shared audio/DSP contract (`config.json`), dataset scripts, training & host streaming tools

## Quickstart

### Firmware (Zephyr)
```powershell
west build -b frdm_mcxn947/mcxn947/cpu0 firmware -d C:\zephyr_builds\kws -p always
west flash -d C:\zephyr_builds\kws
```

### ML Environment
```powershell
py -3.11 -m venv C:\venvs\kws-ml
. C:\venvs\kws-ml\Scripts\Activate.ps1
pip install -r ml\requirements.txt
```

## Roadmap
- [x] **Phase 0:** Zephyr setup & RGB LED Devicetree smoke test
- [ ] **Phase 1:** Custom voice recording, Speech Commands dataset & Log-Mel features
- [ ] **Phase 2:** DS-CNN training & INT8 quantization benchmark (TF/Keras vs. PyTorch)
- [ ] **Phase 3:** On-MCU CMSIS-DSP feature extractor & Python-vs-C parity check
- [ ] **Phase 4:** TFLite Micro + CMSIS-NN offline inference on FRDM-MCXN947
- [ ] **Phase 5:** Live Push-to-Talk USB serial streaming & RGB LED control