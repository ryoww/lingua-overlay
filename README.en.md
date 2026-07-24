# Lingua Overlay

English | [日本語](README.md)

Lingua Overlay is a desktop application that transcribes PC audio locally and displays translations in a transparent subtitle window.

It is built with Tauri 2, React, TypeScript, Rust, and Python 3.13. The project is under development.

## Overview

- Speech recognition and translation run in separate local workers.
- The source subtitle appears first; the same subtitle is updated when translation completes.
- The mock configuration runs without models.
- Real inference requires a device-specific build, a Python environment, and local models.

| Device | STT | Translation | Cargo feature |
|---|---|---|---|
| MacBook Air M1 | whisper.cpp Metal | CTranslate2 CPU / NLLB | `whisper-metal` |
| Windows Intel NPU / GPU | OpenVINO | CTranslate2 CPU / QuickMT | none |
| Windows RTX | whisper.cpp CUDA | CTranslate2 CUDA / NLLB | `whisper-cuda` |

See these documents for details:

- [Architecture](docs/en/architecture.md)
- [Development status](docs/en/status.md)
- [Current issues](docs/en/current-issues.md)
- [Improvement proposals](docs/en/improvements.md)
- [Inference worker specification](inference-worker/README.en.md)

## Demo

Real-time bidirectional translation from system audio.

<video controls playsinline width="100%">
  <source src="https://raw.githubusercontent.com/ryoww/lingua-overlay/main/mov/demo.mp4" type="video/mp4">
</video>

[Open the video file](https://github.com/ryoww/lingua-overlay/tree/main/mov)

## Build

### Common prerequisites

- Node.js 24.14.0
- pnpm 10.33.0
- Stable Rust
- Python 3.13 / uv

Windows also requires WebView2 Runtime and the MSVC C++ build environment. macOS requires Xcode Command Line Tools.

### Mock configuration

```powershell
volta install node@24.14.0
volta install pnpm@10.33.0
pnpm install --frozen-lockfile
pnpm tauri dev
```

### MacBook Air M1

After cloning, run this from the repository root:

```bash
git clone https://github.com/ryoww/lingua-overlay.git
cd lingua-overlay
bash scripts/build-macos-m1.sh
```

The script prepares dependencies and models, converts NLLB to CTranslate2 INT8, downloads the whisper.cpp model, and creates the Metal release executable.

See the [MacBook Air M1 build instructions](docs/en/build-macos-m1.md) for details.

### Windows

- [Windows Intel NPU build instructions](docs/en/build-windows-intel-npu.md)
- [Windows RTX build instructions](docs/en/build-windows-rtx.md)

Models are not tracked by Git. Prepare the models according to the build guide for the target device.

## Privacy

Recorded audio, transcription, and translation are processed in local processes.

The model-preparation scripts use the network only to obtain the specified Hugging Face models.

OpenVINO STT writes a temporary WAV for each utterance to the app cache and deletes it after the worker responds. Temporary files may remain after an abnormal exit.

Conversation history is not persisted.

## License

Original code in this repository is provided under the MIT License described in the root [LICENSE](LICENSE).

The MIT License does not apply to third-party works such as models, training data, converted models, or dependency libraries. Follow the license and terms of each distributor.

- [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M): CC BY-NC 4.0 (commercial use prohibited)
- [`quickmt/quickmt-ja-en`](https://huggingface.co/quickmt/quickmt-ja-en) / [`quickmt/quickmt-en-ja`](https://huggingface.co/quickmt/quickmt-en-ja): CC BY 4.0
- [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) and [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo): licenses listed in each model card
- GGML models from [`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp): license listed in the model card

This repository excludes `model/` through `.gitignore` and does not redistribute models. Check each model card and license when obtaining, converting, or using models.
