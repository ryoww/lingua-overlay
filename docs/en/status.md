# Development Status

English | [日本語](../status.md)

This document distinguishes implemented features, conditionally working features, and unimplemented features.

The source-code snapshot is from 2026-07-24.

See [current issues](current-issues.md) for performance and failures checked on physical machines.

## Runtime paths

| Item | Status | Current behavior |
|---|---|---|
| Settings UI | Implemented | Shows hardware information, backends, models, devices, compute precision, and diagnostics. |
| Mock session | Implemented | Checks Japanese-English subtitle updates without models or audio devices. |
| Microphone input | Implemented | Opens the OS default input device through CPAL. |
| Windows system audio | Implemented | Opens the OS default output device through WASAPI loopback. |
| macOS system audio | Conditional | Targets macOS 14.6 or later and requires system-audio recording permission. |
| Mixed input | Implemented (conditional) | On Windows or macOS 14.6+, captures the microphone and default system output as separate streams, resamples them to 16 kHz, and mixes them with RMS-preserving headroom. |
| Audio preprocessing | Implemented | Mono conversion, resampling to 16 kHz, and Energy VAD. |
| Partial speech text | Not implemented | Shows **Recognizing** during speech and commits STT after the utterance ends. |
| Separate STT and translation | Implemented | Uses independent waiting queues, execution threads, and Python workers. |
| Source text first | Implemented | Shows source text when STT completes and updates the same subtitle after translation. |
| Latest-first queue | Implemented | Each queue has capacity 4 and removes the oldest waiting item when full. |
| Result generation management | Implemented | Discards old results whose generation or utterance ID does not match. |
| Parallel warm-up | Implemented | Warms up STT and translation simultaneously on separate threads. |
| whisper.cpp | Conditional | Works in a build with the matching Cargo feature and GGML model. |
| OpenVINO Whisper | Conditional | Requires the Python `openvino` extra, converted models, and a compatible Intel NPU or Intel GPU. |
| NLLB translation | Conditional | Requires a converted CTranslate2 NLLB model and the `translation` extra. |
| QuickMT translation | Conditional | Japanese-English or English-Japanese only; requires two CTranslate2 models and the `translation` extra. |
| CUDA real inference on RTX 4060 Ti | Verified on physical machine | Confirmed with CUDA Toolkit 12.8, whisper.cpp CUDA, CTranslate2 CUDA, GGML, and NLLB models. |
| QuickMT on Intel Core Ultra 7 155U | Verified on physical machine | Confirmed CTranslate2 CPU, INT8, beam size 1: 98 ms Japanese-English and 83 ms English-Japanese after warm-up. |
| Translation timing | Utterance end only | Translates after VAD confirms the end of speech and STT completes. |
| Transparent overlay | Implemented | Always on top, click-through, and drag-to-move in edit mode. |
| Global shortcuts | Implemented | Toggles start/stop, lock, and visibility. |
| Settings persistence | Implemented | Atomically saves JSON in the OS app settings directory. |
| Conversation history | Not implemented | Transcription and translation are not saved as history. |
| Installer | Not implemented | Tauri bundling is disabled. |

## Language handling

Whisper uses multilingual automatic detection in all presets.

There is no implementation that limits candidates to Japanese and English.

Translatable languages depend on the selected model.

| Translation model | Japanese input | English input | Other input |
|---|---|---|---|
| QuickMT | Translate to English | Translate to Japanese | Keep source text without translating and show an error in diagnostics. |
| NLLB 600M | Translate to English | Translate to Japanese | Translate to Japanese when the language is supported. |

For NLLB, the ISO code returned by Whisper is mapped to an NLLB source language.

Languages absent from the map and utterances without a detected language show only the source text and skip translation.

When QuickMT detects anything other than English or Japanese, a translation failure does not remove the source subtitle.

## Manual settings and presets

The settings UI disables backends that cannot be detected on the device.

The user chooses the model and compute precision. **Apply changes** validates the model path and runtime availability.

whisper.cpp loads the model when settings are applied; OpenVINO and CTranslate2 load the model body during warm-up.

OpenVINO precision is determined by the converted model, so the settings UI shows **Determined by converted model**.

The **Auto** preset currently selects the mock configuration.

Automatic selection of a real model based on hardware is not implemented.

### MacBook Air M1 16 GB

| Item | Setting |
|---|---|
| Preset | `m1_balanced` |
| STT | `whisper_cpp_metal`, `whisper-small` |
| STT model path | `./model/whisper/ggml-small-q5_1.bin` |
| Translation | `ctranslate2_cpu`, NLLB 600M, INT8 |
| Translation model path | `./model/nllb-200-distilled-600M-ct2` |
| Cargo feature | `whisper-metal` |

### Windows with Intel NPU

| Item | Setting |
|---|---|
| Preset | `intel_npu_balanced` |
| STT | `openvino_npu`, `whisper-small` |
| STT model path | `./model/whisper-small-openvino` |
| Translation | `ctranslate2_cpu`, QuickMT, INT8 |
| Translation model path | `./model/quickmt-ja-en-ct2` |
| Cargo feature | none |

### Windows with Intel GPU

| Item | Setting |
|---|---|
| Preset | `intel_gpu_balanced` |
| STT | `openvino_gpu`, `whisper-small` |
| STT model path | `./model/whisper-small-openvino` |
| Translation | `ctranslate2_cpu`, QuickMT, INT8 |
| Translation model path | `./model/quickmt-ja-en-ct2` |
| Cargo feature | none |

### Windows with RTX 4060 Ti

| Item | Setting |
|---|---|
| Preset | `rtx_quality` |
| STT | `whisper_cpp_cuda`, `whisper-large-v3-turbo` |
| STT model path | `./model/whisper/ggml-large-v3-turbo.bin` |
| Translation | `ctranslate2_cuda`, NLLB 600M, float16 |
| Translation model path | `./model/nllb-200-distilled-600M-ct2` |
| Cargo feature | `whisper-cuda` |

Existing settings files are not automatically overwritten when preset defaults change.

To switch a saved Intel NLLB configuration to QuickMT, select the Intel preset again and press **Apply changes**.

## Settings constraints

Translation timing can only be set to utterance end.

If an older settings file still contains `clause`, `sentence`, or `manual`, it is normalized to `utterance_end` when loaded.

Subtitle retention time, background opacity, text scale, source-line count, and translation-line count affect the subtitle display.

Subtitle-position values are saved but are not connected to position presets.

OpenVINO CPU STT and faster-whisper CUDA STT are implemented in the Python worker, but cannot currently be selected from the Rust backends or settings UI.

Configuration tests are mock-only.

Measure real-backend performance with session STT RTF, translation time, and queue depth.

Python worker requests are cancelled by terminating child processes on stop or settings change.

Native whisper.cpp inference cannot be interrupted partway through, so stopping may wait for the current utterance to finish.

## Untested physical-machine conditions

- Metal builds and long-running behavior on MacBook Air M1.
- The combination of Intel NPU drivers and OpenVINO 2026.2 series.
- The first-run permission flow for system-audio capture on Windows and macOS.
- Reproducible end-to-end measurement from audio capture to subtitle update using `C:\Users\ryo\Videos\jobs.mp4`.
- Utterance segmentation, language detection, and translation quality in real conversations.

On each device, use the same audio and record STT RTF, translation time, queue depth, and memory usage.

## Overlay controls

| Action | Windows | macOS |
|---|---|---|
| Start and stop | `Ctrl+Shift+T` | `Command+Shift+T` |
| Toggle lock | `Ctrl+Shift+L` | `Command+Shift+L` |
| Toggle visibility | `Ctrl+Shift+H` | `Command+Shift+H` |

Closing the settings window hides the app in the system tray. To exit, choose **Exit** from the system tray.
