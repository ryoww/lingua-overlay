# Lingua Overlay Architecture

English | [日本語](../architecture.md)

Lingua Overlay separates presentation, audio processing, execution control, and inference runtimes.

Tauri IPC and events connect the UI to the Rust core, while UTF-8 JSON Lines connect the Rust core to two Python workers.

## Components

```mermaid
flowchart TB
    subgraph UI["Tauri WebView"]
        Settings["React settings UI"]
        Overlay["React subtitle overlay"]
    end

    subgraph Core["Rust application core"]
        Commands["Tauri commands"]
        Config["Settings validation and persistence"]
        Hardware["Hardware detection"]
        Runtime["Generation and utterance ID management"]
        Audio["CPAL audio capture"]
        Processing["Mono conversion, 16 kHz conversion, Energy VAD"]
        STTQueue["STT latest-first queue"]
        TranslationQueue["Translation latest-first queue"]
        DirectWhisper["whisper.cpp direct engine"]
        SpeechAdapter["Speech worker adapter and temporary WAV"]
        STTResult["STT result"]
        TranslationAdapter["Translation worker adapter"]
    end

    subgraph SpeechWorker["Python Speech worker"]
        SpeechProtocol["JSON Lines protocol"]
        OpenVINO["OpenVINO Whisper"]
    end

    subgraph TranslationWorker["Python Translation worker"]
        TranslationProtocol["JSON Lines protocol"]
        CT2["CTranslate2"]
        NLLB["NLLB 600M"]
        QuickMT["QuickMT Japanese-English"]
    end

    Settings -->|commands| Commands
    Commands --> Config
    Commands --> Runtime
    Hardware --> Settings
    Audio --> Processing --> STTQueue
    STTQueue --> DirectWhisper
    STTQueue --> SpeechAdapter --> SpeechProtocol --> OpenVINO
    DirectWhisper --> STTResult
    OpenVINO --> STTResult
    STTResult -->|source text| Runtime
    STTResult -->|translation job| TranslationQueue
    TranslationQueue --> TranslationAdapter --> TranslationProtocol --> CT2
    CT2 --> NLLB
    CT2 --> QuickMT
    NLLB -->|translation| Runtime
    QuickMT -->|translation| Runtime
    Runtime -->|runtime-status| Settings
    Runtime -->|subtitle-update| Overlay
    Runtime -->|app-snapshot| Settings
    Config -->|settings.json| Disk[("OS app settings directory")]
    SpeechAdapter -->|temporary WAV| Cache[("OS app cache")]
```

The Speech worker and Translation worker are independent Python processes.

Even when one inference path is slow, requests and responses from the other path are not serialized through the same standard input/output stream.

## Real-audio processing

Real audio is processed in this order:

1. CPAL captures PCM from the microphone or default output device. Mixed input captures both through separate streams at the same time.
2. The Rust core converts each stream to mono and incrementally resamples it to 16 kHz; mixed input applies RMS-preserving gain to matching frames from both streams before mixing.
3. Energy VAD evaluates 20 ms frames and determines an audio segment including the speech boundaries.
4. The confirmed audio is added to the STT waiting queue.
5. The Speech engine returns text and the detected language.
6. The Rust core immediately publishes the source subtitle and STT RTF.
7. If translation is enabled, the same utterance is added to the translation waiting queue.
8. When the Translation worker returns, the translation text and translation time are added to the same subtitle.

If translation fails, the source subtitle shown in step 6 remains visible.

STT and translation already in progress are not forcibly interrupted.

## Latest-first queues

The STT and translation waiting queues each have a capacity of 4.

When a new item is added to a full queue, the oldest waiting item is removed and the newest item is retained.

An item currently being processed is not eligible for removal.

The queue depth shown on the diagnostics screen is the sum of the STT and translation waiting counts.

This prevents waiting items from growing without bound when inference is slower than input, but subtitles are not generated for discarded old utterances.

## Result consistency

The generation ID is updated whenever settings change and whenever a session starts.

Each utterance confirmed by STT receives an utterance ID.

Both IDs are checked when applying a result to subtitles. Results from before stopping, results produced under old settings, and translations for old utterances are discarded.

If a Python worker response ID does not match the current request, it is skipped and the worker continues waiting for the matching response.

## Warm-up

After settings are applied, the Speech engine and Translation engine warm up simultaneously on separate threads.

The runtime remains in `Loading` until both have completed.

If either fails, the runtime does not report success and follows the existing `Error` transition.

When stopping or changing settings, the app sends cancellation to both workers and terminates the child processes.

## STT engines

STT has two paths: a direct engine and a worker engine.

The direct engine loads GGML models directly through `whisper-rs`, enabled by Cargo features.

Only the backend enabled at build time can be selected from `whisper-cpu`, `whisper-metal`, and `whisper-cuda`.

The worker engine converts each utterance to a 16 kHz mono PCM WAV and passes it to OpenVINO Whisper in the Speech worker.

The OpenVINO devices selectable from Rust are Intel NPU and Intel GPU.

Whisper's language setting is currently `auto`; it is not limited to Japanese and English.

The Python worker also contains `openvino_cpu` and `faster_whisper_cuda`, but they are not currently connected to the Tauri settings UI or Rust backend enumeration.

## Translation engines

Translation uses CTranslate2 in the Translation worker and can select CPU or CUDA backends.

With NLLB 600M, Japanese is translated into English.

For non-Japanese input, the ISO code returned by Whisper is mapped to an NLLB source language and the supported language is translated into Japanese.

Input languages absent from the NLLB mapping and utterances without a detected language show only the source text and skip translation.

QuickMT translates Japanese to English and English to Japanese.

QuickMT supports only Japanese and English. For another detected language, the source text is retained and a translation error is shown in diagnostics.

QuickMT is the default preset for Intel NPU and Intel GPU. NLLB is the default for Mac M1 and RTX.

## Starting the Python workers

The app keeps an independent `WorkerClient` for Speech and Translation.

By default, it uses `inference-worker/.venv/Scripts/python.exe` and starts workers with `-E -s -m lingua_inference_worker.cli`.

`-E` ignores Python environment variables inherited from the parent process, and `-s` disables user site-packages.

At startup, `PYTHONHOME`, `PYTHONPATH`, `PYTHONSTARTUP`, and `VIRTUAL_ENV` are also removed.

On Windows, `CREATE_NO_WINDOW` is specified so that no terminal window is shown for each worker.

## Changing settings

**Apply changes** in the settings UI does more than save settings.

The Rust core switches settings in this order:

1. Validate the settings against the available hardware.
2. Check that models exist and that the Python worker backends are available, then prepare the new engines.
3. Stop active worker requests and the audio session.
4. Atomically save `settings.json` in the OS app settings directory.
5. Apply the new settings to runtime state.
6. Warm up STT and translation in parallel.
7. Transition to `Idle` after both succeed.

If model loading fails, the settings file is not updated.

## Windows and permissions

The normal settings window and transparent subtitle window are created as separate WebViews.

The subtitle window's Tauri capability is limited to event subscription and starting a drag.

While locked, the subtitle window cannot receive focus and pointer events pass through to the application behind it.

In edit mode, focus is enabled and the window can be moved from the header drag area.

The production CSP allows only its own resources, Tauri IPC, and the local asset protocol.

## Local data

Settings are stored as `settings.json` in the OS app settings directory.

Models are loaded from `model/` at the repository root by default.

Temporary WAV files used by OpenVINO STT are created in the OS app cache and removed after the worker request completes.

The app does not save audio, transcriptions, or translations as history files.
