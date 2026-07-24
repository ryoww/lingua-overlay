# Current Issues

English | [日本語](../current-issues.md)

Last updated: 2026-07-19

This document records issues confirmed on a physical Windows Intel Core Ultra 7 155U machine and constraints visible from the source code.
An item fixed in code remains **needs verification** until it has been confirmed not to recur on a physical machine.

## Current assessment

On Intel PCs, the main configuration under test is OpenVINO Whisper with QuickMT.
QuickMT reduced translation time, but STT latency, language-range mismatch, and total latency during continuous audio remain unresolved.

The running app has one Python worker for speech recognition and one for translation as child processes of the main app.
At the time of inspection, there were no orphaned workers left over from an earlier app instance.

## Priority

| Priority | Criteria |
|---|---|
| P0 | The app or inference worker cannot start. |
| P1 | Subtitles do not keep up in real time, translation fails, or input is missed. |
| P2 | A workaround exists, but diagnostics or distribution is impaired. |

## Unresolved issues

### STT processing time

**Priority**: P1

STT RTF `10.78` was observed in the diagnostics screen.
When RTF is greater than 1, recognition takes longer than the audio itself, so latency accumulates during continuous speech.

Separating STT and translation workers reduces display stalls caused by waiting for translation.
It does not shorten Whisper inference, so the RTF issue remains.

The completion condition is to measure utterance duration and STT execution time using `C:\Users\ryo\Videos\jobs.mp4`, then either reduce RTF to a practical range or define the device conditions under which the configuration is supported.

### Language range of Whisper and translation models

**Priority**: P1

Whisper is not limited to Japanese and English in the Intel, RTX, or Mac configurations.
No language restriction is passed to OpenVINO Whisper, and whisper.cpp also uses automatic detection.

However, the Intel NPU and Intel GPU presets select the Japanese-English-only QuickMT model for translation.
When Whisper detects Chinese, Korean, or another language, QuickMT cannot translate it.

The policy for this mismatch has not been decided.
Options are to restrict Whisper detection to Japanese and English, switch to NLLB only for non-Japanese/non-English input, or clearly tell the user that translation is unavailable.

### Overall evaluation with continuous audio

**Priority**: P1

QuickMT and NLLB were compared with isolated short-sentence inference.
The end-to-end measurement of audio capture, utterance segmentation, STT, translation, and subtitle display using `jobs.mp4` is not complete.

The overall evaluation must record STT RTF, translation time, time until subtitle display, queue depth, discarded utterance count, and translation text from the same input.

### Microphone input identification

**Priority**: P2

Windows recognizes the Intel Smart Sound digital microphone as a normal device.
The app displayed `LISTENING` and recognition subtitles, so some audio input is being processed.

That alone cannot distinguish microphone input from system audio.
Diagnostics should show the input source name, volume level, and the time the last audio frame was received.

### Worker failure display

Python startup failures appear as a Windows dialog or an abstract worker error.
The current diagnostics screen does not show the exit code, startup path, or standard error.

The completion condition is to show the exit code and a standard-error summary sufficient for the user to identify the cause from the settings screen.

## Fixed, pending verification

### Python worker startup failure

`python.exe` was observed failing to start with `0xc0000142`.
The release build now clears `PYTHONHOME`, `PYTHONPATH`, `PYTHONSTARTUP`, and `VIRTUAL_ENV` inherited from the parent and starts Python with `-E -s`.

A standalone test started successfully with a broken `PYTHONHOME`.
Physical-machine verification is still needed to confirm that neither **Test configuration** nor **Start** produces an OS error dialog.

### Python console windows

Starting the Speech and Translation workers with `python.exe` caused a Windows Terminal window to appear for each worker.
The fix passes Windows `CREATE_NO_WINDOW` while preserving the standard input/output pipes.

Start configuration testing and subtitle processing with a new release executable and confirm that no additional terminals appear.

### Response ID mismatch

After cancellation or restart, an old worker response could arrive before the next request.
The code now discards old numeric request IDs and processes only a response matching the current request ID.

Confirm that `expected=rust-*` versus `actual=rust-*` mismatch errors do not recur during continuous speech.

### OPUS-MT translation quality

OPUS-MT produced unacceptable subtitle translations in both Japanese-to-English and English-to-Japanese directions.
It was removed from the normal model choices, and saved OPUS-MT settings now migrate to NLLB.

## Translation model comparison

| Model | Japanese to English | English to Japanese | Coverage | Current role |
|---|---:|---:|---|---|
| NLLB-200 distilled 600M | 653 ms | 487 ms | Multilingual | Slow on Intel CPU; default on Mac and RTX. |
| QuickMT | 98 ms | 83 ms | Japanese and English | Default on Intel NPU and Intel GPU. |

Measurements used a Core Ultra 7 155U, CTranslate2 CPU, INT8, beam size 1, and a short subtitle-like sentence after warm-up.
Initial inference also includes model loading time.
The Japanese-English and English-Japanese QuickMT models use about 809 MB combined.

Saved settings are not rewritten when only preset defaults change.
To apply the QuickMT default, select the Intel preset again and apply the settings.

## Language range by PC

| Configuration | Whisper | Default translation | Actual language range |
|---|---|---|---|
| Intel NPU | Multilingual automatic detection | QuickMT | Translation is Japanese and English only. |
| Intel GPU | Multilingual automatic detection | QuickMT | Translation is Japanese and English only. |
| Mac M1 | Multilingual automatic detection | NLLB | NLLB-supported languages to Japanese, or Japanese to English. |
| RTX | Multilingual automatic detection | NLLB | NLLB-supported languages to Japanese, or Japanese to English. |
| Custom | Depends on settings | Depends on settings | Determined by the selected translation model. |

The PC type does not directly determine language coverage.
The current presets choose the translation model, which is why only Intel defaults are Japanese-English-only.

## Design constraints

- To prioritize real-time behavior, old unprocessed utterances are discarded when an STT or translation waiting queue is full.
- STT and translation run in separate Python processes, so memory use is higher than with sequential processing.
- The release executable is not a standalone distribution and requires `model/` and `inference-worker/.venv/` in the repository.
- An executable built without the custom protocol opens `localhost` instead of the embedded UI.
- OpenVINO performance and stability depend on Intel GPU or NPU drivers and converted models.
- Audio, transcriptions, and translations are not persisted as history.

## Next verification steps

1. Confirm with a new release executable that `0xc0000142` and console windows do not recur.
2. Explicitly select the microphone in audio settings and confirm that the input source matches the recognition result.
3. Select QuickMT, play `jobs.mp4`, and record STT RTF, translation time, subtitle display time, and queue depth.
4. Process the same input with NLLB and compare speed and translation text.
5. Feed non-Japanese/non-English audio into the QuickMT configuration and decide the language-range policy.
