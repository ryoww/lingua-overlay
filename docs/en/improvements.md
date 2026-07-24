# Improvement Proposals

English | [日本語](../improvements.md)

This document organizes improvements found by reading the repository, with priority and rough effort estimates.
The scope is the source code as of 2026-07-24. It records unfinished proposals and completed items that should remain visible in the project history.

Items already listed as known unimplemented work in [development status](status.md) are separated from new findings in the code because they have different characteristics.

Rough effort uses three levels:

- **S**: half a day or less
- **M**: several days
- **L**: one week or more

## Summary

| # | Improvement | Category | Priority | Effort |
|---|---|---|---|---|
| 1 | Set up CI | Developer experience | High | M |
| 2 | Refine engine-preparation cache keys | Performance | High | S |
| 3 | Centralize the language map | Maintainability | High | M |
| 4 | Clean up leftover temporary WAV files | Privacy | High | S |
| 5 | Add logging to the Rust core | Operations | Medium | M |
| 6 | Persist Python-worker diagnostics | Operations | High | M |
| 7 | Add a settings-file version number | Maintainability | Medium | S |
| 8 | Split `App.tsx` | Maintainability | Medium | M |
| 9 | Make static analysis permanent | Developer experience | Medium | M |
| 10 | Structure error types | Maintainability | Low | M |
| 11 | Implement physical-device benchmarks | Verification | High | M |
| 12 | Connect subtitle-position presets | Feature | Medium | S |
| 13 | Evaluate replacing VAD | Quality | Medium | M |
| 14 | Add partial text for real audio | Feature | Medium | L |
| 15 | Mix input sources | Completed | — | — |
| 16 | Design the distribution format | Distribution | Low | L |

Items 1–10 are new findings from the code. Items 11–14 and 16 remain unfinished; item 15 is retained as a completed feature record.

## New findings from the code

### 1. Set up CI

The repository has three groups of automated tests (Vitest, `cargo test`, and Python unittest), but there is no `.github/` directory, so execution is left to each developer.
With three languages, it is easy to change the frontend and forget to run the Rust tests.

Run three groups in GitHub Actions: `pnpm typecheck` and `pnpm test`; `cargo fmt --check` and `cargo test`; and `uv sync --locked` plus unittest.
Whisper-related features require unusual build dependencies such as CUDA Toolkit and libclang, so even a featureless `cargo check` would catch omissions initially.
Adding a macOS runner would also allow `whisper-metal` `cargo check`.

### 2. Refine engine-preparation cache keys

`AppState::prepare` in `src-tauri/src/commands.rs` decides whether to reuse the previously prepared engines by comparing the entire `AppSettings` value.
`AppSettings` also contains subtitle display settings such as retention time and opacity. Applying a display-only change therefore invalidates the cache and rebuilds the STT and translation engines.
For the whisper.cpp direct engine, that reloads the GGML model, causing several seconds of waiting and a temporary memory increase for large models.

Limit the cache comparison to the `speech` and `translation` fields.

### 3. Centralize the language map

The language map used to determine translation direction is defined separately in Rust (`nllb_source_code` in `engines.rs`) and Python (`_LANGUAGES` in `languages.py`).
Adding a language requires updating both, and updating only one can produce a mismatch where the worker accepts a language but Rust skips translation.

Centralize the map in one place.
Two candidates are:

- **Worker probe**: include the supported language map in the worker's `probe` response and fetch it from Rust at startup.
- **Shared file**: put one language-table JSON file in the repository and load it from both Rust and Python.

Because whisper.cpp's direct engine can run without a worker, the worker-probe approach makes the language-map path depend on the configuration.
The shared-file approach is preferable.

### 4. Clean up leftover temporary WAV files

Worker-based STT writes a temporary WAV to the app cache for each utterance and deletes it after the response (`TemporaryWav` in `engines.rs`).
The README already documents that an abnormal exit can leave files behind.
These files are recordings themselves, so a shared machine can retain unintended audio.

File names use `utterance-<process ID>-<time>.wav`, which allows files belonging to dead processes to be identified mechanically.
Scan the temporary-audio directory at app startup and delete leftovers from other processes.

### 5. Add logging to the Rust core

`src-tauri/Cargo.toml` has no `log` or `tracing` crate, so the Rust core does not record internal runtime state.
When verifying the untested physical-machine conditions in [development status](status.md), STT RTF and worker-response timelines are available only as momentary screen values, making it impossible to reconstruct what happened afterward.

Add `tracing`, defaulting to stderr only, with file output as an opt-in setting.
Do not log transcription or translation text so the current privacy policy remains intact.

### 6. Persist Python-worker diagnostics

Python workers write diagnostic logs to standard error, but there is no persistent log available after the app exits.

Speech and Translation are now separate workers, and old responses with mismatched IDs are skipped.

This prevents incorrect subtitle overwrites, but if a worker exits or a startup problem such as `0xc0000142` recurs, the timeline immediately before failure is difficult to reconstruct from the UI alone.

Record worker type, process ID, request ID, method, start time, end time, and exit code in a structured form.
Do not include audio, transcription, or translation text. By default, use a local file with a size limit.

### 7. Add a settings-file version number

`AppSettings` has no field identifying the schema version.
Compatibility with old formats is handled by field-specific deserialization, such as mapping the old translation-timing value `clause` to `utterance_end`.
As compatibility cases grow, it becomes harder to see which version is being migrated to which.

Add a `version` field to `settings.json` and consolidate migrations into one function branching on the version.

### 8. Split `App.tsx`

`src/App.tsx` is a single 601-line file containing the settings UI, subtitle overlay, diagnostics, and label dictionary.
Even changing only the overlay appearance requires editing the same file as the settings UI, making the change surface hard to understand.

Split view-level components (settings and overlay), the label dictionary, and display formatters into separate files.
This can be done as a behavior-preserving refactor while keeping the existing tests.

### 9. Make static analysis permanent

All three languages currently rely on review to catch machine-detectable issues.

- **TypeScript**: `package.json` has no linter such as ESLint.
- **Rust**: clippy is not included in the validation commands in `CLAUDE.md`.
- **Python**: there is no ruff or mypy configuration.

Introduce ESLint (or Biome), `cargo clippy -- -D warnings`, ruff, and mypy, then add them to the validation commands in `CLAUDE.md` and to CI (item 1).

### 10. Structure error types

The Rust engine layer propagates failures as `Result<_, String>`, then repackages them as `CommandError` codes such as `apply_failed` at the Tauri command boundary.
String errors do not retain the originating layer, making it difficult to identify whether a screen message came from settings, a model, or a worker.
The mapping between `CommandError` codes and stable worker error codes such as `backend_unavailable` is also undocumented.

Define engine-layer error types with `thiserror` and add an error-code mapping to the docs.

## Priority for existing unimplemented work

The following priorities are proposed for the unimplemented items in [development status](status.md), based on their impact on sequencing.

### 11. Implement physical-device benchmarks (high priority)

Configuration tests are currently mock-only, and selecting a real backend returns an error that audio samples are not implemented.
Resolving the untested physical-machine conditions requires reproducible measurements with the same audio, so this should precede other physical-device improvements.
Prepare licensed Japanese-English sample audio of a few dozen seconds and extend `run_benchmark` to real inference.

### 12. Connect subtitle-position presets (medium priority)

Position settings are saved but do not affect the displayed position.
Because the setting exists in the UI, no effect looks like a broken feature to users.
The implementation scope is relatively small, so it can be closed early.

### 13. Evaluate replacing VAD (medium priority)

The current VAD segments speech with an energy threshold over 20 ms frames.
Energy thresholds are weak against constant noise and music; over-segmentation and over-joining directly reduce subtitle quality by breaking translation units.
Start by comparing the current VAD with a model-based VAD such as Silero VAD, which can run on CPU through ONNX.

### 14. Add partial text for real audio (medium priority)

During speech, the UI shows a fixed **Recognizing** status, and the STT result appears only after the utterance ends.
Long utterances therefore produce subtitles several seconds late, affecting the perceived real-time behavior.
Both the direct and worker engines need streaming support, so the effort is substantial.

### 15. Mix input sources (implemented; historical record)

When mixed input is selected, the app captures the configured microphone and the default system output through separate CPAL streams, resamples both to 16 kHz, and applies RMS-preserving gain before mixing. This is available where Windows WASAPI loopback or macOS 14.6+ CoreAudio loopback is available.

### 16. Design the distribution format (low priority; high during distribution)

Tauri bundling is disabled, and models and workers are expected at the repository root.
When run outside the repository, `discover_repo_root` falls back to the current directory, so a distributed executable alone cannot find models.
When distribution begins, design bundling, OS app-data model locations, and code signing together.

## Considered and deferred

- **UI localization**: the target users are assumed to be Japanese speakers.
- **A numeric coverage target**: it conflicts with the testing policy of avoiding meaningless coverage chasing.
- **Automated E2E tests**: possible with `tauri-driver`, but revisit after CI (item 1) is stable.
