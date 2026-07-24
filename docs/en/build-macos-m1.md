# Pull and build on MacBook Air M1

English | [日本語](../build-macos-m1.md)

This guide targets an Apple Silicon MacBook Air M1 running macOS 14.6 or later.
It uses the whisper.cpp Metal backend for STT and the CTranslate2 CPU backend for translation.

`model/` is not tracked by Git.
`git clone` and `git pull` do not obtain models, so prepare them on each machine.

## One-time setup

### Install development tools

Install Xcode Command Line Tools.

```bash
xcode-select -p || xcode-select --install
```

With [Homebrew](https://brew.sh/) installed, install CMake, LLVM, and uv.

```bash
brew install cmake llvm uv
```

Follow the official instructions for a [Node.js version manager (nvm, fnm, asdf, or similar)](https://nodejs.org/en/download/package-manager) and [Rust](https://www.rust-lang.org/tools/install).
Open a new terminal and enable Node.js 24.14.0 and pnpm 10.33.0 according to the instructions for your tools.

```bash
node --version  # v24.14.0
pnpm --version  # 10.33.0
rustup default stable
```

Allow whisper-rs bindgen to find Homebrew's libclang.

```bash
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
```

Add the same environment variable to your shell configuration because it is also needed in new terminals.

### Clone the repository

```bash
git clone https://github.com/ryoww/lingua-overlay.git
cd lingua-overlay
pnpm install --frozen-lockfile
```

To prepare dependencies and models and create the Metal-feature release build in one step, run this from the repository root:

```bash
bash scripts/build-macos-m1.sh
```

The script checks that Node.js, pnpm, Rust, uv, Homebrew LLVM, and Xcode Command Line Tools are already installed.
It converts NLLB to CTranslate2 INT8 and downloads `ggml-small-q5_1.bin` for whisper.cpp.
Existing models are reused after SHA-256 verification.

The Python worker uses Python 3.13.

```bash
cd inference-worker
uv sync --locked --extra translation
cd ..
```

## Prepare models

If you ran the script above, the NLLB conversion and Whisper model download in this section are already complete.
Use the following steps when preparing the models manually.

The required layout is:

```text
model/
├── nllb-200-distilled-600M-ct2/
└── whisper/
    └── ggml-small-q5_1.bin
```

### Convert NLLB

Check for an existing model first.

```bash
find model/nllb-200-distilled-600M-ct2 -maxdepth 1 -type f -print 2>/dev/null
```

Convert only when the model is missing.

```bash
cd inference-worker
uv sync --locked --group model-prep
uv run --no-sync python scripts/prepare_models.py nllb --dry-run
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
uv sync --locked --extra translation
cd ..
```

`model-prep` includes PyTorch, which is needed only during conversion.
After conversion, always switch back to the `translation` extra used on the Mac.

The script stops when the output directory is not empty.
The normal procedure does not use `--force`.

### Place the Whisper model

Obtain a whisper.cpp-compatible `ggml-small-q5_1.bin`, or copy it from another machine.

```bash
mkdir -p model/whisper
cp -n "/path/to/ggml-small-q5_1.bin" model/whisper/
test -s model/whisper/ggml-small-q5_1.bin
```

The `-n` flag prevents overwriting an existing file.
The [official whisper.cpp model repository](https://huggingface.co/ggerganov/whisper.cpp) is one possible source.

## Validate before building

```bash
pnpm typecheck
pnpm test
pnpm build

cd inference-worker
uv run --no-sync python -m unittest discover -s tests -v
cd ..

cargo fmt --manifest-path src-tauri/Cargo.toml --all --check
cargo test --manifest-path src-tauri/Cargo.toml --features whisper-metal
cargo check --manifest-path src-tauri/Cargo.toml --features whisper-metal
```

## Start development mode

```bash
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
pnpm tauri dev --features whisper-metal
```

In the settings UI, choose **M1 Air · Balanced** and press **Apply changes**.

The selected configuration is:

```text
STT: whisper_cpp_metal
STT model: ./model/whisper/ggml-small-q5_1.bin
Translation: ctranslate2_cpu
Translation model: ./model/nllb-200-distilled-600M-ct2
```

## Check real audio

Start with microphone input and speak short sentences in Japanese and English.

Check the following:

- The source text appears after the utterance ends.
- Japanese is translated to English and English to Japanese.
- STT RTF, translation time, and queue depth update in diagnostics.
- No stale inference result is added to subtitles after stopping.

Allow microphone access on the first launch.
To use system audio, allow system-audio recording in macOS privacy settings.

The CoreAudio loopback implementation has not been verified on a physical Mac.
Play known audio and confirm on the device that subtitles update.

## Build the release executable

The current process creates only a release executable, not an installer.

```bash
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
pnpm tauri build --no-bundle --features whisper-metal
```

The output is:

```text
src-tauri/target/release/lingua-overlay
```

This executable references the Python worker, virtual environment, and models in the repository.
Copying only the executable elsewhere does not create a working real-inference environment.

## Pull updates after the first build

Check the working state before pulling.

```bash
cd /path/to/lingua-overlay
git status --short
```

If there is output, do not pull. Inspect the changes and commit or set them aside yourself.
Update only after the working tree is safe.

```bash
git pull --ff-only origin main
pnpm install --frozen-lockfile

cd inference-worker
uv sync --locked --extra translation
cd ..
```

Do not use `git reset --hard` or delete existing models as part of the update procedure.
Models are not pulled from Git, so confirm that they still exist after updating.

```bash
test -s model/whisper/ggml-small-q5_1.bin
find model/nllb-200-distilled-600M-ct2 -maxdepth 1 -type f -print
```

The short post-update check is:

```bash
pnpm typecheck
pnpm test

cd inference-worker
uv run --no-sync python -m unittest discover -s tests -v
cd ..

cargo check --manifest-path src-tauri/Cargo.toml --features whisper-metal
pnpm tauri build --no-bundle --features whisper-metal
```

## Troubleshooting

### libclang cannot be found

```bash
brew --prefix llvm
ls "$(brew --prefix llvm)/lib/libclang.dylib"
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
```

### CTranslate2 is unavailable

Synchronize the runtime extra again and inspect the worker probe result.

```bash
cd inference-worker
uv sync --locked --extra translation
printf '%s\n' '{"id":"probe-1","method":"probe","params":{}}' | uv run --no-sync lingua-inference-worker
```

A plain `uv run` may synchronize the environment without extras.
Use `--no-sync` with commands that must use the already synchronized environment.

### A model cannot be found

```bash
test -s model/whisper/ggml-small-q5_1.bin
find model/nllb-200-distilled-600M-ct2 -maxdepth 1 -type f -print
```

Match the default paths, including filename case.

### System audio cannot be captured

Check that macOS is 14.6 or later, system-audio recording permission is granted, and the default output device is correct.
If capture still fails after granting permission, isolate the pipeline with microphone input.

## Official references

- [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/)
- [Node.js version management](https://nodejs.org/en/download/package-manager)
- [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
- [Install Rust](https://www.rust-lang.org/tools/install)
- [whisper.cpp model documentation](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md)
