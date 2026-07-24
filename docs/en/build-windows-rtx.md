# Real-inference build for Windows RTX

English | [日本語](../build-windows-rtx.md)

This guide is for using whisper.cpp CUDA and CTranslate2 CUDA on a Windows PC with an NVIDIA GPU.
The current validation target is an RTX 4060 Ti 16 GB, Windows 11, and Python 3.13.
The generated executable does not include models or the Python worker, so keep the repository layout intact when launching it.

## Required software

Prepare the following development environment:

- Visual Studio Build Tools with the Desktop development with C++ workload and Windows SDK.
- Microsoft Edge WebView2 Runtime.
- The stable MSVC toolchain installed through rustup.
- Volta, Node.js 24.14.0, and pnpm 10.33.0.
- uv 0.11 or later.
- NVIDIA driver and CUDA Toolkit 12.x.
- LLVM's `libclang.dll`.

CTranslate2 Windows GPU wheels require CUDA 12.x.
This environment used CUDA Toolkit 12.8.
The whisper-rs CUDA build uses bindgen and therefore also requires LLVM's `libclang.dll`.

Example installation with administrator privileges:

```powershell
winget install --id Nvidia.CUDA --version 12.8 --exact --source winget
winget install --id LLVM.LLVM --exact --source winget
```

Open a new PowerShell and verify:

```powershell
nvcc --version
Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cublas64_12.dll"
Test-Path "C:\Program Files\LLVM\bin\libclang.dll"
nvidia-smi
```

## Update the repository

Allow only fast-forward updates after confirming there are no local changes.

```powershell
cd C:\path\to\lingua-overlay
git status --short
git pull --ff-only origin main
pnpm install --frozen-lockfile
```

If `git status --short` has output, do not pull. Inspect the changes first.

## Prepare the Python worker

Synchronize conversion and runtime dependencies separately.

```powershell
cd inference-worker
uv sync --locked --group model-prep
```

Convert NLLB to CTranslate2 INT8:

```powershell
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
```

After conversion, switch back to only the runtime `translation` extra:

```powershell
uv sync --locked --extra translation
```

Check the runtime probe:

```powershell
'{"id":"probe-rtx","method":"probe","params":{}}' | uv run --no-sync lingua-inference-worker
```

Verify:

```text
devices.cuda.count >= 1
backends.ctranslate2_cuda.available == true
backends.ctranslate2_cpu.available == true
```

## Place the Whisper model

Place the following file at the repository root:

```text
model/whisper/ggml-large-v3-turbo.bin
```

Use a model obtained from a whisper.cpp-compatible distributor.
For example, verify its SHA-256 after downloading:

```powershell
Get-FileHash .\model\whisper\ggml-large-v3-turbo.bin -Algorithm SHA256
```

## Build the CUDA executable

The included script automatically detects CUDA Toolkit and LLVM.

```powershell
cd ..
.\scripts\build-windows-exe.ps1 -Features whisper-cuda
```

Specify paths explicitly if automatic detection fails:

```powershell
.\scripts\build-windows-exe.ps1 -Features whisper-cuda -CudaPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" -LibClangPath "C:\Program Files\LLVM\bin"
```

The output is:

```text
src-tauri\target\release\lingua-overlay.exe
```

The executable references `model` and `inference-worker/.venv` at the repository root at runtime.
Copying only the executable to another folder does not support real inference.

## Start real inference in the app

Launch the executable from the repository root:

```powershell
.\src-tauri\target\release\lingua-overlay.exe
```

Choose this configuration in the settings UI:

```text
Preset: RTX · Quality
STT: whisper.cpp / CUDA / large-v3-turbo
Translation: CTranslate2 / CUDA / NLLB-200 distilled-600M / float16
Audio input: microphone or system audio
```

Press **Apply changes**, then **Start**.
The first model load takes time; do not stop until subtitles appear.

## Real-inference smoke tests

The repository includes a Rust smoke test that loads a GGML Whisper model directly.
Prepare a 16 kHz, mono, 16-bit PCM WAV and run:

```powershell
cd C:\path\to\lingua-overlay
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:CUDA_PATH = $cuda
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
$env:Path = "$cuda\bin;$cuda\lib\x64;C:\Program Files\LLVM\bin;$env:Path"
cargo run --manifest-path src-tauri/Cargo.toml --example whisper_smoke --features whisper-cuda -- .\model\whisper\ggml-large-v3-turbo.bin .\.cache\whisper-smoke-16k.wav
```

On success, output includes `language=Some("en")` and `text=...`.
This test checks only CUDA model loading and real Whisper inference, without using the app's audio devices.

Check real translation inference with:

```powershell
cd inference-worker
$request = '{"id":"translate-rtx","method":"translate","params":{"text":"Hello, how are you?","sourceLanguage":"en","targetLanguage":"ja","backend":"ctranslate2_cuda","modelPath":"model\\nllb-200-distilled-600M-ct2","computeType":"float16","beamSize":1}}'
$request | uv run --no-sync lingua-inference-worker
```

GPU translation is running when the response has `ok: true` and `backend: ctranslate2_cuda`.

## Troubleshooting

### `cublas64_12.dll` is not found

Check that the CUDA Toolkit 12.x `bin` directory is on the current process's `PATH`.
Open a new PowerShell or set `env:Path` as shown above before starting the worker.

### Unable to find libclang

Set `LIBCLANG_PATH` to the directory containing `libclang.dll`.

```powershell
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
```

### The whisper-cuda Cargo build fails

Check CUDA Toolkit, Visual Studio C++, LLVM, and Windows SDK in that order.
Use `cargo check --manifest-path src-tauri/Cargo.toml --features whisper-cuda` to isolate the cause before building the executable.

### A model cannot be found

The app searches from the current directory and executable ancestors for a repository root containing `inference-worker/pyproject.toml`.
Do not move the executable outside the repository without `model` and `inference-worker`; launch it with that layout intact.

## Verified physical-machine results

The following have been verified on an RTX 4060 Ti 16 GB:

- The whisper-cuda Cargo build succeeds with CUDA Toolkit 12.8.
- `ggml-large-v3-turbo.bin` can be loaded on CUDA.
- English audio generated with TTS can be transcribed with Whisper CUDA.
- NLLB-200 distilled-600M INT8 can be translated with CTranslate2 CUDA.
- `src-tauri\target\release\lingua-overlay.exe` starts.

For MacBook Air M1 and Intel NPU PCs, perform model conversion and physical-machine probes using the guides for those operating systems.

## Official references

- [CTranslate2 installation](https://opennmt.net/CTranslate2/installation.html)
- [CTranslate2 hardware support](https://opennmt.net/CTranslate2/hardware_support.html)
- [CUDA Toolkit downloads](https://developer.nvidia.com/cuda-downloads)
- [LLVM releases](https://github.com/llvm/llvm-project/releases)
