# Build for Windows Intel NPU

English | [日本語](../build-windows-intel-npu.md)

This guide creates a development build on a physical Windows 11 PC with an Intel Core Ultra NPU, using OpenVINO Whisper and CTranslate2 QuickMT.
The current build does not bundle an installer or the Python worker, so run it with the repository and `inference-worker/.venv` in place.

## Target environment

The target Windows PC should meet these conditions:

- Windows 11 is updated to the latest stable release.
- The PC has an Intel Core Ultra processor and Intel AI Boost NPU.
- The latest NPU driver provided by the PC manufacturer or Intel is installed.
- At least 16 GB of memory and 10 GB of free space for models are available.

Even if the NPU appears in Device Manager, the app cannot use it unless OpenVINO enumerates `NPU`.

## Development tools

Install:

- Visual Studio Build Tools with the Desktop development with C++ workload and Windows 11 SDK.
- Microsoft Edge WebView2 Runtime.
- Git for Windows.
- Volta.
- The stable MSVC toolchain from rustup.
- uv.

Open a new PowerShell after installation and install the Node.js and pnpm versions pinned by the repository through Volta.

```powershell
volta install node@24.14.0
volta install pnpm@10.33.0
rustup default stable-msvc
```

Verify that the commands work:

```powershell
git --version
node --version
pnpm --version
rustc --version
cargo --version
uv --version
```

For a first checkout:

```powershell
git clone https://github.com/ryoww/lingua-overlay.git
cd lingua-overlay
```

## Source code and frontend dependencies

Confirm that the working tree has no uncommitted changes, then update with fast-forward-only behavior.

```powershell
cd C:\path\to\lingua-overlay
git status --short
```

If there is output, do not pull. Inspect the changes and commit or set them aside yourself.
Update only after the working tree is safe.

```powershell
git pull --ff-only origin main
```

Restore dependencies without changing the resolution in `pnpm-lock.yaml`.

```powershell
pnpm install --frozen-lockfile
```

If `pnpm-lock.yaml` changes, first verify that the Node.js and pnpm versions match the pinned values above.

## Python runtime

Synchronize the Intel NPU runtime and CPU translation from the existing `uv.lock`.
Specify both `translation` and `openvino` every time.

```powershell
cd inference-worker
uv sync --locked --extra translation --extra openvino
```

Running `uv sync` later without the extras may remove optional OpenVINO or translation dependencies from the environment.

## Translation models

The Intel default preset uses QuickMT for low-latency Japanese-to-English and English-to-Japanese translation.

QuickMT is distributed in CTranslate2 INT8 format, so no conversion is required.

```powershell
uv sync --locked --group model-prep
uv run --no-sync python scripts/prepare_models.py quickmt
uv sync --locked --extra translation --extra openvino
```

QuickMT is saved under `model/quickmt-ja-en-ct2/ja-en/` and `model/quickmt-ja-en-ct2/en-ja/`.

To translate Chinese, Korean, and other languages into Japanese, convert NLLB-200 distilled 600M to CTranslate2 INT8:

```powershell
uv sync --locked --group model-prep
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
uv sync --locked --extra translation --extra openvino
```

`--no-sync` prevents the conversion command from changing the dependency environment synchronized immediately before it.

`model-prep` contains PyTorch, which is needed only during conversion.

Always switch back to the Intel NPU runtime after model preparation.

The process stops when the output directory is not empty. Decide whether to keep or replace an existing model before running again.

## OpenVINO Whisper model

Use the conversion dependencies validated by the OpenVINO NPU guide in an environment isolated from the normal runtime.
Pin a version combination that produces the graph patterns expected by NPU `pipeline_static.cpp`. The older `optimum-intel==1.25.2` and `transformers==4.51.3` combination fails at NPU execution with `invalid unordered_map<K, T> key`.

Run the following from the `inference-worker` directory:

```powershell
$env:PYTHONIOENCODING = "utf-8"   # avoid cp932 failures in rich progress at the end of conversion
uvx --isolated `
  --python 3.12 `
  --from "optimum-intel[openvino]==2.0.0" `
  --with "transformers==5.0.0" `
  --with "torch>=2.7,<3" `
  --with "openvino==2026.2.1" `
  --with "openvino-tokenizers==2026.2.1" `
  --with "openvino-genai==2026.2.1" `
  optimum-cli export openvino `
  --model openai/whisper-small `
  --weight-format int8 `
  "..\model\whisper-small-openvino"
```

This converts the model in a temporary isolated environment and does not change `transformers` or `optimum-intel` in the normal runtime.
`openai/whisper-small` does not require remote-code permission, so do not specify `--trust-remote-code`.
Python 3.12 is used because Windows wheels for `torch>=2.7` are currently insufficient for Python 3.13, not because of the old `torch==2.5.x` workaround.
Specify a nonexistent or empty output directory.

The resulting layout is:

```text
model/
├─ nllb-200-distilled-600M-ct2/
├─ quickmt-ja-en-ct2/
│  ├─ ja-en/
│  └─ en-ja/
└─ whisper-small-openvino/
```

## NPU probe

Before building, check the OpenVINO NPU and translation backends from the normal runtime.

```powershell
'{"id":"probe-1","method":"probe","params":{}}' | uv run --no-sync lingua-inference-worker
```

Verify that `devices.openvino.available` contains `NPU`, and that `backends.openvino_npu.available` and `backends.ctranslate2_cpu.available` are `true`.
Standard output contains only the JSON response; diagnostic logs go to standard error.

## Validate before building

```powershell
cd ..
pnpm typecheck
pnpm test
pnpm build

cd inference-worker
uv run --no-sync python -m unittest discover -s tests -v
cd ..

cargo fmt --manifest-path src-tauri/Cargo.toml --all --check
cargo test --manifest-path src-tauri/Cargo.toml
cargo check --manifest-path src-tauri/Cargo.toml
```

## Build the app

From the repository root, create a release build without an installer.

```powershell
pnpm tauri build --no-bundle
```

When using Cargo directly, generate the frontend first and always enable Tauri's custom protocol.

```powershell
pnpm build
cargo build --manifest-path src-tauri/Cargo.toml --bins --features tauri/custom-protocol --release
```

A release build without `custom-protocol` may open `localhost` and show `ERR_CONNECTION_REFUSED`.

To reproduce the same raw `.exe` build, run the included script from the repository root:

```powershell
.\scripts\build-windows-exe.ps1

# Include a Cargo feature
.\scripts\build-windows-exe.ps1 -Features whisper-cuda
```

The script resolves the repository root from its own location, so it can also be run from another working directory with an absolute path.
The generated `.exe` must be launched somewhere that can access the repository's `model/` and `inference-worker/.venv/` for real inference.
The script does not bundle the Python worker, Python runtime, or models into one `.exe`.

On success, the executable is:

```text
src-tauri\target\release\lingua-overlay.exe
```

The current executable does not contain the models or Python runtime.
Run it without moving the repository, with `model/` and `inference-worker/.venv/` present.

```powershell
.\src-tauri\target\release\lingua-overlay.exe
```

## UI settings

Launch the app and choose **Intel NPU · Balanced** in **Configuration preset**.

This preset uses `OpenVINO / NPU` and `whisper-small` for STT, and `CTranslate2 / CPU` with Japanese-English QuickMT for translation.

Whisper remains in multilingual auto-detection mode. If a language other than English or Japanese is recognized, the source text is kept and a translation error is shown in diagnostics.

Press **Apply changes** and verify:

- The STT backend is `openvino_npu`.
- The STT model path is `./model/whisper-small-openvino`.
- The translation backend is `ctranslate2_cpu`.
- The translation model path is `./model/quickmt-ja-en-ct2`.

If NLLB was saved in an older configuration, the preset defaults are not applied automatically.
Select the Intel NPU preset again and press **Apply changes**.

The actual backend models load on the first inference, so applying settings alone does not complete a real-audio check.
Try short Japanese and English utterances through the microphone and inspect STT RTF, translation time, and queue depth.

## Physical-machine limitations

The following cannot be confirmed from source code and automated tests alone:

- NPU enumeration with the Intel NPU driver and OpenVINO 2026.2.1.
- Compilation and first inference of INT8 Whisper small on the target NPU.
- Opening microphone and Windows system-audio inputs with the target PC's audio drivers.
- Whether STT RTF and queue depth remain stable during more than 30 minutes of continuous use.
- Whether heat and power consumption on battery remain acceptable for the intended use.

Current real-audio processing runs STT after VAD confirms the end of an utterance.
The source subtitle appears when STT completes, and the separate translation worker updates the same subtitle after translation completes.
Partial text is not generated yet, so display latency includes the wait for the utterance to end.
Configuration tests are mock-only; evaluate Intel NPU performance using diagnostics during a real session.

## Troubleshooting

### `NPU` is missing from the probe result

Check Intel AI Boost in Device Manager and update the NPU driver from the PC manufacturer or Intel.
Restart Windows and rerun the probe with `uv run --no-sync`.
If `devices.openvino.error` has a value, resolve that driver or OpenVINO runtime exception first.

### `openvino_npu.available` is `false`

Run `uv sync --locked --extra translation --extra openvino` again.
Even if `openvino_genai` and `numpy` are installed, the backend remains unavailable until OpenVINO enumerates `NPU`.

### `model_not_found`

Check `model/whisper-small-openvino/` and `model/quickmt-ja-en-ct2/` at the repository root.
If the models are elsewhere, set matching paths in the UI custom settings.

### OpenVINO model conversion fails

Do not run `optimum-cli` in the normal runtime. Use the documented `uvx --isolated` command as written.
Confirm that the output directory is empty and that the machine can download the model from Hugging Face.
Keep the documented dependency pins; newer versions may be untested combinations for the OpenVINO NPU guide.

### NLLB model conversion fails

Confirm that the `translation` extra, including `ctranslate2`, `transformers`, and `sentencepiece`, is synchronized.
Use `uv run --no-sync` for the conversion command so that the environment is not changed immediately before execution.

### `pnpm tauri build --no-bundle` fails

Check the Visual Studio Build Tools C++ workload, Windows 11 SDK, WebView2 Runtime, and Rust MSVC toolchain.
Run `pnpm install --frozen-lockfile` again and confirm that `pnpm-lock.yaml` has no unintended changes.

### The app cannot start the Python workers

Confirm that `inference-worker/.venv/Scripts/python.exe` and the `lingua_inference_worker` package exist in the environment.
Copying only the executable to another directory prevents repository discovery, so launch development builds from the repository.
If needed, set `LINGUA_INFERENCE_WORKER` to an alternative worker executable's absolute path.

Normal startup creates two Python child processes, one for Speech and one for Translation, but Windows does not show terminal windows for them.

### First inference is slow

OpenVINO compiles the model for the NPU on first execution, so the first run takes longer than later runs.
Do not stop during the first load; wait for an error or subtitle result before measuring sustained performance.

## Official references

- [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/)
- [Volta Getting Started](https://docs.volta.sh/guide/getting-started)
- [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
- [Install Rust](https://www.rust-lang.org/tools/install)
- [OpenVINO GenAI on NPU](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html)
- [OpenVINO NPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)
