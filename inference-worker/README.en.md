# Lingua Inference Worker

English | [日本語](README.md)

This is the persistent Python 3.13 process for local inference launched by Lingua Overlay.

The app starts two instances of this worker: one for Speech and one for Translation.

Only the UTF-8 JSON Lines protocol is written to standard input and output. Logs go to UTF-8 standard error.

The worker does not depend on the Windows active code page or the parent's `PYTHONIOENCODING`.

The base environment contains no machine-learning libraries, so `ping`, `probe`, `mock`, and tests remain lightweight.

## Setup

```powershell
cd inference-worker
uv sync --locked
uv run python -m unittest discover -s tests -v
```

Add the runtime required by each device in one synchronization:

```powershell
# CPU or Mac (CTranslate2 CPU translation)
uv sync --locked --extra translation

# Intel NPU laptop (CTranslate2 CPU translation + OpenVINO STT)
uv sync --locked --extra translation --extra openvino

# Windows with RTX (CTranslate2 CUDA translation + faster-whisper CUDA STT)
uv sync --locked --extra translation --extra cuda
```

`uv sync` synchronizes the environment to the specified extras. Running it later without an extra, or omitting an extra used previously, may remove packages exclusive to that extra. Specify all device extras together every time.

Both `translation` and `cuda` use CTranslate2. Keep CUDA DLLs and the NVIDIA driver compatible with the Python packages separately. Optional dependencies are constrained to the CTranslate2 4.8 series, OpenVINO GenAI 2026.2 series, NumPy 2 series, and faster-whisper 1.2 series. Each package has a Python 3.13 wheel or a Python 3-compatible distribution. NumPy is included only by the OpenVINO extra, not by the base environment.

## Startup and protocol

```powershell
uv run --no-sync lingua-inference-worker
```

When the device extras have already been synchronized, use `--no-sync` so the environment is not changed.

A request is `{"id":...,"method":...,"params":{...}}`.

A successful response is `{"id":...,"ok":true,"result":...}`; a failure is `{"id":...,"ok":false,"error":...}`.

One request or response is sent per line.

```json
{"id":"health-1","method":"ping","params":{}}
{"id":"probe-1","method":"probe","params":{}}
{"id":"tr-1","method":"translate","params":{"text":"Hello","sourceLanguage":"en","targetLanguage":"ja","backend":"mock","beamSize":1}}
{"id":"stt-1","method":"transcribe","params":{"audioPath":"tmp/input.wav","backend":"mock","device":"auto","beamSize":1}}
```

`audioPath` accepts only 16 kHz mono PCM WAV files. Relative paths are resolved from the repository root. Immediately before OpenVINO, normalized audio is converted to a contiguous one-dimensional NumPy `float32` array.

### Methods

- `ping`: checks that the process is alive.
- `probe`: returns installed modules, CUDA device count, OpenVINO devices, and available backends.
- `translate`: supports `mock`, `ctranslate2_cpu`, and `ctranslate2_cuda`.
- `transcribe`: supports `mock`, `openvino_cpu`, `openvino_gpu`, `openvino_npu`, and `faster_whisper_cuda`.

The translation runtime supports NLLB-200 distilled 600M and low-latency Japanese-English-only QuickMT.

For NLLB, `sourceLanguage` and `targetLanguage` are normalized to canonical NLLB language codes.

QuickMT accepts only `jpn_Jpan` to `eng_Latn` and the reverse direction.

Select NLLB when translating other languages into Japanese.

`faster_whisper_cuda` accepts `cuda`, `cuda:0`, and `cuda_0` forms for `device`. The device index is passed to faster-whisper separately as `device_index`.

The default models are under `model/` at the repository root.

```text
model/
├─ nllb-200-distilled-600M-ct2/
├─ quickmt-ja-en-ct2/
│  ├─ ja-en/
│  └─ en-ja/
├─ whisper-small-openvino/
└─ whisper-small-ct2/
```

Use `LINGUA_MODEL_DIR` to change the model root and `LINGUA_CACHE_DIR` to change the cache root. `modelPath` in a request may specify any local converted model. The worker never downloads models implicitly.

## Model preparation

Convert NLLB in the `model-prep` group, which includes the PyTorch and CTranslate2 conversion tools.

```powershell
uv sync --locked --group model-prep

# Inspect the command without downloading or converting
uv run --no-sync python scripts/prepare_models.py nllb --dry-run

# Explicitly download and convert
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
uv run --no-sync python scripts/prepare_models.py quickmt
```

The process stops when the output directory is not empty.

Use `--force` only when replacing existing output.

After conversion, synchronize the runtime extra for the target device again.

OpenVINO Whisper for Intel NPU is converted with the official OpenVINO-recommended dependencies isolated from the normal worker. See the [Windows Intel NPU build instructions](../docs/en/build-windows-intel-npu.md).

## Error codes

The stable error codes are `invalid_request`, `method_not_found`, `audio_not_found`, `invalid_audio`, `backend_unavailable`, `model_not_found`, `inference_failed`, and `internal_error`. Detailed causes are placed in `error.details`. Tracebacks and logs are never mixed into standard output.

## Implementation references

- The [CTranslate2 NLLB guide](https://opennmt.net/CTranslate2/guides/transformers.html#nllb) provides the target-prefix approach.
- The [OpenVINO GenAI WhisperPipeline](https://docs.openvino.ai/2026/api/genai_api/_autosummary/openvino_genai.WhisperPipeline.html) specifies 16 kHz normalized audio input and CPU/GPU/NPU device selection; the Python binding receives a contiguous one-dimensional `float32` array.
- The [OpenVINO Whisper preparation guide for NPU](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html) is followed for the explicit Optimum CLI conversion procedure.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) loads only locally converted models.
