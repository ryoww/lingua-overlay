# Lingua Inference Worker

Lingua Overlayから起動する、ローカル推論用のPython 3.13常駐プロセスです。標準入出力にはUTF-8固定のJSON Linesプロトコルだけを流し、ログはUTF-8の標準エラーへ出します。Windowsのactive code pageや親プロセスの`PYTHONIOENCODING`には依存しません。基本環境には機械学習ライブラリを入れないため、`ping`、`probe`、`mock`、テストは軽量なまま動作します。

## セットアップ

```powershell
cd inference-worker
uv sync --locked
uv run python -m unittest discover -s tests -v
```

必要な実行環境を端末ごとに一度の同期で追加します。

```powershell
# CPUまたはMac（CTranslate2 CPU翻訳）
uv sync --locked --extra translation

# Intel NPUノート（CTranslate2 CPU翻訳 + OpenVINO STT）
uv sync --locked --extra translation --extra openvino

# RTX搭載Windows（CTranslate2 CUDA翻訳 + faster-whisper CUDA STT）
uv sync --locked --extra translation --extra cuda
```

`uv sync`は指定されたextrasへ環境を同期します。後から`--extra`なし、または以前のextraを省略して再実行すると、そのextra専用パッケージが環境から外れる場合があります。端末用のextrasを毎回まとめて指定してください。

`translation`と`cuda`はどちらもCTranslate2を使います。CUDA DLLやNVIDIAドライバーはPythonパッケージとは別に整合させてください。任意依存はCTranslate2 4.8系、OpenVINO GenAI 2026.2系、NumPy 2系、faster-whisper 1.2系へ制約しています。各パッケージにはPython 3.13用wheelまたはPython 3互換配布があります。NumPyはOpenVINO extraだけに含まれ、基本環境には入りません。

## 起動とプロトコル

```powershell
uv run --no-sync lingua-inference-worker
```

端末用extraを同期済みの場合は、環境を変更しないように`--no-sync`を付けます。

requestは`{"id":...,"method":...,"params":{...}}`、responseは成功時に`{"id":...,"ok":true,"result":...}`、失敗時に`{"id":...,"ok":false,"error":...}`です。1行につき1件を送受信します。

```json
{"id":"health-1","method":"ping","params":{}}
{"id":"probe-1","method":"probe","params":{}}
{"id":"tr-1","method":"translate","params":{"text":"Hello","sourceLanguage":"en","targetLanguage":"ja","backend":"mock","beamSize":1}}
{"id":"stt-1","method":"transcribe","params":{"audioPath":"tmp/input.wav","backend":"mock","device":"auto","beamSize":1}}
```

`audioPath`は16 kHz・モノラル・PCM WAVだけを受け付けます。相対パスはリポジトリルート基準です。OpenVINOへ渡す直前に、正規化済み音声を連続した1次元NumPy `float32`配列へ変換します。

### method

- `ping`: プロセスの生存確認。
- `probe`: 導入済みmodule、CUDA device数、OpenVINO device、利用可能backendを返します。
- `translate`: `mock`、`ctranslate2_cpu`、`ctranslate2_cuda`に対応します。sourceLanguage / targetLanguage は日本語（`jpn_Jpan`）と英語（`eng_Latn`）に加え、中国語（`zho_Hans` / `zho_Hant`）、韓国語（`kor_Hang`）、スペイン語、フランス語、ドイツ語などNLLB主要対応言語のISOコード（例: `zh`、`ko`、`fr`）を canonical な NLLB コードへ正規化します。
- `transcribe`: `mock`、`openvino_cpu`、`openvino_gpu`、`openvino_npu`、`faster_whisper_cuda`に対応します。

翻訳runtimeは高品質なNLLB-200 distilled 600Mと、日英・英日専用の低遅延QuickMTをサポートします。QuickMTは英語と日本語だけに対応し、ほかの言語を日本語へ翻訳する場合はNLLBを選択してください。

`faster_whisper_cuda`の`device`は`cuda`、`cuda:0`、`cuda_0`形式に対応します。device indexはfaster-whisperへ独立した`device_index`として渡します。

既定モデルはリポジトリルートの`model/`以下です。

```text
model/
├─ nllb-200-distilled-600M-ct2/
├─ quickmt-ja-en-ct2/
│  ├─ ja-en/
│  └─ en-ja/
├─ whisper-small-openvino/
└─ whisper-small-ct2/
```

`LINGUA_MODEL_DIR`でモデルルート、`LINGUA_CACHE_DIR`でキャッシュルートを変更できます。requestの`modelPath`には任意のローカル変換済みモデルを指定できます。workerは暗黙のモデルダウンロードを行いません。

## モデル準備

NLLBは、PyTorchとCTranslate2の変換ツールを含む`model-prep` groupで変換します。

```powershell
uv sync --locked --group model-prep

# コマンドだけ確認し、ダウンロードも変換もしない
uv run --no-sync python scripts/prepare_models.py nllb --dry-run

# 明示的にダウンロード・変換
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
uv run --no-sync python scripts/prepare_models.py quickmt
```

出力先が空でない場合は停止します。置き換えるときだけ`--force`を指定してください。
変換後は、使用する端末に対応するruntime extraを再同期してください。

Intel NPU用OpenVINO Whisperは、通常workerとは分離したOpenVINO公式推奨の依存関係で変換します。
手順は[Windows Intel NPU向けビルド手順](../docs/build-windows-intel-npu.md)を参照してください。

## エラーコード

`invalid_request`、`method_not_found`、`audio_not_found`、`invalid_audio`、`backend_unavailable`、`model_not_found`、`inference_failed`、`internal_error`を安定コードとして返します。詳細な原因は`error.details`へ入ります。tracebackやログを標準出力へ混ぜません。

## 実装根拠

- [CTranslate2 NLLBガイド](https://opennmt.net/CTranslate2/guides/transformers.html#nllb)のtarget prefix方式を使用しています。
- [OpenVINO GenAI WhisperPipeline](https://docs.openvino.ai/2026/api/genai_api/_autosummary/openvino_genai.WhisperPipeline.html)の16 kHz正規化音声入力とCPU/GPU/NPU device指定に合わせ、Python bindingへは連続1次元`float32`配列を渡します。
- [OpenVINO NPU向けWhisper準備](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html)に従い、Optimum CLIの明示変換手順を用意しています。
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)はローカル変換済みモデルだけを読み込みます。
