# Windows Intel NPU向けビルド手順

[English version](en/build-windows-intel-npu.md) | 日本語

この手順は、Windows 11とIntel Core UltraのNPUを搭載した実機で、OpenVINO WhisperとCTranslate2 QuickMTを使う開発用ビルドを作成するためのものです。
現在のビルドはインストーラーやPythonワーカーを同梱しないため、リポジトリと`inference-worker/.venv`を残した状態で実行します。

## 対象環境

次の条件を満たすWindows PCを対象にします。

- Windows 11を最新の安定更新まで適用します。
- Intel Core UltraとIntel AI Boost NPUを搭載したPCを使用します。
- PCメーカーまたはIntelが提供する最新のNPUドライバーを導入します。
- 16 GB以上のメモリと、モデル保存用に10 GB以上の空き容量を確保します。

NPUがデバイスマネージャーに表示されていても、OpenVINOが`NPU`を列挙できなければ本アプリからは使用できません。

## 開発ツール

次のツールをインストールします。

- Visual Studio Build Toolsの「C++によるデスクトップ開発」ワークロードとWindows 11 SDK。
- Microsoft Edge WebView2 Runtime。
- Git for Windows。
- Volta。
- Rustupのstable MSVCツールチェーン。
- uv。

インストール後に新しいPowerShellを開き、リポジトリが固定しているNode.jsとpnpmをVoltaで導入します。

```powershell
volta install node@24.14.0
volta install pnpm@10.33.0
rustup default stable-msvc
```

各コマンドが実行できることを確認します。

```powershell
git --version
node --version
pnpm --version
rustc --version
cargo --version
uv --version
```

初回取得の場合は、次のコマンドでcloneします。

```powershell
git clone https://github.com/ryoww/lingua-overlay.git
cd lingua-overlay
```

## ソースコードとフロントエンド依存関係

作業ツリーに未保存の変更がないことを確認してから、fast-forwardだけを許可して更新します。

```powershell
cd C:\path\to\lingua-overlay
git status --short
```

出力がある場合はpullせず、変更内容を確認してから自分でcommitまたは退避してください。
作業ツリーが安全な状態になってから更新します。

```powershell
git pull --ff-only origin main
```

`pnpm-lock.yaml`の解決結果を変更せずに依存関係を復元します。

```powershell
pnpm install --frozen-lockfile
```

`pnpm-lock.yaml`に差分が出た場合は、Node.jsとpnpmのバージョンが上記の固定値と一致しているかを先に確認します。

## Python実行環境

Intel NPU向けランタイムとCPU翻訳を、既存の`uv.lock`から同期します。
このコマンドは`translation`と`openvino`の両方を毎回指定してください。

```powershell
cd inference-worker
uv sync --locked --extra translation --extra openvino
```

後からextraを省略した`uv sync`を実行すると、OpenVINOや翻訳用の任意依存が環境から外れる場合があります。

## 翻訳モデル

Intel向け既定プリセットは、日英と英日の低遅延翻訳にQuickMTを使用します。

QuickMTはCTranslate2 INT8形式で配布されるため、変換は不要です。

```powershell
uv sync --locked --group model-prep
uv run --no-sync python scripts/prepare_models.py quickmt
uv sync --locked --extra translation --extra openvino
```

QuickMTは`model/quickmt-ja-en-ct2/ja-en/`と`model/quickmt-ja-en-ct2/en-ja/`へ保存されます。

中国語や韓国語なども日本語へ翻訳する場合は、NLLB-200 distilled 600MをCTranslate2のINT8形式へ変換します。

```powershell
uv sync --locked --group model-prep
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
uv sync --locked --extra translation --extra openvino
```

`--no-sync`は、直前に同期した変換環境を別の依存構成へ変更しないために指定します。

`model-prep`には変換時だけ必要なPyTorchが含まれます。

モデル準備後はIntel NPU用runtimeへ必ず戻します。

出力先が空でない場合は処理が停止するため、既存モデルを残すか置き換えるかを確認してから再実行します。

## OpenVINO Whisperモデル

OpenVINOのNPU向けガイドで検証されている変換依存関係は、通常ランタイムから隔離して使います。
NPU 用の `pipeline_static.cpp` が期待するグラフパターンを出せるバージョン組み合わせを固定します。古い `optimum-intel==1.25.2`+`transformers==4.51.3` は NPU 実行時に `invalid unordered_map<K, T> key` が出て使えません。

`inference-worker`ディレクトリから次のコマンドを実行します。

```powershell
$env:PYTHONIOENCODING = "utf-8"   # 変換末尾の rich progress が cp932 で落ちるのを避ける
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

このコマンドは一時的な隔離環境で変換を行い、通常ランタイムの`transformers`や`optimum-intel`を変更しません。
`openai/whisper-small`にはリモートコードの許可が不要なので、`--trust-remote-code`は指定しません。
Python 3.12 を使うのは `torch==2.5.x`(古版) のためではなく、`torch>=2.7` の Windows wheel が Python 3.13 で不足するため。
出力先には、存在しないディレクトリまたは空のディレクトリを指定します。

変換後の配置は次のようになります。

```text
model/
├─ nllb-200-distilled-600M-ct2/
├─ quickmt-ja-en-ct2/
│  ├─ ja-en/
│  └─ en-ja/
└─ whisper-small-openvino/
```

## NPUプローブ

ビルド前に、通常ランタイムからOpenVINO NPUと翻訳バックエンドを確認します。

```powershell
'{"id":"probe-1","method":"probe","params":{}}' | uv run --no-sync lingua-inference-worker
```

応答の`devices.openvino.available`に`NPU`が含まれ、`backends.openvino_npu.available`と`backends.ctranslate2_cpu.available`が`true`であることを確認します。
標準出力にはJSON応答だけが出力され、診断ログは標準エラーへ出力されます。

## ビルド前に検証する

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

## アプリのビルド

リポジトリ直下で、インストーラーを作らないreleaseビルドを実行します。

```powershell
pnpm tauri build --no-bundle
```

Cargoを直接使う場合は、フロントエンドを先に生成し、Tauriのcustom protocolを必ず有効にします。

```powershell
pnpm build
cargo build --manifest-path src-tauri/Cargo.toml --bins --features tauri/custom-protocol --release
```

`custom-protocol`なしのreleaseビルドは`localhost`を開き、`ERR_CONNECTION_REFUSED`になる場合があります。

同じraw `.exe`ビルドを再現する場合は、リポジトリ直下から付属スクリプトを実行します。

```powershell
.\scripts\build-windows-exe.ps1

# Cargo featureを組み込む場合
.\scripts\build-windows-exe.ps1 -Features whisper-cuda
```

スクリプトは自身の場所からリポジトリルートを解決するため、絶対パスで呼び出す場合は別のカレントディレクトリからも実行できます。
生成された`.exe`で実推論を使う場合は、リポジトリ内の`model/`と`inference-worker/.venv/`を参照できる場所から起動します。
このスクリプトはPythonワーカー、Python実行環境、モデルを単一の`.exe`へ同梱しません。

ビルドに成功すると、次の実行ファイルが生成されます。

```text
src-tauri\target\release\lingua-overlay.exe
```

現在の実行ファイルはモデルとPythonランタイムを内包していません。
リポジトリを移動せず、`model/`と`inference-worker/.venv/`を保持した状態で実行してください。

```powershell
.\src-tauri\target\release\lingua-overlay.exe
```

## UI設定

アプリを起動し、設定画面の「構成プリセット」で「Intel NPU・バランス」を選択します。

このプリセットは、STTに`OpenVINO / NPU`と`whisper-small`を使い、翻訳に`CTranslate2 / CPU`と日英専用のQuickMTを使います。

Whisperの言語判定は多言語autoのままなので、英語と日本語以外を認識した場合は原文だけを残し、翻訳エラーを診断へ表示します。

「変更を適用」を押し、次の表示を確認します。

- STTバックエンドが`openvino_npu`になっている。
- STTモデルパスが`./model/whisper-small-openvino`になっている。
- 翻訳バックエンドが`ctranslate2_cpu`になっている。
- 翻訳モデルパスが`./model/quickmt-ja-en-ct2`になっている。

以前の設定でNLLBを保存している場合、プリセットの既定値は自動では反映されません。

Intel NPUプリセットを選び直してから「変更を適用」を押してください。

実バックエンドのモデル本体は初回推論時に読み込まれるため、設定の適用だけでは実音声の動作確認は完了しません。
マイク入力で短い日英の発話を試し、STT RTF、翻訳時間、キュー深度を確認します。

## 実機で確認する制約

次の項目はソースコードと自動テストだけでは確認できません。

- Intel NPUドライバーとOpenVINO 2026.2.1の組み合わせでNPUが列挙されること。
- INT8版Whisper smallが対象NPUでコンパイルされ、初回推論を完了すること。
- マイクとWindowsシステム音声の各入力が対象PCの音声ドライバーで開けること。
- 30分以上の連続利用でSTT RTFとキュー深度が増え続けないこと。
- バッテリー駆動時の発熱と消費電力が用途に収まること。

現在の実音声処理は、VADが発話終了を確定してから文字起こしを実行します。
STT完了時に原文字幕を表示し、別ワーカーの翻訳が完了すると同じ字幕を更新します。
発話途中の文字列はまだ生成しないため、表示遅延には発話終了待ち時間が含まれます。
構成テストはモック専用なので、Intel NPUの実性能はセッション中の診断値で評価します。

## トラブルシューティング

### `NPU`がプローブ結果にない

デバイスマネージャーでIntel AI Boostを確認し、PCメーカーまたはIntelのNPUドライバーを更新します。
Windowsを再起動した後、`uv run --no-sync`を付けたプローブを再実行します。
`devices.openvino.error`に値がある場合は、その例外をドライバーまたはOpenVINO runtimeの問題として先に解消します。

### `openvino_npu.available`が`false`になる

`uv sync --locked --extra translation --extra openvino`を再実行します。
`openvino_genai`と`numpy`が導入されていても、OpenVINOが`NPU`を列挙しない限りバックエンドは有効になりません。

### `model_not_found`になる

リポジトリ直下の`model/whisper-small-openvino/`と`model/quickmt-ja-en-ct2/`を確認します。
別の場所へ保存した場合は、UIのカスタム設定でモデルパスを合わせます。

### OpenVINOモデルの変換に失敗する

通常ランタイムで`optimum-cli`を実行せず、記載した`uvx --isolated`コマンドをそのまま使用します。
出力先が空であることと、Hugging Faceからモデルを取得できるネットワーク接続を確認します。
変換時の依存バージョンを新しくすると、OpenVINOのNPU向けガイドで未検証の組み合わせになるため、記載したpinを維持します。

### NLLBモデルの変換に失敗する

`ctranslate2`、`transformers`、`sentencepiece`を含む`translation` extraを同期したか確認します。
変換コマンドには`uv run --no-sync`を付け、実行直前の環境を変更しないようにします。

### `pnpm tauri build --no-bundle`が失敗する

Visual Studio Build ToolsのC++ワークロード、Windows 11 SDK、WebView2 Runtime、RustのMSVCツールチェーンを確認します。
`pnpm install --frozen-lockfile`を再実行し、`pnpm-lock.yaml`に意図しない差分がないことを確認します。

### アプリからPythonワーカーを起動できない

`inference-worker/.venv/Scripts/python.exe`と、環境内の`lingua_inference_worker`パッケージが存在することを確認します。
実行ファイルだけを別のディレクトリへコピーするとリポジトリを検出できないため、開発用ビルドはリポジトリ内から起動します。
必要であれば、`LINGUA_INFERENCE_WORKER`に代替ワーカー実行ファイルの絶対パスを設定します。

通常起動ではSpeech用とTranslation用の二つのPython子プロセスが作られますが、Windowsではターミナルウィンドウを表示しません。

### 初回推論が遅い

OpenVINOは初回実行時にNPU向けのモデルコンパイルを行うため、二回目以降より時間がかかります。
初回ロード中に停止せず、エラーまたは字幕結果が返るまで待ってから継続性能を測定します。

## 公式資料

- [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/)
- [Volta Getting Started](https://docs.volta.sh/guide/getting-started)
- [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
- [Install Rust](https://www.rust-lang.org/tools/install)
- [OpenVINO GenAI on NPU](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html)
- [OpenVINO NPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)
