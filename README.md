# Lingua Overlay

Lingua Overlayは、PC内の音声を文字起こしし、翻訳結果を透明な字幕ウィンドウへ表示するローカル処理型のデスクトップアプリです。

画面はTauri 2、React、TypeScriptで実装し、音声取得と実行制御はRust、OpenVINOとCTranslate2による推論はPython 3.13の常駐ワーカーが担当します。

このリポジトリは開発中です。

画面確認用のモック構成はモデルなしで動作しますが、実音声の処理には端末に合ったビルド、Python環境、ローカルモデルが必要です。

## 現在の構成

音声認識と翻訳は別のワーカープロセスで実行します。

```text
音声入力
  ↓
STT待機キュー（最新発話を優先）
  ↓
Speech worker
  ↓  原文字幕を即時表示
翻訳待機キュー（最新発話を優先）
  ↓
Translation worker
  ↓  同じ字幕へ翻訳を追加
```

STTと翻訳のウォームアップは並列に行います。

各待機キューは容量4で、満杯になると実行中の処理を中断せず、最も古い待機項目を捨てて新しい発話を残します。

世代IDと発話IDが一致しない結果は破棄するため、停止前の推論や古い翻訳が最新字幕を上書きしません。

## 対応する実推論構成

| 対象端末 | STT | 翻訳 | 翻訳言語 | Cargo feature |
|---|---|---|---|---|
| MacBook Air M1 | whisper.cpp Metal、Whisper small | CTranslate2 CPU、NLLB 600M INT8 | 日本語から英語、NLLB対応言語から日本語 | `whisper-metal` |
| Intel NPU搭載Windows | OpenVINO NPU、Whisper small INT8 | CTranslate2 CPU、QuickMT INT8 | 日本語と英語のみ | なし |
| Intel GPU搭載Windows | OpenVINO GPU、Whisper small INT8 | CTranslate2 CPU、QuickMT INT8 | 日本語と英語のみ | なし |
| RTX搭載Windows | whisper.cpp CUDA、Whisper large-v3-turbo | CTranslate2 CUDA、NLLB 600M float16 | 日本語から英語、NLLB対応言語から日本語 | `whisper-cuda` |

Whisperは現在、多言語の自動判定で動作します。

Intel向け既定のQuickMTは日英専用なので、中国語や韓国語などを認識した場合は原文を残し、翻訳エラーを診断へ表示します。

多言語入力が必要な場合は、翻訳モデルをNLLBへ変更してください。

Core Ultra 7 155Uでのウォーム済み単文比較では、QuickMTは日英98 ms、英日83 ms、NLLBは日英653 ms、英日487 msでした。

この値は一台の実機で得た参考値であり、文章長、電源設定、温度、CPU負荷によって変わります。

実装済みの範囲は[開発状況](docs/status.md)、実機で確認した課題は[現在の問題点](docs/current-issues.md)、内部構成は[アーキテクチャ](docs/architecture.md)を参照してください。

端末別の準備手順は次の文書に分けています。

- [MacBook Air M1向けビルド手順](docs/build-macos-m1.md)
- [Windows Intel NPU向けビルド手順](docs/build-windows-intel-npu.md)
- [Windows RTX向けビルド手順](docs/build-windows-rtx.md)

## モック構成で起動する

必要な開発環境はNode.js 24.14.0、pnpm 10.33.0、Rust stableです。

WindowsではWebView2 RuntimeとMSVCのC++ビルド環境、macOSではXcode Command Line Toolsも必要です。

```powershell
volta install node@24.14.0
volta install pnpm@10.33.0
pnpm install --frozen-lockfile
pnpm tauri dev
```

起動時の既定値はSTTと翻訳の両方がモックです。

画面上部の「開始」を押すと、音声デバイスとモデルを使わずにデモ字幕を確認できます。

## Pythonワーカーを準備する

Pythonワーカーはuvで管理します。

利用する端末のextrasを省略せず、同じ`uv sync`へまとめて指定してください。

```powershell
cd inference-worker

# テストとモックだけを使う
uv sync --locked

# CTranslate2翻訳を使う
uv sync --locked --extra translation

# Intel NPUまたはIntel GPUのSTTとCPU翻訳を使う
uv sync --locked --extra translation --extra openvino

# ワーカー単体のfaster-whisper CUDAも使う
uv sync --locked --extra translation --extra cuda
```

後からextraを省略して同期すると、そのextra専用のパッケージが環境から外れる場合があります。

アプリは`inference-worker/.venv/Scripts/python.exe`を使い、`-E -s -m lingua_inference_worker.cli`でSpeech workerとTranslation workerを起動します。

Windowsでは子プロセスへ`CREATE_NO_WINDOW`を指定するため、通常はワーカー用のターミナルを表示しません。

標準入出力にはUTF-8のJSON Linesだけを流し、診断ログは標準エラーへ分離します。

プロトコルとエラーコードは[推論ワーカーのREADME](inference-worker/README.md)を参照してください。

## モデルを準備する

モデルはアプリへ同梱せず、既定ではリポジトリ直下の`model/`へ配置します。

実行時の暗黙ダウンロードは行いません。

```text
model/
├─ nllb-200-distilled-600M-ct2/
├─ quickmt-ja-en-ct2/
│  ├─ ja-en/
│  └─ en-ja/
├─ whisper-small-openvino/
└─ whisper/
   ├─ ggml-small-q5_1.bin
   └─ ggml-large-v3-turbo.bin
```

NLLBの変換とQuickMTの取得には、変換専用の依存グループを使用します。

```powershell
cd inference-worker
uv sync --locked --group model-prep

# NLLBの変換内容だけを確認する
uv run --no-sync python scripts/prepare_models.py nllb --dry-run

# NLLBをCTranslate2 INT8へ変換する
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8

# 変換済みQuickMT INT8を取得する
uv run --no-sync python scripts/prepare_models.py quickmt
```

変換後は、使用する端末に対応するruntime extrasを再同期してください。

出力先が空でない場合は処理を停止し、明示的に置き換える場合だけ`--force`を使用します。

Intel向けOpenVINO Whisperの変換手順は[Windows Intel NPU向けビルド手順](docs/build-windows-intel-npu.md)に記載しています。

whisper.cpp用のGGMLモデルは付属スクリプトの対象外です。

互換モデルを取得し、上記の既定パスへ配置してください。

## 開発用の実推論を起動する

Intel NPUまたはIntel GPUでは、通常のTauri開発ビルドを使います。

```powershell
cd inference-worker
uv sync --locked --extra translation --extra openvino
cd ..
pnpm tauri dev
```

Mac M1ではMetal featureを有効にします。

```bash
cd inference-worker
uv sync --locked --extra translation
cd ..
pnpm tauri dev --features whisper-metal
```

RTXではCUDA featureを有効にします。

```powershell
cd inference-worker
uv sync --locked --extra translation
cd ..
pnpm tauri dev --features whisper-cuda
```

## Windowsのrelease実行ファイルを作る

フロントエンドを生成し、Tauriのcustom protocolを有効にしてビルドします。

```powershell
pnpm build
cargo build --manifest-path src-tauri/Cargo.toml --bins --features tauri/custom-protocol --release
```

または、付属スクリプトを使用します。

```powershell
.\scripts\build-windows-exe.ps1
```

生成先は`src-tauri/target/release/lingua-overlay.exe`です。

`custom-protocol`なしでCargoを直接ビルドすると、release実行ファイルが`localhost`を開き、`ERR_CONNECTION_REFUSED`になる場合があります。

現在のrelease実行ファイルにはPython環境とモデルを同梱しません。

実推論ではリポジトリ内の`model/`と`inference-worker/.venv/`を参照できる状態で起動してください。

## 音声入力と字幕

マイク入力はOSの既定入力デバイスを使用します。

システム音声はOSの既定出力デバイスをloopback入力として開きます。

- WindowsではWASAPI loopbackを使用します。
- macOSではmacOS 14.6以降を対象とし、システム音声収録の許可が必要です。
- Linuxのシステム音声には対応していません。
- マイクとシステム音声を同時に混合する入力は未実装です。

VADが発話終了を確定した後にSTTを実行し、原文字幕はSTT完了時に表示します。

翻訳は別ワーカーで続行し、完了後に同じ字幕へ追加します。

発話途中の文字列はまだ生成しません。

## オーバーレイ操作

字幕ウィンドウは透明、枠なし、常時最前面で表示します。

ロック中はクリックを背後のアプリへ通し、編集モードではヘッダーをドラッグして移動できます。

| 操作 | Windows | macOS |
|---|---|---|
| 開始と停止 | `Ctrl+Shift+T` | `Command+Shift+T` |
| ロック切り替え | `Ctrl+Shift+L` | `Command+Shift+L` |
| 表示切り替え | `Ctrl+Shift+H` | `Command+Shift+H` |

設定ウィンドウを閉じるとタスクトレイへ隠れます。

終了するときはタスクトレイの「終了」を選びます。

## テスト

```powershell
pnpm typecheck
pnpm test
pnpm build

cargo fmt --manifest-path src-tauri/Cargo.toml --all --check
cargo test --manifest-path src-tauri/Cargo.toml
cargo check --manifest-path src-tauri/Cargo.toml

cd inference-worker
uv run --no-sync python -m unittest discover -s tests -v
```

実機バックエンドは、必要なモデルとランタイムを準備した端末で別途確認してください。

設定適用の成功だけでは、OpenVINOとCTranslate2の初回モデルロードや実推論の成功を保証しません。

## プライバシー

録音音声、文字起こし、翻訳はローカルプロセス内で処理します。

モデル準備スクリプトを実行するときだけ、指定したHugging Faceモデルの取得にネットワークを使用します。

OpenVINO STTは発話ごとに一時WAVをアプリのキャッシュへ書き、ワーカー応答後に削除します。

異常終了時には一時ファイルが残る可能性があります。

会話履歴を永続保存する機能は実装していません。

## モデルのライセンス

本リポジトリの自作コードは、ルートの[LICENSE](LICENSE)に記載したMIT Licenseで提供します。

MIT Licenseは、モデル、学習データ、変換済みモデル、依存ライブラリなど第三者の著作物には適用されません。これらは、それぞれの配布元のライセンスと利用条件に従ってください。

- [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M)：CC BY-NC 4.0（商用利用不可）
- [`quickmt/quickmt-ja-en`](https://huggingface.co/quickmt/quickmt-ja-en) / [`quickmt/quickmt-en-ja`](https://huggingface.co/quickmt/quickmt-en-ja)：CC BY 4.0
- [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) と [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo)：各モデルカードに記載されたライセンス

本リポジトリは`.gitignore`で`model/`を除外しており、モデルを再配布しません。利用者がモデルを取得・変換・利用するときは、各モデルカードとライセンスを確認してください。特にNLLBを使用する構成は、MIT Licenseによって商用利用が許可されるものではありません。
