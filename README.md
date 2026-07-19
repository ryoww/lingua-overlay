# Lingua Overlay

Lingua Overlayは、端末内で音声を文字起こしし、日本語⇔多言語の翻訳結果を透明な字幕ウィンドウへ表示するデスクトップアプリです。
設定画面と字幕画面はTauri 2、React、TypeScriptで実装し、音声処理と実行制御はRustが担当します。
OpenVINOとCTranslate2は、Python 3.13の常駐ワーカーを通じて利用します。

このリポジトリは開発中です。
既定のモック構成はモデルなしで動きますが、実音声を処理するには対象端末に合ったビルドとローカルモデルが必要です。

## 現在の機能

- 日本語の発話は英語へ翻訳し、それ以外の言語（英語、中国語、韓国語、スペイン語、フランス語、ドイツ語など NLLB 主要対応言語）は日本語へ翻訳します。
- マイク入力を16 kHzのモノラル音声へ正規化し、VADで発話区間を切り出します。
- WindowsではWASAPI loopback、macOSではCPALのCoreAudio loopbackを使ってシステム音声を取得します。
- 常時最前面の半透明オーバーレイは、ロック中にクリックを背後のアプリへ通します。
- 設定画面からSTTバックエンド、翻訳バックエンド、モデル、対応デバイス、演算精度を選べます。
- OpenVINOの精度は変換済みモデルで決まるため、設定画面からは変更しません。
- M1、Intel NPU、RTX向けのプリセットと、任意に変更できるカスタム設定を用意しています。
- STT RTF、翻訳時間、処理キューを診断画面へ表示します。
- 設定変更時は必要なモデルパスとランタイムを確認してから保存し、古い世代の推論結果を字幕へ反映しません。

実装済みの範囲と既知の制約は[開発状況](docs/status.md)を参照してください。
実機で確認した未解決の問題と検証状況は[現在の問題点](docs/current-issues.md)を参照してください。
コンポーネント間のデータの流れは[アーキテクチャ](docs/architecture.md)を参照してください。

端末へpullして実推論用ビルドを作る場合は、対象OSの手順を参照してください。

- [MacBook Air M1でpullしてビルドする](docs/build-macos-m1.md)
- [Windows Intel NPU向けビルド手順](docs/build-windows-intel-npu.md)
- [Windows RTX向け実推論ビルド手順](docs/build-windows-rtx.md)

## モック構成で起動する

モック構成では、音声デバイス、Pythonワーカー、モデルを準備せずに画面と字幕更新を確認できます。

必要な開発環境は次のとおりです。

- Node.js 24.14.0とpnpm 10.33.0をVoltaで使用します。
- Rustは2024 editionに対応するstable toolchainを使用します。
- WindowsのデスクトップビルドにはWebView2とMSVCのC++ビルド環境が必要です。
- macOSのデスクトップビルドにはXcode Command Line Toolsが必要です。

```powershell
volta install node@24.14.0
volta install pnpm@10.33.0
pnpm install --frozen-lockfile
pnpm tauri dev
```

起動時の既定値はSTTと翻訳の両方がモックです。
画面上部の「開始」を押すと、日英のデモ字幕が繰り返し表示されます。

## 実推論の構成

対象にする三つの構成は次のとおりです。
アプリは検出したハードウェアに合わないバックエンドを無効化しますが、実際に使う構成は設定画面で選びます。

| 対象端末 | STT | 翻訳 | Cargo feature | Python extras |
|---|---|---|---|---|
| MacBook Air M1 16 GB | whisper.cppとMetal | CTranslate2 CPU | `whisper-metal` | `translation` |
| Intel NPU搭載Windows | OpenVINO NPU | CTranslate2 CPU | なし | `translation`と`openvino` |
| RTX 4060 Ti搭載Windows | whisper.cppとCUDA | CTranslate2 CUDA | `whisper-cuda` | `translation` |

M1向けの起動例は次のとおりです。

```bash
cd inference-worker
uv sync --locked --extra translation
cd ..
pnpm tauri dev --features whisper-metal
```

Intel NPU向けの起動例は次のとおりです。

```powershell
cd inference-worker
uv sync --locked --extra translation --extra openvino
cd ..
pnpm tauri dev
```

RTX向けの起動例は次のとおりです。

```powershell
cd inference-worker
uv sync --locked --extra translation
cd ..
pnpm tauri dev --features whisper-cuda
```

`whisper-cpu`、`whisper-metal`、`whisper-cuda`を有効にすると、`whisper-rs`のビルドが走ります。
このビルドにはプラットフォームのC++ツールチェーンと、bindgenが参照できるlibclangが必要です。
WindowsでCUDAを使う場合は、NVIDIAドライバーに加えて、ビルド対象と互換性のあるCUDA Toolkitも必要です。
libclangを自動検出できない環境では、`LIBCLANG_PATH`に`libclang`を含むディレクトリを指定します。

Pythonワーカーが提供する`cuda` extraは、JSON Linesプロトコルから`faster_whisper_cuda`を直接使う場合の依存です。
現在のTauri設定画面で選べるRTX向けSTTは、Cargo featureで組み込む`whisper_cpp_cuda`です。

## モデルを準備する

モデルはアプリへ同梱せず、リポジトリ直下の`model/`へ配置します。
実行時の暗黙ダウンロードは行いません。

既定の配置は次のとおりです。

```text
model/
├── nllb-200-distilled-600M-ct2/
├── quickmt-ja-en-ct2/
│   ├── ja-en/
│   └── en-ja/
├── whisper-small-openvino/
└── whisper/
    ├── ggml-small-q5_1.bin
    └── ggml-large-v3-turbo.bin
```

NLLBは、付属スクリプトでダウンロードと変換を明示的に実行できます。

```powershell
cd inference-worker
uv sync --locked --extra translation

# 実行される変換コマンドだけを確認する
uv run --no-sync python scripts/prepare_models.py nllb --dry-run

# 既定のmodelディレクトリへ変換する
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8

# 日英・英日専用の低遅延QuickMTを取得する
uv run --no-sync python scripts/prepare_models.py quickmt
```

`model-prep`には変換時だけ必要なPyTorchが含まれます。
QuickMTはCTranslate2 INT8形式で配布されるため変換は不要です。日本語と英語だけに対応し、字幕相当の短文ではNLLB-200 distilled 600Mより低遅延ですが、NLLBのように中国語・韓国語などを日本語へ翻訳することはできません。
変換後は、使用する端末に対応するPython extraを再同期してください。

Intel NPU用OpenVINO Whisperは、通常ランタイムと分離した公式推奨の変換環境を使用します。
固定バージョンを含む手順は[Windows Intel NPU向けビルド手順](docs/build-windows-intel-npu.md)を参照してください。

出力先が空でない場合、変換スクリプトは停止します。
既存のモデルを置き換えるときだけ`--force`を指定してください。

whisper.cpp用のGGMLモデルは変換スクリプトの対象外です。
[whisper.cpp](https://github.com/ggml-org/whisper.cpp)と互換性のあるモデルを取得し、上記の既定パスへ配置してください。

`LINGUA_MODEL_DIR`でPythonワーカーのモデルルートを変更できます。
ただし、現在のTauri設定画面は`./model`を基準にモデルパスを組み立てるため、通常は既定の配置を使います。

## Pythonワーカー

PythonワーカーはPython 3.13とuvを使用します。
端末で使うextrasを省略せず、同じ`uv sync`コマンドへまとめて指定してください。

```powershell
cd inference-worker

# テストとモックだけを使う
uv sync --locked

# CTranslate2翻訳を使う
uv sync --locked --extra translation

# Intel NPUのSTTとCPU翻訳を使う
uv sync --locked --extra translation --extra openvino

# ワーカー単体でfaster-whisper CUDAも使う
uv sync --locked --extra translation --extra cuda
```

ワーカーはUTF-8のJSON Linesを標準入出力で交換し、ログを標準エラーへ分離します。
Tauriアプリは`inference-worker/.venv`のエントリーポイントを優先し、見つからなければ`uv run --no-sync`でワーカーを起動します。
プロトコルとエラーコードは[inference-worker/README.md](inference-worker/README.md)に記載しています。

## 音声入力

マイク入力は、OSの既定入力デバイスを使用します。
システム音声は、OSの既定出力デバイスをloopback入力として開きます。

- Windowsのシステム音声はCPALのWASAPI loopbackを使用します。
- macOSのシステム音声はmacOS 14.6以降を対象とし、システム音声収録の許可が必要です。
- Linuxのシステム音声には対応していません。
- マイクとシステム音声を同時に混合する入力は未実装です。

実音声の翻訳は、VADが発話終了を検出した後に実行します。
「節」「文」「手動」の翻訳タイミングは現在選択できません。
実音声の途中テキストはまだ生成せず、発話中は「認識中」と表示します。

## オーバーレイ操作

字幕ウィンドウは透明、枠なし、常時最前面で表示します。
ロック中はクリックを背後のアプリへ通し、編集モードではヘッダーをドラッグして移動できます。

| 操作 | Windows | macOS |
|---|---|---|
| 開始と停止 | `Ctrl+Shift+T` | `Command+Shift+T` |
| ロック切り替え | `Ctrl+Shift+L` | `Command+Shift+L` |
| 表示切り替え | `Ctrl+Shift+H` | `Command+Shift+H` |

設定ウィンドウを閉じるとタスクトレイへ隠れます。
終了するときは、タスクトレイの「終了」を選びます。

macOSの透明ウィンドウにはTauriのprivate API設定を使用しています。
この構成はMac App Storeへの提出を前提にしていません。

## テスト

フロントエンドを検証します。

```powershell
pnpm typecheck
pnpm test
pnpm build
```

Rust側を検証します。

```powershell
cargo fmt --manifest-path src-tauri/Cargo.toml --all --check
cargo test --manifest-path src-tauri/Cargo.toml
cargo check --manifest-path src-tauri/Cargo.toml
```

Pythonワーカーを検証します。

```powershell
cd inference-worker
uv run --no-sync python -m unittest discover -s tests -v
```

このコマンドは、同期済みの端末用extraを維持したままテストします。

実機バックエンドは、必要なモデルとランタイムを用意した端末で個別に確認してください。
OpenVINOとCTranslate2のモデル本体は初回推論時にロードされるため、設定適用の成功だけでは実推論の成功を保証しません。
たとえばCUDA featureのコンパイルだけを確認する場合は、次のコマンドを使います。

```powershell
cargo check --manifest-path src-tauri/Cargo.toml --features whisper-cuda
```

## プライバシー

録音音声、文字起こし、翻訳はローカルプロセス内で処理します。
実行時のフロントエンドには外部サイトへの接続を許可していません。
モデル準備スクリプトを実行するときだけ、指定したHugging Faceモデルを取得するためにネットワークを使います。

OpenVINO STTは発話ごとに一時WAVをアプリのキャッシュへ書き、ワーカーの応答後に削除します。
プロセスが異常終了した場合は一時ファイルが残る可能性があるため、共有端末ではアプリのキャッシュも確認してください。
会話履歴を永続保存する機能は実装していません。

## モデルのライセンス

既定の翻訳モデル`facebook/nllb-200-distilled-600M`はCC BY-NC 4.0です。
このモデルは非商用利用を前提とし、帰属表示が必要です。
本リポジトリはモデルを再配布しないため、利用者がモデルカードとライセンスを確認して取得します。

別のモデルへ差し替える場合も、コードのライセンスとは別にモデルの利用条件を確認してください。
