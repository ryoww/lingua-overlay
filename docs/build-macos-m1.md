# MacBook Air M1でpullしてビルドする

[English version](en/build-macos-m1.md) | 日本語

対象はApple Silicon搭載MacBook Air M1とmacOS 14.6以降です。
STTにはwhisper.cppのMetalバックエンドを使い、翻訳にはCTranslate2のCPUバックエンドを使います。

`model/`はGit管理対象外です。
`git clone`や`git pull`ではモデルを取得できないため、各端末で準備してください。

## 初回だけ行うセットアップ

### 開発ツールを導入する

Xcode Command Line Toolsを導入します。

```bash
xcode-select -p || xcode-select --install
```

[Homebrew](https://brew.sh/)を導入済みの状態で、CMake、LLVM、uvを導入します。

```bash
brew install cmake llvm uv
```

[Node.jsのバージョン管理ツール（nvm、fnm、asdfなど）の公式手順](https://nodejs.org/en/download/package-manager)と[Rustの公式手順](https://www.rust-lang.org/tools/install)で、Node.jsのバージョン管理ツールとRustを導入します。
新しいターミナルを開いた後、使用するツールの手順に従ってNode.js 24.14.0とpnpm 10.33.0を有効にします。

```bash
node --version  # v24.14.0
pnpm --version  # 10.33.0
rustup default stable
```

whisper-rsのbindgenがHomebrew版libclangを参照できるようにします。

```bash
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
```

新しいターミナルでも必要になるため、同じ環境変数をシェル設定へ追加してください。

### リポジトリを取得する

```bash
git clone https://github.com/ryoww/lingua-overlay.git
cd lingua-overlay
pnpm install --frozen-lockfile
```

依存関係とモデルの準備、Metal feature付きreleaseビルドまでをまとめて行う場合は、リポジトリ直下から次を実行できます。

```bash
bash scripts/build-macos-m1.sh
```

このスクリプトはNode.js、pnpm、Rust、uv、Homebrew LLVM、Xcode Command Line Toolsが導入済みであることを確認します。
NLLBをCTranslate2 INT8へ変換し、whisper.cpp用`ggml-small-q5_1.bin`をダウンロードします。
モデルがすでに存在する場合はSHA-256を検証して再利用します。

PythonワーカーはPython 3.13を使用します。

```bash
cd inference-worker
uv sync --locked --extra translation
cd ..
```

## モデルを準備する

上記のスクリプトを実行した場合、この節のNLLB変換とWhisperモデル配置は完了しています。
手動で準備する場合は次の手順を使用します。

必要な配置は次のとおりです。

```text
model/
├── nllb-200-distilled-600M-ct2/
└── whisper/
    └── ggml-small-q5_1.bin
```

### NLLBを変換する

既存モデルを先に確認します。

```bash
find model/nllb-200-distilled-600M-ct2 -maxdepth 1 -type f -print 2>/dev/null
```

モデルが存在しない場合だけ変換します。

```bash
cd inference-worker
uv sync --locked --group model-prep
uv run --no-sync python scripts/prepare_models.py nllb --dry-run
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
uv sync --locked --extra translation
cd ..
```

`model-prep`には変換時だけ必要なPyTorchが含まれます。
変換後はMacで使用する`translation` extraへ必ず戻します。

変換先が空でない場合、スクリプトは停止します。
通常手順では`--force`を使用しません。

### Whisperモデルを配置する

whisper.cppと互換性のある`ggml-small-q5_1.bin`を取得するか、別の端末からコピーします。

```bash
mkdir -p model/whisper
cp -n "/path/to/ggml-small-q5_1.bin" model/whisper/
test -s model/whisper/ggml-small-q5_1.bin
```

既存ファイルを上書きしないため、コピーには`-n`を付けています。
配布元としては[whisper.cpp公式モデルリポジトリ](https://huggingface.co/ggerganov/whisper.cpp)を使用できます。

## ビルド前に検証する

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

## 開発モードで起動する

```bash
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
pnpm tauri dev --features whisper-metal
```

設定画面で「M1 Air・バランス」を選び、「変更を適用」を押します。

選択される構成は次のとおりです。

```text
STT: whisper_cpp_metal
STT model: ./model/whisper/ggml-small-q5_1.bin
Translation: ctranslate2_cpu
Translation model: ./model/nllb-200-distilled-600M-ct2
```

## 実音声を確認する

最初にマイク入力を選び、日本語と英語の短い文を発話します。

次の項目を確認します。

- 原文が発話終了後に表示される。
- 日本語は英語へ、英語は日本語へ翻訳される。
- 診断画面のSTT RTF、翻訳時間、キュー深度が更新される。
- 停止後に古い推論結果が字幕へ追加されない。

初回起動時は、macOSのマイク権限を許可してください。
システム音声を使う場合は、システム設定のプライバシー設定でシステム音声収録を許可します。

CoreAudio loopbackの実装はmacOS実機で未検証です。
既知の音声を再生し、字幕が更新されることを端末上で確認してください。

## release実行ファイルをビルドする

現在はインストーラーを作らず、release実行ファイルだけを生成します。

```bash
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
pnpm tauri build --no-bundle --features whisper-metal
```

生成物は次の場所です。

```text
src-tauri/target/release/lingua-overlay
```

この実行ファイルは、リポジトリ内のPythonワーカー、仮想環境、モデルを参照します。
実行ファイルだけを別の場所へコピーしても、実推論環境としては動作しません。

## 2回目以降にpullして更新する

pull前に作業状態を確認します。

```bash
cd /path/to/lingua-overlay
git status --short
```

出力がある場合はpullせず、変更内容を確認してから自分でcommitまたは退避してください。
作業ツリーが安全な状態になってから更新します。

```bash
git pull --ff-only origin main
pnpm install --frozen-lockfile

cd inference-worker
uv sync --locked --extra translation
cd ..
```

`git reset --hard`や既存モデルの削除は更新手順に使用しません。
モデルはpullされないため、更新後も存在を確認します。

```bash
test -s model/whisper/ggml-small-q5_1.bin
find model/nllb-200-distilled-600M-ct2 -maxdepth 1 -type f -print
```

更新後の短い確認手順は次のとおりです。

```bash
pnpm typecheck
pnpm test

cd inference-worker
uv run --no-sync python -m unittest discover -s tests -v
cd ..

cargo check --manifest-path src-tauri/Cargo.toml --features whisper-metal
pnpm tauri build --no-bundle --features whisper-metal
```

## トラブルシューティング

### libclangが見つからない

```bash
brew --prefix llvm
ls "$(brew --prefix llvm)/lib/libclang.dylib"
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
```

### CTranslate2が利用できない

runtime用extraを再同期し、ワーカーのprobe結果を確認します。

```bash
cd inference-worker
uv sync --locked --extra translation
printf '%s\n' '{"id":"probe-1","method":"probe","params":{}}' | uv run --no-sync lingua-inference-worker
```

単なる`uv run`はextraなしで環境を再同期する場合があります。
同期済み環境を使うコマンドには`--no-sync`を付けます。

### モデルが見つからない

```bash
test -s model/whisper/ggml-small-q5_1.bin
find model/nllb-200-distilled-600M-ct2 -maxdepth 1 -type f -print
```

ファイル名と大文字小文字を既定パスに合わせてください。

### システム音声を取得できない

macOSが14.6以降であること、システム音声収録権限、既定出力デバイスを確認します。
権限を許可しても取得できない場合は、マイク入力でパイプラインを切り分けてください。

## 公式資料

- [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/)
- [Node.jsのバージョン管理](https://nodejs.org/en/download/package-manager)
- [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
- [Install Rust](https://www.rust-lang.org/tools/install)
- [whisper.cpp model documentation](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md)
