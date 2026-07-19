# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Environment

- **OS**: Ubuntu or Windows
- **Python**: 3.13 via `uv` (worker側)
- **Node.js / pnpm**: Voltaで固定（`node@24.14.0`、`pnpm@10.33.0`）
- **Rust**: 2024 edition対応のstable
- **LaTeX**: LuaLaTeX

## プロジェクトの全体像

Lingua Overlayは、ローカルSTTと機械翻訳を透明オーバーレイへ表示するTauri 2デスクトップアプリ。3層構成で、それぞれ異なる技術スタックを担当する。

- **画面 (React + TypeScript + Vite)** — `src/`
  - 単一の`App.tsx`が`?view=overlay`クエリで設定画面と字幕オーバーレイを切り替える。
  - `src/domain.ts`にSTT/翻訳バックエンド、プリセット、設定型を集約。
  - `src/transport.ts`はTauriが無い環境（vitest / vite dev）向けにモックtransportを返し、実行時は`@tauri-apps/api`のIPCへ差し替わる。
- **Rustコア (Tauri 2)** — `src-tauri/src/`
  - `lib.rs`: エントリ、tray、グローバルショートカット、windowセットアップ。
  - `commands.rs`: Tauri commands（`get_app_snapshot` / `save_settings` / `apply_settings` / `start_session` / `stop_session` / `set_overlay_state` / `run_benchmark` / `inject_demo_subtitle`）。`save_settings`は検証と保存のみ、`apply_settings`はさらにengine準備・session停止・runtime差し替えまで行う。
  - `runtime.rs`: 世代番号付きの実行状態、`SpeechEngine` / `TranslationEngine` trait、イベント名（`runtime-status` / `subtitle-update` / `app-snapshot`）。
  - `engines.rs`: 設定からSTT/翻訳エンジンの実体を作る。`whisper-*` featureが有効ならdirect engine、それ以外はworker engine（Pythonサブプロセス）。
  - `worker_client.rs`: Pythonワーカーへの JSON Lines クライアント。
  - `audio_processing.rs` / `audio_session.rs`: CPAL入力 → モノラル化 → 16 kHzリサンプリング → Energy VAD → 発話キュー。
  - `hardware.rs` / `config.rs` / `domain.rs`: ハードウェア検出、設定検証、共有型。
- **Python worker** — `inference-worker/`
  - Python 3.13の常駐プロセス。stdinでJSON Linesリクエストを受け、stdoutでレスポンス、stderrにログ。
  - `src/lingua_inference_worker/`: `cli.py`（エントリ）、`worker.py`（ディスパッチ）、`backends.py`（CTranslate2/OpenVINO/faster-whisper）、`protocol.py`、`probe.py`（環境確認）。
  - extras: `translation`（CTranslate2）、`openvino`（OpenVINO GenAI）、`cuda`（faster-whisper）。`model-prep` groupは変換用のPyTorch入り。

### 実行時のデータフロー

音声 → Rustコア（CPAL → VAD → キュー） → STT engine → 翻訳 engine → `subtitle-update` event → Reactオーバーレイ。設定変更は `validate → prepare engines → stop current session → 原子的save → replace_settings → publish snapshot` の順序で行い、途中失敗時は`settings.json`を更新しない（`commands.rs` の `apply_settings_inner`）。全ての推論結果は世代番号を持ち、古い世代のレスポンスは字幕へ反映しない。

### STTの2経路

- **direct engine**: `whisper-cpu` / `whisper-metal` / `whisper-cuda` Cargo featureで組み込む`whisper-rs`。ビルド時に選択。
- **worker engine**: 16 kHz mono PCM WAVを一時ファイル化してPythonワーカーへ渡す（OpenVINO NPU/GPU、faster-whisper CUDA）。

翻訳はすべてworker engine経由（CTranslate2 CPU/CUDA）。

### モデル配置

モデルはリポジトリへ同梱せず、リポジトリ直下の`model/`から読み込む（`.gitignore`済み）。実行時の暗黙ダウンロードは無い。設定画面のモデルパスは`./model/...`基準に組み立てられる。`LINGUA_MODEL_DIR`でworker側だけルート変更可。

### ウィンドウとcapability

`main`（設定）と`overlay`（字幕）の2つのwebview。`overlay`は透明・枠なし・常時最前面で、`capabilities/overlay.json`のpermissionは`core:event:default`と`core:window:allow-start-dragging`だけに限定（`lib.rs`の`config_tests`で検証される）。macOSの透明化にはTauriのprivate APIを使用（Mac App Store提出は想定していない）。

## よく使うコマンド

Frontendの検証:

```powershell
pnpm typecheck                       # tsc -b
pnpm test                            # vitest run
pnpm test -- src/App.test.tsx        # 単一ファイル
pnpm test -- -t "RTXプリセット"      # テスト名フィルタ
pnpm build                           # tsc + vite build
pnpm dev                             # vite単体（Tauri不要のモック）
pnpm tauri dev                       # Tauri経由でアプリ起動（既定はモック）
pnpm tauri dev --features whisper-metal    # M1
pnpm tauri dev --features whisper-cuda     # RTX
```

Rust側:

```powershell
cargo fmt --manifest-path src-tauri/Cargo.toml --all --check
cargo test --manifest-path src-tauri/Cargo.toml
cargo test --manifest-path src-tauri/Cargo.toml <name>       # 単一
cargo check --manifest-path src-tauri/Cargo.toml
cargo check --manifest-path src-tauri/Cargo.toml --features whisper-cuda
cargo run --manifest-path src-tauri/Cargo.toml --example whisper_smoke --features whisper-cuda
```

Python worker（`inference-worker/`にcdしてから）:

```powershell
uv sync --locked                                # モック/テストのみ
uv sync --locked --extra translation            # CTranslate2 CPU翻訳
uv sync --locked --extra translation --extra openvino   # Intel NPU
uv sync --locked --extra translation --extra cuda       # RTX（worker単体で使う場合）
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python -m unittest tests.test_worker -v   # 単一モジュール
uv run --no-sync lingua-inference-worker        # ワーカー単体起動
```

モデル準備（NLLB CTranslate2変換）:

```powershell
cd inference-worker
uv sync --locked --group model-prep
uv run --no-sync python scripts/prepare_models.py nllb --dry-run
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
```

Windows release build:

```powershell
scripts\build-windows-exe.ps1 -Features whisper-cuda -CudaPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" -LibClangPath "C:\Program Files\LLVM\bin"
```

## テストの前提

- `pnpm test`はjsdomで走り、`src/transport.ts`のモックtransportが標準的に注入される。Tauri IPCは呼ばれない。
- Rust側のテストはfeatureゲートの無い範囲だけカバーする。実推論のスモークは`examples/whisper_smoke.rs`（要CUDA feature + モデル）。
- Python workerのテストは`translation`/`openvino`/`cuda` extraが無い状態でも通るよう、基本環境ではモックとprotocolのみ検証する。
- 実バックエンドは対象ハードウェア + モデルを揃えた端末で個別に確認する（`docs/status.md`の「未検証の実機条件」を参照）。

## 既知の改善候補

未着手だが把握している技術的改善点（CI整備、エンジン準備キャッシュ粒度、言語対応表の一元化、一時WAV掃除など）は[`docs/improvements.md`](docs/improvements.md)にまとまっている。着手前に該当項目を確認する。

## 破壊的操作

- ツール（home-manager / brew / chezmoi / pre-commit / pip / npm 等）が auto-rename した `*.backup` / `*.orig` / `*.pre-*` 系を `rm` する前に、内容を `cat` して会話に出すか別ファイルに dump する。最低 1 回の表示を経てから削除する
  （理由: 自分が作ったファイルではないので、消すと「元に何が入っていたか」が永久に失われる。`/etc/zshenv` のような system-level 置き土産が紛れていても気づけなくなる）
- `model/` 以下は自動生成されるが、変換に時間もダウンロード帯域もかかる。中身を消す前に必ずユーザーへ確認する。

## スキル作成

新規 skill を作るとき、配置先を次の指針で決める:

- **project 固有** (`<repo>/.ccodex/skills/` に置く): 特定 repo のドメイン知識・規約・ファイルレイアウトに依存し、他 repo で使う見込みがない
- **グローバル** (`~/.ccodex/skills/` 直置き): 言語・ツール横断、複数 repo で再利用可能、運用ノウハウ
- **判断不能なとき**: ユーザーに「project 固有かグローバルか」を質問してから作成（理由: 後から移動するとパス参照が壊れやすい）

## 運用

**?or？** で終わったらコードの実装はせず、質問に答えるだけにしてください。
