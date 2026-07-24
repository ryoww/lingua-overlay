# Lingua Overlay

[English](README.en.md) | 日本語

Lingua Overlayは、PC内の音声をローカルで文字起こしし、翻訳結果を透明な字幕ウィンドウへ表示するデスクトップアプリです。

Tauri 2、React、TypeScript、Rust、Python 3.13で構成しています。現在開発中です。

## 概要

- 音声認識と翻訳は別のローカルワーカーで処理します。
- 原文字幕を先に表示し、翻訳完了後に同じ字幕を更新します。
- モック構成はモデルなしで起動できます。
- 実推論では端末に合ったビルド、Python環境、ローカルモデルが必要です。

| 端末 | STT | 翻訳 | Cargo feature |
|---|---|---|---|
| MacBook Air M1 | whisper.cpp Metal | CTranslate2 CPU / NLLB | `whisper-metal` |
| Windows Intel NPU / GPU | OpenVINO | CTranslate2 CPU / QuickMT | なし |
| Windows RTX | whisper.cpp CUDA | CTranslate2 CUDA / NLLB | `whisper-cuda` |

詳細は次の文書を参照してください。

- [アーキテクチャ](docs/architecture.md)
- [開発状況](docs/status.md)
- [現在の問題点](docs/current-issues.md)
- [改善提案](docs/improvements.md)
- [推論ワーカーの仕様](inference-worker/README.md)

## デモ

システム音声を入力にした双方向リアルタイム翻訳のデモです。

<video controls playsinline width="100%">
  <source src="https://raw.githubusercontent.com/ryoww/lingua-overlay/main/mov/demo.mp4" type="video/mp4">
</video>

[動画ファイルを開く](https://github.com/ryoww/lingua-overlay/tree/main/mov)

## ビルド手順

### 共通の前提

- Node.js 24.14.0
- pnpm 10.33.0
- stable Rust
- Python 3.13 / uv

WindowsではWebView2 RuntimeとMSVC C++ビルド環境、macOSではXcode Command Line Toolsが必要です。

### モック構成

```powershell
volta install node@24.14.0
volta install pnpm@10.33.0
pnpm install --frozen-lockfile
pnpm tauri dev
```

### MacBook Air M1

clone後、リポジトリ直下で次を実行します。

```bash
git clone https://github.com/ryoww/lingua-overlay.git
cd lingua-overlay
bash scripts/build-macos-m1.sh
```

スクリプトは依存関係とモデルを準備し、NLLBをCTranslate2 INT8へ変換して、whisper.cpp用モデルをダウンロードしたうえでMetal版release実行ファイルを作成します。

詳細は[MacBook Air M1向けビルド手順](docs/build-macos-m1.md)を参照してください。

### Windows

- [Intel NPU向けビルド手順](docs/build-windows-intel-npu.md)
- [RTX向けビルド手順](docs/build-windows-rtx.md)

モデルはGit管理外です。実推論で使用するモデルは端末ごとのビルド手順に従って準備してください。

## プライバシー

録音音声、文字起こし、翻訳はローカルプロセス内で処理します。

モデル準備スクリプトを実行するときだけ、指定したHugging Faceモデルの取得にネットワークを使用します。

OpenVINO STTは発話ごとに一時WAVをアプリのキャッシュへ書き、ワーカー応答後に削除します。異常終了時には一時ファイルが残る可能性があります。

会話履歴を永続保存する機能はありません。

## ライセンス

本リポジトリの自作コードは、ルートの[LICENSE](LICENSE)に記載したMIT Licenseで提供します。

MIT Licenseは、モデル、学習データ、変換済みモデル、依存ライブラリなど第三者の著作物には適用されません。それぞれの配布元のライセンスと利用条件に従ってください。

- [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M)：CC BY-NC 4.0（商用利用不可）
- [`quickmt/quickmt-ja-en`](https://huggingface.co/quickmt/quickmt-ja-en) / [`quickmt/quickmt-en-ja`](https://huggingface.co/quickmt/quickmt-en-ja)：CC BY 4.0
- [`openai/whisper-small`](https://huggingface.co/openai/whisper-small)と[`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo)：各モデルカードに記載されたライセンス
- [`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp)のGGMLモデル：モデルカードに記載されたライセンス

本リポジトリは`.gitignore`で`model/`を除外しており、モデルを再配布しません。モデルを取得・変換・利用するときは、各モデルカードとライセンスを確認してください。
