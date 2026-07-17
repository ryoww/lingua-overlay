# 開発状況

この文書は、実装済みの機能と、設定画面に項目があっても動作が限定される機能を区別します。
対象は2026年7月17日時点のソースコードです。

## 動作経路

| 項目 | 状態 | 現在の動作 |
|---|---|---|
| 設定画面 | 実装済み | ハードウェア情報、バックエンド、モデル、デバイス、演算精度、診断値を表示します。 |
| モックセッション | 実装済み | モデルと音声デバイスを使わず、日英の字幕更新を確認できます。 |
| マイク入力 | 実装済み | OSの既定入力デバイスをCPALで開きます。 |
| Windowsシステム音声 | 実装済み | OSの既定出力デバイスをWASAPI loopbackで開きます。 |
| macOSシステム音声 | 条件付き | CPALのloopback対応に合わせてmacOS 14.6以降を対象とし、システム音声収録の許可が必要です。 |
| 混合入力 | 未実装 | 設定画面では選択できません。古い設定ファイルなどから値が残った場合も、設定適用時または開始前にエラーを返します。 |
| 音声前処理 | 実装済み | モノラル化、16 kHzへのリサンプリング、Energy VAD、発話キューを実装しています。 |
| 実音声の途中文字列 | 未実装 | 発話中は「認識中」と表示し、STT結果は発話終了後に確定表示します。 |
| whisper.cpp | 条件付き | 対応するCargo featureとGGMLモデルを用意したビルドで動きます。 |
| OpenVINO Whisper | 条件付き | Pythonの`openvino` extra、変換済みモデル、対応するIntel NPUまたはIntel GPUが必要です。 |
| NLLB翻訳 | 条件付き | Pythonの`translation` extraと変換済みCTranslate2モデルが必要です。 |
| RTX 4060 TiでのCUDA実推論 | 実機検証済み | CUDA Toolkit 12.8、whisper.cpp CUDA、CTranslate2 CUDA、GGML/NLLBモデルで確認済みです。 |
| 翻訳方向 | 実装済み | STTが日本語と判定した発話は英語へ、それ以外の言語はNLLB主要対応言語（英/中/韓/西/仏/独/葡/露/伊/蘭/土/越/泰/尼/印/波/瑞/丁/諾/希/ヘブ/ペル/ウル/亜など）を日本語へ翻訳します。NLLB対応表に含まれない言語、または言語判定が付かなかった発話は、原文だけを表示して翻訳をスキップします。 |
| 翻訳タイミング | 発話終了のみ | VADが発話終了を確定した後に一度だけ翻訳します。 |
| 透明オーバーレイ | 実装済み | 常時最前面、クリック透過、編集時のドラッグ移動に対応します。 |
| グローバルショートカット | 実装済み | 開始と停止、ロック、表示を切り替えます。 |
| 設定の永続化 | 実装済み | OSのアプリ設定領域へJSONを原子的に保存します。 |
| 会話履歴 | 未実装 | 文字起こしと翻訳を履歴として保存しません。 |
| インストーラー | 未実装 | Tauriのbundle設定は無効です。 |

## 手動設定とプリセット

設定画面は、端末から検出できないバックエンドを無効化します。
モデルと演算精度は利用者が選び、「変更を適用」でモデルパスとランタイムの利用可否を検証します。
whisper.cppは設定適用時にモデルをロードしますが、OpenVINOとCTranslate2は初回推論時にモデル本体をロードします。
このため、worker経由のバックエンドは設定適用後も「要実行時検証」と表示します。
デバイスと演算精度の選択肢はバックエンドごとに絞り、表示と実際の実行内容が食い違う組み合わせを保存しません。
OpenVINOの実行時には`computeType`を使わず、モデル変換時に決めた精度をそのまま使います。
このため、OpenVINOを選んだ設定画面では演算精度を「変換済みモデルで決定」と表示します。

「自動」プリセットは現在モック構成を選びます。
ハードウェアに応じて実モデルと演算精度を自動決定する処理は未実装です。
実推論にはM1、Intel NPU、RTXのプリセット、またはカスタム設定を使ってください。

### MacBook Air M1 16 GB

| 項目 | 設定 |
|---|---|
| プリセット | `m1_balanced` |
| STTバックエンド | `whisper_cpp_metal` |
| STTモデル | `whisper-small` |
| STTモデルパス | `./model/whisper/ggml-small-q5_1.bin` |
| 翻訳バックエンド | `ctranslate2_cpu` |
| 翻訳モデルパス | `./model/nllb-200-distilled-600M-ct2` |
| 起動feature | `whisper-metal` |

アプリは`pnpm tauri dev --features whisper-metal`で起動します。
翻訳用ワーカーは`uv sync --locked --extra translation`で準備します。

### Intel NPU搭載Windows

| 項目 | 設定 |
|---|---|
| プリセット | `intel_npu_balanced` |
| STTバックエンド | `openvino_npu` |
| STTモデル | `whisper-small` |
| STTモデルパス | `./model/whisper-small-openvino` |
| 翻訳バックエンド | `ctranslate2_cpu` |
| 翻訳モデルパス | `./model/nllb-200-distilled-600M-ct2` |
| 起動feature | なし |

ワーカーは`uv sync --locked --extra translation --extra openvino`で準備します。
OpenVINOがNPUを列挙するためのIntelドライバーも必要です。

### RTX 4060 Ti搭載Windows

| 項目 | 設定 |
|---|---|
| プリセット | `rtx_quality` |
| STTバックエンド | `whisper_cpp_cuda` |
| STTモデル | `whisper-large-v3-turbo` |
| STTモデルパス | `./model/whisper/ggml-large-v3-turbo.bin` |
| 翻訳バックエンド | `ctranslate2_cuda` |
| 翻訳モデルパス | `./model/nllb-200-distilled-600M-ct2` |
| 起動feature | `whisper-cuda` |

アプリは`pnpm tauri dev --features whisper-cuda`で起動します。
CTranslate2は`uv sync --locked --extra translation`で準備し、CUDA用のDLLとNVIDIAドライバーを別途整合させます。

CUDA Toolkit 12.8を導入したRTX 4060 Ti上で、WhisperのCUDAモデルロードと英語音声の実推論、NLLBのCTranslate2 CUDA翻訳を確認済みです。
単体スモークテストは`cargo run --manifest-path src-tauri/Cargo.toml --example whisper_smoke --features whisper-cuda`で実行します。

アプリは現在の空きVRAMを測定しません。
別のアプリがVRAMを使っている場合は、STTモデルを小さくするか、翻訳をCPUへ切り替えてください。

## 設定項目の制約

翻訳タイミングは、設定型と設定画面の両方で発話終了だけを選べます。
以前の設定ファイルに`clause`、`sentence`、`manual`が残っている場合は、読み込み時に`utterance_end`へ正規化します。

字幕保持時間は確定字幕のフェードアウトへ反映されます。
字幕位置の値は保存されますが、位置プリセットには接続していません。
背景の濃さ、文字倍率、原文行数、翻訳行数も字幕表示へ反映されます。

OpenVINO CPU STTとfaster-whisper CUDA STTはPythonワーカーに実装されています。
現在のRustバックエンドと設定画面からは選べないため、アプリの動作経路には含めていません。

構成テストはモック専用であり、結果をシミュレーションとして表示します。
実バックエンドを選んだ状態では、内容が既知の音声サンプルが未実装であることを示すエラーを返します。
実機の性能は、セッション中に表示されるSTT RTF、翻訳時間、キュー深度を使って確認します。

Pythonワーカーで実行中の要求は、停止時に子プロセスを終了してキャンセルします。
whisper.cppのネイティブ推論は途中で中断できないため、停止操作は処理中の一発話が戻るまで待つ場合があります。

## 未検証の実機条件

ソースコードと自動テストだけでは、次の条件を確認できません。

- MacBook Air M1でのMetalビルドと長時間動作。
- Intel NPUドライバーとOpenVINO 2026.2の組み合わせ。
- WindowsとmacOSでのシステム音声収録権限の初回導線。
- 実会話での発話分割、言語判定、翻訳品質。

各端末では同じ音声を使い、STT RTF、翻訳時間、キュー深度、メモリ使用量を記録してください。
推論キューが増え続ける構成は、モデルか演算精度を軽くして再試験します。
