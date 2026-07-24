# 開発状況

[English version](en/status.md) | 日本語

この文書は、実装済みの機能、条件付きで動く機能、未実装の機能を区別します。

対象は2026年7月24日時点のソースコードです。

実機で確認した性能と障害は[現在の問題点](current-issues.md)を参照してください。

## 動作経路

| 項目 | 状態 | 現在の動作 |
|---|---|---|
| 設定画面 | 実装済み | ハードウェア情報、バックエンド、モデル、デバイス、演算精度、診断値を表示します。 |
| モックセッション | 実装済み | モデルと音声デバイスを使わず、日英の字幕更新を確認できます。 |
| マイク入力 | 実装済み | OSの既定入力デバイスをCPALで開きます。 |
| Windowsシステム音声 | 実装済み | OSの既定出力デバイスをWASAPI loopbackで開きます。 |
| macOSシステム音声 | 条件付き | macOS 14.6以降を対象とし、システム音声収録の許可が必要です。 |
| 混合入力 | 実装済み（条件付き） | WindowsまたはmacOS 14.6以降で、マイクと既定のシステム出力を別ストリームで取得し、16kHzへリサンプルしてRMSを保ちやすいゲインでミックスします。 |
| 音声前処理 | 実装済み | モノラル化、16 kHzへのリサンプリング、Energy VADを実装しています。 |
| 発話途中の文字列 | 未実装 | 発話中は「認識中」と表示し、STT結果は発話終了後に確定します。 |
| STTと翻訳の分離 | 実装済み | 独立した待機キュー、実行スレッド、Pythonワーカーを使用します。 |
| 原文の先行表示 | 実装済み | STT完了時に原文を表示し、翻訳完了後に同じ字幕を更新します。 |
| latest-first queue | 実装済み | 各キューは容量4で、満杯時は最も古い待機項目を削除します。 |
| 結果の世代管理 | 実装済み | generation IDとutterance IDが一致しない古い結果を破棄します。 |
| 並列ウォームアップ | 実装済み | STTと翻訳を別スレッドで同時にウォームアップします。 |
| whisper.cpp | 条件付き | 対応するCargo featureとGGMLモデルを用意したビルドで動きます。 |
| OpenVINO Whisper | 条件付き | Pythonの`openvino` extra、変換済みモデル、対応するIntel NPUまたはIntel GPUが必要です。 |
| NLLB翻訳 | 条件付き | CTranslate2変換済みNLLBモデルと`translation` extraが必要です。 |
| QuickMT翻訳 | 条件付き | 日英または英日専用で、二方向のCTranslate2モデルと`translation` extraが必要です。 |
| RTX 4060 TiでのCUDA実推論 | 実機検証済み | CUDA Toolkit 12.8、whisper.cpp CUDA、CTranslate2 CUDA、GGMLとNLLBモデルで確認済みです。 |
| Intel Core Ultra 7 155UでのQuickMT | 実機検証済み | CTranslate2 CPU、INT8、beam size 1で日英98 ms、英日83 msのウォーム済み単文を確認しました。 |
| 翻訳タイミング | 発話終了のみ | VADが発話終了を確定し、STTが完了した後に翻訳します。 |
| 透明オーバーレイ | 実装済み | 常時最前面、クリック透過、編集時のドラッグ移動に対応します。 |
| グローバルショートカット | 実装済み | 開始と停止、ロック、表示を切り替えます。 |
| 設定の永続化 | 実装済み | OSのアプリ設定領域へJSONを原子的に保存します。 |
| 会話履歴 | 未実装 | 文字起こしと翻訳を履歴として保存しません。 |
| インストーラー | 未実装 | Tauriのbundle設定は無効です。 |

## 言語の扱い

Whisperはすべてのプリセットで多言語の自動判定を使用します。

日本語と英語だけに候補を制限する処理は未実装です。

翻訳できる言語は選択したモデルで異なります。

| 翻訳モデル | 日本語入力 | 英語入力 | その他の入力 |
|---|---|---|---|
| QuickMT | 英語へ翻訳 | 日本語へ翻訳 | 翻訳せず原文を維持し、診断へエラーを表示 |
| NLLB 600M | 英語へ翻訳 | 日本語へ翻訳 | 対応言語なら日本語へ翻訳 |

NLLBではWhisperが返したISOコードをNLLBのsource languageへ変換します。

対応表にない言語や言語判定のない発話は、原文だけを表示して翻訳をスキップします。

QuickMTを選んだ状態で英語と日本語以外を検出した場合も、翻訳失敗によって原文字幕を消しません。

## 手動設定とプリセット

設定画面は、端末から検出できないバックエンドを無効化します。

モデルと演算精度は利用者が選び、「変更を適用」でモデルパスとランタイムの利用可否を検証します。

whisper.cppは設定適用時にモデルをロードし、OpenVINOとCTranslate2はウォームアップ時にモデル本体をロードします。

OpenVINOの演算精度は変換済みモデルで決まるため、設定画面では「変換済みモデルで決定」と表示します。

「自動」プリセットは現在モック構成を選びます。

ハードウェアに応じて実モデルを自動決定する処理は未実装です。

### MacBook Air M1 16 GB

| 項目 | 設定 |
|---|---|
| プリセット | `m1_balanced` |
| STT | `whisper_cpp_metal`、`whisper-small` |
| STTモデルパス | `./model/whisper/ggml-small-q5_1.bin` |
| 翻訳 | `ctranslate2_cpu`、NLLB 600M、INT8 |
| 翻訳モデルパス | `./model/nllb-200-distilled-600M-ct2` |
| Cargo feature | `whisper-metal` |

### Intel NPU搭載Windows

| 項目 | 設定 |
|---|---|
| プリセット | `intel_npu_balanced` |
| STT | `openvino_npu`、`whisper-small` |
| STTモデルパス | `./model/whisper-small-openvino` |
| 翻訳 | `ctranslate2_cpu`、QuickMT、INT8 |
| 翻訳モデルパス | `./model/quickmt-ja-en-ct2` |
| Cargo feature | なし |

### Intel GPU搭載Windows

| 項目 | 設定 |
|---|---|
| プリセット | `intel_gpu_balanced` |
| STT | `openvino_gpu`、`whisper-small` |
| STTモデルパス | `./model/whisper-small-openvino` |
| 翻訳 | `ctranslate2_cpu`、QuickMT、INT8 |
| 翻訳モデルパス | `./model/quickmt-ja-en-ct2` |
| Cargo feature | なし |

### RTX 4060 Ti搭載Windows

| 項目 | 設定 |
|---|---|
| プリセット | `rtx_quality` |
| STT | `whisper_cpp_cuda`、`whisper-large-v3-turbo` |
| STTモデルパス | `./model/whisper/ggml-large-v3-turbo.bin` |
| 翻訳 | `ctranslate2_cuda`、NLLB 600M、float16 |
| 翻訳モデルパス | `./model/nllb-200-distilled-600M-ct2` |
| Cargo feature | `whisper-cuda` |

既存の設定ファイルは、プリセットの既定値を変更しても自動では上書きしません。

Intel向けの保存済みNLLB設定をQuickMTへ切り替える場合は、Intelプリセットを選び直して「変更を適用」を押してください。

## 設定項目の制約

翻訳タイミングは発話終了だけを選べます。

以前の設定ファイルに`clause`、`sentence`、`manual`が残っている場合は、読み込み時に`utterance_end`へ正規化します。

字幕保持時間、背景の濃さ、文字倍率、原文行数、翻訳行数は字幕表示へ反映されます。

字幕位置の値は保存されますが、位置プリセットには接続していません。

OpenVINO CPU STTとfaster-whisper CUDA STTはPythonワーカーに実装されていますが、現在のRustバックエンドと設定画面からは選べません。

構成テストはモック専用です。

実バックエンドの性能は、セッション中のSTT RTF、翻訳時間、キュー深度で確認します。

Pythonワーカーの要求は、停止時または設定変更時に子プロセスを終了してキャンセルします。

whisper.cppのネイティブ推論は途中で中断できないため、停止操作が処理中の一発話を待つ場合があります。

## 未検証の実機条件

- MacBook Air M1でのMetalビルドと長時間動作。
- Intel NPUドライバーとOpenVINO 2026.2系の組み合わせ。
- WindowsとmacOSでのシステム音声収録権限の初回導線。
- `C:\Users\ryo\Videos\jobs.mp4`を用いた、音声取得から字幕更新までの再現可能な通し測定。
- 実会話での発話分割、言語判定、翻訳品質。

各端末では同じ音声を使い、STT RTF、翻訳時間、キュー深度、メモリ使用量を記録してください。

## オーバーレイ操作

| 操作 | Windows | macOS |
|---|---|---|
| 開始と停止 | `Ctrl+Shift+T` | `Command+Shift+T` |
| ロック切り替え | `Ctrl+Shift+L` | `Command+Shift+L` |
| 表示切り替え | `Ctrl+Shift+H` | `Command+Shift+H` |

設定ウィンドウを閉じるとタスクトレイへ隠れます。終了するときはタスクトレイの「終了」を選びます。
