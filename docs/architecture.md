# Lingua Overlayのアーキテクチャ

Lingua Overlayは、画面表示、リアルタイム制御、推論ランタイムを分離しています。
TauriのIPCとイベントが画面とRustコアをつなぎ、UTF-8のJSON LinesがRustコアとPythonワーカーをつなぎます。

## コンポーネント

```mermaid
flowchart TB
    subgraph UI["Tauri WebView"]
        Settings["React設定画面"]
        Overlay["React字幕オーバーレイ"]
    end

    subgraph Core["Rustアプリケーションコア"]
        Commands["Tauri commands"]
        Config["設定検証と永続化"]
        Hardware["ハードウェア検出"]
        Runtime["世代管理とイベント配信"]
        Audio["CPAL音声取得"]
        Processing["モノラル化、16 kHz化、Energy VAD"]
        Queue["発話キュー"]
        DirectWhisper["whisper.cpp direct engine"]
        TempWav["worker adapterと一時WAV"]
    end

    subgraph Worker["Python 3.13 inference-worker"]
        Protocol["JSON Lines protocol"]
        OpenVINO["OpenVINO Whisper"]
        CT2["CTranslate2 NLLB"]
    end

    Settings -->|commands| Commands
    Commands --> Config
    Commands --> Runtime
    Hardware --> Settings
    Audio --> Processing --> Queue
    Queue --> DirectWhisper
    Queue --> TempWav --> Protocol
    Protocol --> OpenVINO
    Protocol --> CT2
    DirectWhisper --> Runtime
    OpenVINO --> Runtime
    CT2 --> Runtime
    Runtime -->|runtime-status| Settings
    Runtime -->|subtitle-update| Overlay
    Runtime -->|app-snapshot| Settings
    Config -->|settings.json| Disk[("OSのアプリ設定領域")]
    TempWav -->|一時WAV| Cache[("OSのアプリキャッシュ")]
```

## 実音声の処理

実音声は次の順序で処理します。

1. CPALが既定のマイク、または既定の出力デバイスからPCMを取得します。
2. Rustコアが多チャンネル音声をモノラルへ混合し、16 kHzへ逐次リサンプリングします。
3. Energy VADが20 msフレームを評価し、発話の前後を含む音声区間を確定します。
4. 発話キューが確定した音声をSTTエンジンへ渡します。
5. STTエンジンが文字列と検出言語を返します。
6. 検出言語が日本語なら英語へ、英語なら日本語へNLLBで翻訳します。
7. RustコアがSTT RTF、翻訳時間、字幕をイベントとして配信します。

キューには上限があります。
推論が音声入力へ追いつかずキューが満杯になると、新しい発話を破棄して実行状態へエラーを表示します。

## STTエンジン

STTは二つの実行経路を持ちます。

**direct engine**は、Cargo featureで組み込んだ`whisper-rs`からGGMLモデルを直接読み込みます。
`whisper-cpu`、`whisper-metal`、`whisper-cuda`のうち、ビルド時に有効にしたバックエンドだけを選べます。

**worker engine**は、発話を16 kHzのモノラルPCM WAVへ変換し、PythonワーカーのOpenVINO Whisperへ渡します。
Rust側から選べるデバイスはIntel NPUとIntel GPUです。

Pythonワーカー自体には`openvino_cpu`と`faster_whisper_cuda`もありますが、現在のTauri設定画面とRustのバックエンド列挙には接続していません。

## 翻訳エンジン

翻訳はPythonワーカーのCTranslate2を使用します。
CPUとCUDAのバックエンドを選べます。

STTが返した言語が日本語なら`jpn_Jpan`から`eng_Latn`へ翻訳します。
日本語以外なら、Whisperが返したISOコード（英語、中国語、韓国語、スペイン語、フランス語、ドイツ語などNLLB主要対応言語）を`nllb_source_code`でNLLBのsource languageへ変換し、`jpn_Jpan`へ翻訳します。
NLLB対応表に含まれない言語、または言語判定が付かなかった発話は翻訳せず原文だけを表示します。

## 設定変更

設定画面の「変更を適用」は、保存だけを行う操作ではありません。
Rustコアは次の順序で設定を切り替えます。

1. 設定値とハードウェアの対応を検証します。
2. モデルの存在とPythonワーカーのバックエンドを確認し、新しいエンジンを準備します。
3. 実行中のワーカー要求と音声セッションを停止します。
4. `settings.json`をOSのアプリ設定領域へ原子的に保存します。
5. 新しい設定を実行状態へ反映し、画面へスナップショットを配信します。

モデルのロードに失敗した場合は、設定ファイルを更新しません。
各セッションには世代番号を割り当てるため、停止前の推論が遅れて完了しても、新しい字幕へ混入しません。

## ウィンドウと権限

通常の設定ウィンドウと、透明な字幕ウィンドウを別のWebViewとして作成します。
字幕ウィンドウのTauri capabilityは、イベント購読とドラッグ開始だけに限定しています。

ロック中は字幕ウィンドウをフォーカス不可にし、カーソルイベントを背後のアプリへ通します。
編集モードではフォーカスを有効にし、ヘッダーのドラッグ領域からウィンドウを移動できます。

本番CSPは自身のリソース、Tauri IPC、ローカルasset protocolだけを許可します。
macOSの透明化にはTauriのprivate API設定を使用しています。

## ローカルデータ

設定はOSのアプリ設定領域に`settings.json`として保存します。
モデルは既定でリポジトリ直下の`model/`から読み込みます。

OpenVINO STTで使う一時WAVはOSのアプリキャッシュ内に作成し、ワーカー要求が終わると削除します。
音声、文字起こし、翻訳を履歴ファイルとして保存する処理はありません。
