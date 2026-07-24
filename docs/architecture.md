# Lingua Overlayのアーキテクチャ

[English version](en/architecture.md) | 日本語

Lingua Overlayは、画面表示、音声処理、実行制御、推論ランタイムを分離しています。

TauriのIPCとイベントが画面とRustコアをつなぎ、UTF-8のJSON LinesがRustコアと二つのPythonワーカーをつなぎます。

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
        Runtime["世代IDと発話IDの管理"]
        Audio["CPAL音声取得"]
        Processing["モノラル化、16 kHz化、Energy VAD"]
        STTQueue["STT latest-first queue"]
        TranslationQueue["翻訳 latest-first queue"]
        DirectWhisper["whisper.cpp direct engine"]
        SpeechAdapter["Speech worker adapterと一時WAV"]
        STTResult["STT result"]
        TranslationAdapter["Translation worker adapter"]
    end

    subgraph SpeechWorker["Python Speech worker"]
        SpeechProtocol["JSON Lines protocol"]
        OpenVINO["OpenVINO Whisper"]
    end

    subgraph TranslationWorker["Python Translation worker"]
        TranslationProtocol["JSON Lines protocol"]
        CT2["CTranslate2"]
        NLLB["NLLB 600M"]
        QuickMT["QuickMT 日英"]
    end

    Settings -->|commands| Commands
    Commands --> Config
    Commands --> Runtime
    Hardware --> Settings
    Audio --> Processing --> STTQueue
    STTQueue --> DirectWhisper
    STTQueue --> SpeechAdapter --> SpeechProtocol --> OpenVINO
    DirectWhisper --> STTResult
    OpenVINO --> STTResult
    STTResult -->|原文| Runtime
    STTResult -->|翻訳ジョブ| TranslationQueue
    TranslationQueue --> TranslationAdapter --> TranslationProtocol --> CT2
    CT2 --> NLLB
    CT2 --> QuickMT
    NLLB -->|翻訳| Runtime
    QuickMT -->|翻訳| Runtime
    Runtime -->|runtime-status| Settings
    Runtime -->|subtitle-update| Overlay
    Runtime -->|app-snapshot| Settings
    Config -->|settings.json| Disk[("OSのアプリ設定領域")]
    SpeechAdapter -->|一時WAV| Cache[("OSのアプリキャッシュ")]
```

Speech workerとTranslation workerは独立したPythonプロセスです。

片方の推論が遅くても、もう片方の要求と応答を同じ標準入出力で直列化しません。

## 実音声の処理

実音声は次の順序で処理します。

1. CPALがマイク、または既定の出力デバイスからPCMを取得します。混合入力では両方を別ストリームで同時に取得します。
2. Rustコアが各ストリームをモノラル化して16 kHzへ逐次リサンプリングし、混合入力では同じフレームをRMSを保ちやすいゲインでミックスします。
3. Energy VADが20 msフレームを評価し、発話の前後を含む音声区間を確定します。
4. 確定した音声をSTT待機キューへ追加します。
5. Speech engineが文字列と検出言語を返します。
6. Rustコアが原文字幕とSTT RTFを即時に配信します。
7. 翻訳が有効なら、同じ発話を翻訳待機キューへ追加します。
8. Translation workerが翻訳を返すと、同じ字幕へ翻訳文と翻訳時間を追加します。

翻訳に失敗しても、手順6で表示した原文字幕は残ります。

実行中のSTTと翻訳は強制的に中断しません。

## latest-first queue

STT待機キューと翻訳待機キューの容量はそれぞれ4です。

満杯の状態で新しい項目を追加すると、最も古い待機項目を削除して最新の項目を保持します。

処理中の項目は削除対象に含みません。

診断画面のキュー深度は、STT待機数と翻訳待機数の合計です。

入力より推論が遅い場合でも待機項目を無制限に蓄積しませんが、破棄された古い発話の字幕は生成されません。

## 結果の整合性

設定変更とセッション開始ごとにgeneration IDを更新します。

STTが確定した発話にはutterance IDを割り当てます。

字幕へ反映する時点で両方のIDを検証し、停止前の結果、変更前の設定による結果、古い発話の翻訳を破棄します。

Pythonワーカーの応答IDが現在の要求と一致しない場合も、その応答を読み飛ばして一致する応答を待ちます。

## ウォームアップ

設定適用後、Speech engineとTranslation engineを別スレッドで同時にウォームアップします。

実行状態は両方の完了までLoadingを維持します。

どちらかが失敗した場合は、成功扱いにせず既存のError遷移を使用します。

停止または設定変更時には、Speech workerとTranslation workerの両方へキャンセルを通知し、子プロセスを終了します。

## STTエンジン

STTはdirect engineとworker engineの二つの経路を持ちます。

direct engineは、Cargo featureで組み込んだ`whisper-rs`からGGMLモデルを直接読み込みます。

`whisper-cpu`、`whisper-metal`、`whisper-cuda`のうち、ビルド時に有効にしたバックエンドだけを選べます。

worker engineは発話を16 kHzのモノラルPCM WAVへ変換し、Speech workerのOpenVINO Whisperへ渡します。

Rust側から選べるOpenVINOデバイスはIntel NPUとIntel GPUです。

Whisperの言語指定は現在autoであり、日本語と英語だけには制限していません。

Pythonワーカーには`openvino_cpu`と`faster_whisper_cuda`もありますが、現在のTauri設定画面とRustのバックエンド列挙には接続していません。

## 翻訳エンジン

翻訳はTranslation workerのCTranslate2を使用し、CPUとCUDAのバックエンドを選べます。

NLLB 600Mでは、日本語を英語へ翻訳します。

日本語以外では、Whisperが返したISOコードをNLLBのsource languageへ変換し、対応言語を日本語へ翻訳します。

NLLB対応表にない言語や言語判定のない発話は、原文だけを表示して翻訳をスキップします。

QuickMTでは、日本語を英語へ、英語を日本語へ翻訳します。

QuickMTは日英専用なので、それ以外の言語を検出した場合は原文を残し、翻訳エラーを診断へ表示します。

Intel NPUとIntel GPUの既定プリセットはQuickMT、Mac M1とRTXの既定プリセットはNLLBです。

## Pythonワーカーの起動

アプリはSpeech用とTranslation用に、それぞれ独立した`WorkerClient`を保持します。

既定では`inference-worker/.venv/Scripts/python.exe`を使い、`-E -s -m lingua_inference_worker.cli`で起動します。

`-E`は親プロセスから継承したPython環境変数を無視し、`-s`はユーザーsite-packagesを無効にします。

起動時には`PYTHONHOME`、`PYTHONPATH`、`PYTHONSTARTUP`、`VIRTUAL_ENV`も消去します。

Windowsでは`CREATE_NO_WINDOW`を指定し、ワーカーごとのターミナルウィンドウを表示しません。

## 設定変更

設定画面の「変更を適用」は保存だけを行う操作ではありません。

Rustコアは次の順序で設定を切り替えます。

1. 設定値とハードウェアの対応を検証します。
2. モデルの存在とPythonワーカーのバックエンドを確認し、新しいエンジンを準備します。
3. 実行中のワーカー要求と音声セッションを停止します。
4. `settings.json`をOSのアプリ設定領域へ原子的に保存します。
5. 新しい設定を実行状態へ反映します。
6. STTと翻訳を並列にウォームアップします。
7. 両方が成功した時点でIdleへ遷移します。

モデルのロードに失敗した場合は、設定ファイルを更新しません。

## ウィンドウと権限

通常の設定ウィンドウと透明な字幕ウィンドウを別のWebViewとして作成します。

字幕ウィンドウのTauri capabilityは、イベント購読とドラッグ開始だけに限定しています。

ロック中は字幕ウィンドウをフォーカス不可にし、カーソルイベントを背後のアプリへ通します。

編集モードではフォーカスを有効にし、ヘッダーのドラッグ領域からウィンドウを移動できます。

本番CSPは自身のリソース、Tauri IPC、ローカルasset protocolだけを許可します。

## ローカルデータ

設定はOSのアプリ設定領域に`settings.json`として保存します。

モデルは既定でリポジトリ直下の`model/`から読み込みます。

OpenVINO STTで使う一時WAVはOSのアプリキャッシュ内に作成し、ワーカー要求が終わると削除します。

音声、文字起こし、翻訳を履歴ファイルとして保存する処理はありません。
