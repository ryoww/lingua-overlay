# プライバシーとモデルライセンス

[English version](en/privacy.md) | 日本語

## プライバシー

録音音声、文字起こし、翻訳はローカルプロセス内で処理します。

モデル準備スクリプトを実行するときだけ、指定したHugging Faceモデルの取得にネットワークを使用します。

OpenVINO STTは発話ごとに一時WAVをアプリのキャッシュへ書き、ワーカー応答後に削除します。

異常終了時には一時ファイルが残る可能性があります。

会話履歴を永続保存する機能は実装していません。

## モデルのライセンス

本リポジトリの自作コードは、ルートの[LICENSE](../LICENSE)に記載したMIT Licenseで提供します。

MIT Licenseは、モデル、学習データ、変換済みモデル、依存ライブラリなど第三者の著作物には適用されません。これらは、それぞれの配布元のライセンスと利用条件に従ってください。

- [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M)：CC BY-NC 4.0（商用利用不可）
- [`quickmt/quickmt-ja-en`](https://huggingface.co/quickmt/quickmt-ja-en) / [`quickmt/quickmt-en-ja`](https://huggingface.co/quickmt/quickmt-en-ja)：CC BY 4.0
- [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) と [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo)：各モデルカードに記載されたライセンス
- [`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp)のGGMLモデル：配布元のモデルリポジトリに記載されたライセンス

本リポジトリは`.gitignore`で`model/`を除外しており、モデルを再配布しません。利用者がモデルを取得・変換・利用するときは、各モデルカードとライセンスを確認してください。特にNLLBを使用する構成は、MIT Licenseによって商用利用が許可されるものではありません。
