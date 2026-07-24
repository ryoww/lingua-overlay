# Windows RTX向け実推論ビルド手順

[English version](en/build-windows-rtx.md) | 日本語

この手順は、NVIDIA GPUを搭載したWindows PCで、whisper.cpp CUDAとCTranslate2 CUDAを使うためのものです。
現在の検証対象はRTX 4060 Ti 16 GB、Windows 11、Python 3.13です。
生成するexeはモデルとPythonワーカーを内包しないため、リポジトリの配置を維持して起動します。

## 必要なソフトウェア

次の開発環境を用意します。

- Visual Studio Build Toolsの「C++によるデスクトップ開発」とWindows SDK。
- Microsoft Edge WebView2 Runtime。
- Rustupのstable MSVCツールチェーン。
- Volta、Node.js 24.14.0、pnpm 10.33.0。
- uv 0.11以降。
- NVIDIAドライバーとCUDA Toolkit 12.x。
- LLVMのlibclang.dll。

CTranslate2のWindows GPU wheelはCUDA 12.xを必要とします。
この環境ではCUDA Toolkit 12.8を使用しました。
whisper-rsのCUDAビルドはbindgenを使うため、LLVMのlibclang.dllも必要です。

管理者権限で導入する場合の例です。

~~~powershell
winget install --id Nvidia.CUDA --version 12.8 --exact --source winget
winget install --id LLVM.LLVM --exact --source winget
~~~

新しいPowerShellを開き、次を確認します。

~~~powershell
nvcc --version
Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cublas64_12.dll"
Test-Path "C:\Program Files\LLVM\bin\libclang.dll"
nvidia-smi
~~~

## リポジトリを更新する

作業中の変更がないことを確認してから、fast-forwardだけを許可して更新します。

~~~powershell
cd C:\path\to\lingua-overlay
git status --short
git pull --ff-only origin main
pnpm install --frozen-lockfile
~~~

git status --shortに変更がある場合は、pullを実行せず内容を確認します。

## Pythonワーカーを準備する

NLLBの変換と実行に必要な依存関係を分けて同期します。

~~~powershell
cd inference-worker
uv sync --locked --group model-prep
~~~

NLLBをCTranslate2 INT8形式へ変換します。

~~~powershell
uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
~~~

変換後は、実行時に必要なtranslation extraだけへ戻します。

~~~powershell
uv sync --locked --extra translation
~~~

実行時のプローブを確認します。

~~~powershell
'{"id":"probe-rtx","method":"probe","params":{}}' | uv run --no-sync lingua-inference-worker
~~~

次の値を確認します。

~~~text
devices.cuda.count >= 1
backends.ctranslate2_cuda.available == true
backends.ctranslate2_cpu.available == true
~~~

## Whisperモデルを配置する

次のファイルをリポジトリ直下へ配置します。

~~~text
model/whisper/ggml-large-v3-turbo.bin
~~~

whisper.cpp互換の配布元から取得したモデルを使用してください。
取得後にSHA-256を確認する場合の例です。

~~~powershell
Get-FileHash .\model\whisper\ggml-large-v3-turbo.bin -Algorithm SHA256
~~~

## CUDA版exeをビルドする

付属スクリプトはCUDA ToolkitとLLVMを自動検出します。

~~~powershell
cd ..
.\scripts\build-windows-exe.ps1 -Features whisper-cuda
~~~

自動検出できない場合は明示します。

~~~powershell
.\scripts\build-windows-exe.ps1 -Features whisper-cuda -CudaPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" -LibClangPath "C:\Program Files\LLVM\bin"
~~~

生成物は次の場所です。

~~~text
src-tauri\target\release\lingua-overlay.exe
~~~

このexeはリポジトリ直下のmodelとinference-worker/.venvを実行時に参照します。
exeだけを別フォルダへコピーしても実推論はできません。

## アプリで実推論を開始する

exeをリポジトリ直下から起動します。

~~~powershell
.\src-tauri\target\release\lingua-overlay.exe
~~~

設定画面で次の構成を選びます。

~~~text
構成プリセット: RTX・高精度
STT: whisper.cpp / CUDA / large-v3-turbo
翻訳: CTranslate2 / CUDA / NLLB-200 distilled-600M / float16
音声入力: マイクまたはシステム音声
~~~

「変更を適用」を押してから「開始」を押します。
初回のモデルロードには時間がかかるため、字幕が表示されるまで停止しないでください。

## 実推論の単体スモークテスト

リポジトリには、GGML Whisperモデルを直接ロードするRustスモークテストを含めています。
16 kHz、mono、16-bit PCMのWAVを用意して実行します。

~~~powershell
cd C:\path\to\lingua-overlay
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:CUDA_PATH = $cuda
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
$env:Path = "$cuda\bin;$cuda\lib\x64;C:\Program Files\LLVM\bin;$env:Path"
cargo run --manifest-path src-tauri/Cargo.toml --example whisper_smoke --features whisper-cuda -- .\model\whisper\ggml-large-v3-turbo.bin .\.cache\whisper-smoke-16k.wav
~~~

成功すると、language=Some("en")とtext=...が表示されます。
このテストはアプリの音声デバイスを使わず、WhisperのCUDAモデルロードと実推論だけを確認します。

翻訳側の実推論は次で確認できます。

~~~powershell
cd inference-worker
$request = '{"id":"translate-rtx","method":"translate","params":{"text":"Hello, how are you?","sourceLanguage":"en","targetLanguage":"ja","backend":"ctranslate2_cuda","modelPath":"model\\nllb-200-distilled-600M-ct2","computeType":"float16","beamSize":1}}'
$request | uv run --no-sync lingua-inference-worker
~~~

応答のokがtrueで、backendがctranslate2_cudaになっていればGPU翻訳が実行されています。

## トラブルシューティング

### cublas64_12.dll is not found

CUDA Toolkit 12.xのbinディレクトリが現在のプロセスのPATHにあるか確認します。
新しいPowerShellを開くか、上記のenv:Path設定を実行してからワーカーを起動します。

### Unable to find libclang

LIBCLANG_PATHをlibclang.dllが存在するディレクトリへ設定します。

~~~powershell
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
~~~

### whisper-cudaのCargoビルドが失敗する

CUDA Toolkit、Visual Studio C++、LLVM、Windows SDKの順に確認します。
cargo check --manifest-path src-tauri/Cargo.toml --features whisper-cudaで、exeを作る前に原因を切り分けます。

### モデルが見つからない

アプリはカレントディレクトリと実行ファイルの祖先から、inference-worker/pyproject.tomlを含むリポジトリルートを探します。
リポジトリ外へexeだけを移動せず、modelとinference-workerを含む構成で起動します。

## 検証済みの実機結果

RTX 4060 Ti 16 GB上で、次を確認済みです。

- CUDA Toolkit 12.8でwhisper-cudaのCargoビルドが成功。
- ggml-large-v3-turbo.binをCUDAへロードできる。
- TTSで生成した英語音声をWhisper CUDAで文字起こしできる。
- NLLB-200 distilled-600M INT8をCTranslate2 CUDAで翻訳できる。
- src-tauri\target\release\lingua-overlay.exeが起動する。

MacBook Air M1とIntel NPU PCは、このWindows実機とは別に、各OSの手順でモデル変換と実機プローブを実行してください。

## 公式資料

- [CTranslate2 installation](https://opennmt.net/CTranslate2/installation.html)
- [CTranslate2 hardware support](https://opennmt.net/CTranslate2/hardware_support.html)
- [CUDA Toolkit downloads](https://developer.nvidia.com/cuda-downloads)
- [LLVM releases](https://github.com/llvm/llvm-project/releases)
