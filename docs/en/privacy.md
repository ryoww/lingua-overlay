# Privacy and Model Licenses

English | [日本語](../privacy.md)

## Privacy

Recorded audio, transcription, and translation are processed in local processes.

Network access is used only when the model-preparation scripts download the specified Hugging Face models.

OpenVINO STT writes a temporary WAV for each utterance to the app cache and deletes it after the worker responds.

Temporary files may remain after an abnormal exit.

Conversation history is not persisted.

## Model licenses

Original code in this repository is provided under the MIT License described in the root [LICENSE](../../LICENSE).

The MIT License does not apply to third-party works such as models, training data, converted models, or dependency libraries. Follow the license and terms of each distributor.

- [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M): CC BY-NC 4.0 (commercial use prohibited)
- [`quickmt/quickmt-ja-en`](https://huggingface.co/quickmt/quickmt-ja-en) / [`quickmt/quickmt-en-ja`](https://huggingface.co/quickmt/quickmt-en-ja): CC BY 4.0
- [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) and [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo): licenses listed in each model card
- GGML models from [`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp): license stated in the distributor's model repository

This repository excludes `model/` through `.gitignore` and does not redistribute models. Check each model card and license when obtaining, converting, or using models. In particular, a configuration using NLLB is not permitted for commercial use by the MIT License.
