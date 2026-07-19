from __future__ import annotations

import importlib
import logging
import os
import re
from pathlib import Path
from typing import Any

from .errors import WorkerError
from .languages import _ALIASES as _LANGUAGE_ALIASES, _WHISPER_CODES, whisper_token
from .paths import cache_directory
from .wav_audio import read_normalized_samples, validate_wav

LOGGER = logging.getLogger(__name__)

NLLB_MODEL = "nllb-200-distilled-600m"
OPUS_MT_JA_EN_MODEL = "opus-mt-ja-en"
QUICKMT_JA_EN_MODEL = "quickmt-ja-en"


class BackendManager:
    def __init__(self) -> None:
        self._translators: dict[tuple[str, str, str, int, int], Any] = {}
        self._tokenizers: dict[tuple[str, str], Any] = {}
        self._quickmt_tokenizers: dict[str, tuple[Any, Any]] = {}
        self._openvino_pipelines: dict[tuple[str, str], Any] = {}
        self._whisper_models: dict[tuple[str, str, int, str], Any] = {}

    def mock_translate(self, text: str, target_language: str) -> str:
        target = "ja" if target_language == "jpn_Jpan" else "en"
        return f"[mock {target}] {text}"

    def preload_ctranslate2_translator(
        self,
        *,
        backend: str,
        model_path: Path,
        compute_type: str,
        model: str = NLLB_MODEL,
    ) -> bool:
        """Build and cache a CTranslate2 Translator without doing inference.

        Returns True if the translator was newly built, False if already cached.
        """
        ctranslate2 = self._import_optional("ctranslate2", backend, "translation")
        if model != QUICKMT_JA_EN_MODEL:
            self._import_optional("transformers", backend, "translation")
        self._import_optional("sentencepiece", backend, "translation")
        self._require_model(model_path)
        device = "cuda" if backend == "ctranslate2_cuda" else "cpu"
        inter_threads, intra_threads = self._translation_thread_counts(device)
        translator_key = (str(model_path), device, compute_type, inter_threads, intra_threads)
        if translator_key in self._translators:
            return False
        translator_options: dict[str, Any] = {
            "device": device,
            "compute_type": compute_type,
        }
        if device == "cpu":
            translator_options.update(
                inter_threads=inter_threads,
                intra_threads=intra_threads,
            )
        self._translators[translator_key] = ctranslate2.Translator(str(model_path), **translator_options)
        return True

    def preload_openvino_pipeline(
        self,
        *,
        backend: str,
        model_path: Path,
        device: str,
    ) -> bool:
        """Build and cache an OpenVINO WhisperPipeline without doing inference.

        Returns True if newly built, False if already cached.
        """
        openvino_genai = self._import_optional("openvino_genai", backend, "openvino")
        self._require_model(model_path)
        device_name = self._openvino_device(backend, device)
        pipeline_key = (str(model_path), device_name)
        if pipeline_key in self._openvino_pipelines:
            return False
        pipeline_kwargs: dict[str, Any] = {}
        if device_name == "NPU" or device_name.startswith("GPU"):
            cache_root = cache_directory() / "openvino"
            cache_root.mkdir(parents=True, exist_ok=True)
            pipeline_kwargs["CACHE_DIR"] = str(cache_root)
        self._openvino_pipelines[pipeline_key] = openvino_genai.WhisperPipeline(
            str(model_path), device_name, **pipeline_kwargs
        )
        return True

    def warmup_openvino_pipeline(
        self,
        *,
        backend: str,
        model_path: Path,
        device: str,
        beam_size: int,
    ) -> None:
        """Run one real inference to compile the OpenVINO execution path."""
        numpy = self._import_optional("numpy", backend, "openvino")
        self.preload_openvino_pipeline(
            backend=backend,
            model_path=model_path,
            device=device,
        )
        device_name = self._openvino_device(backend, device)
        pipeline = self._openvino_pipelines[(str(model_path), device_name)]
        pipeline.generate(
            numpy.zeros(16_000, dtype=numpy.float32),
            task="transcribe",
            num_beams=beam_size,
            return_timestamps=False,
        )

    def translate_ctranslate2(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        backend: str,
        model_path: Path,
        compute_type: str,
        beam_size: int,
        model: str = NLLB_MODEL,
    ) -> str:
        try:
            effective_model_path = self._translation_model_path(
                model=model,
                model_path=model_path,
                source_language=source_language,
                target_language=target_language,
            )
            self.preload_ctranslate2_translator(
                backend=backend, model_path=effective_model_path, compute_type=compute_type, model=model
            )
            device = "cuda" if backend == "ctranslate2_cuda" else "cpu"
            inter_threads, intra_threads = self._translation_thread_counts(device)
            translator = self._translators[
                (str(effective_model_path), device, compute_type, inter_threads, intra_threads)
            ]

            if model == QUICKMT_JA_EN_MODEL:
                sentencepiece = self._import_optional("sentencepiece", backend, "translation")
                tokenizers = self._quickmt_tokenizers.get(str(effective_model_path))
                if tokenizers is None:
                    tokenizers = (
                        sentencepiece.SentencePieceProcessor(model_file=str(effective_model_path / "src.spm.model")),
                        sentencepiece.SentencePieceProcessor(model_file=str(effective_model_path / "tgt.spm.model")),
                    )
                    self._quickmt_tokenizers[str(effective_model_path)] = tokenizers
                source_tokens = tokenizers[0].encode(text, out_type=str)
                results = translator.translate_batch([source_tokens], beam_size=beam_size)
                return str(tokenizers[1].decode(results[0].hypotheses[0])).strip()

            transformers = self._import_optional("transformers", backend, "translation")
            tokenizer_key = (str(effective_model_path), source_language if model == NLLB_MODEL else "")
            tokenizer = self._tokenizers.get(tokenizer_key)
            if tokenizer is None:
                if model == NLLB_MODEL:
                    tokenizer = transformers.AutoTokenizer.from_pretrained(
                        str(effective_model_path),
                        src_lang=source_language,
                        local_files_only=True,
                        cache_dir=str(cache_directory()),
                    )
                else:
                    tokenizer = transformers.MarianTokenizer.from_pretrained(
                        str(effective_model_path),
                        local_files_only=True,
                        cache_dir=str(cache_directory()),
                    )
                self._tokenizers[tokenizer_key] = tokenizer

            source_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
            if model == NLLB_MODEL:
                results = translator.translate_batch(
                    [source_tokens],
                    target_prefix=[[target_language]],
                    beam_size=beam_size,
                )
                target_tokens = results[0].hypotheses[0][1:]
            else:
                results = translator.translate_batch([source_tokens], beam_size=beam_size)
                target_tokens = results[0].hypotheses[0]
            target_ids = tokenizer.convert_tokens_to_ids(target_tokens)
            return str(tokenizer.decode(target_ids, skip_special_tokens=True)).strip()
        except WorkerError:
            raise
        except Exception as exc:
            raise WorkerError(
                "inference_failed",
                "翻訳推論に失敗しました。",
                {"backend": backend, "reason": f"{type(exc).__name__}: {exc}"},
            ) from exc

    @staticmethod
    def _translation_model_path(
        *,
        model: str,
        model_path: Path,
        source_language: str,
        target_language: str,
    ) -> Path:
        if model == NLLB_MODEL:
            return model_path
        if model == OPUS_MT_JA_EN_MODEL:
            if (source_language, target_language) == ("jpn_Jpan", "eng_Latn"):
                return model_path / "ja-en"
            if (source_language, target_language) == ("eng_Latn", "jpn_Jpan"):
                return model_path / "en-ja"
            raise WorkerError(
                "invalid_request",
                "OPUS-MT高速モデルは日本語と英語の双方向翻訳だけに対応しています。",
                {"sourceLanguage": source_language, "targetLanguage": target_language},
            )
        if model == QUICKMT_JA_EN_MODEL:
            if (source_language, target_language) == ("jpn_Jpan", "eng_Latn"):
                return model_path / "ja-en"
            if (source_language, target_language) == ("eng_Latn", "jpn_Jpan"):
                return model_path / "en-ja"
            raise WorkerError(
                "invalid_request",
                "QuickMT高速モデルは日本語と英語の双方向翻訳だけに対応しています。",
                {"sourceLanguage": source_language, "targetLanguage": target_language},
            )
        raise WorkerError("invalid_request", "未知の翻訳モデルです。", {"model": model})

    @staticmethod
    def _translation_thread_counts(device: str) -> tuple[int, int]:
        """Return the low-latency CTranslate2 CPU profile.

        The translation worker processes one subtitle at a time, so additional
        inter-request workers only contend for CPU.  On the Core Ultra 7 155U
        the median latency for the current NLLB 600M int8 model was lowest at
        four intra-request threads; using more threads caused severe contention
        with the rest of the desktop application.  Keep the profile bounded on
        smaller CPUs while leaving CUDA scheduling to CTranslate2.
        """
        if device != "cpu":
            return (0, 0)
        available = os.cpu_count() or 1
        return (1, min(4, available))

    def transcribe_openvino(
        self,
        *,
        audio_path: Path,
        backend: str,
        model_path: Path,
        device: str,
        language: str | None,
        beam_size: int,
    ) -> dict[str, Any]:
        numpy = self._import_optional("numpy", backend, "openvino")
        device_name = self._openvino_device(backend, device)
        info, samples = read_normalized_samples(audio_path)
        raw_speech = numpy.ascontiguousarray(samples, dtype=numpy.float32)
        try:
            self.preload_openvino_pipeline(backend=backend, model_path=model_path, device=device)
            pipeline = self._openvino_pipelines[(str(model_path), device_name)]
            kwargs: dict[str, Any] = {
                "task": "transcribe",
                "num_beams": beam_size,
                "return_timestamps": False,
            }
            language_token = whisper_token(language)
            if language_token is not None:
                kwargs["language"] = language_token
            result = pipeline.generate(raw_speech, **kwargs)
            text = self._decoded_text(result)
            detected_language = language or self._openvino_result_language(result, text)
            return {
                "text": text,
                "language": detected_language,
                "languageProbability": None,
                "durationSeconds": info.duration_seconds,
                "segments": [],
            }
        except WorkerError:
            raise
        except Exception as exc:
            raise WorkerError(
                "inference_failed",
                "OpenVINO Whisperの音声認識に失敗しました。",
                {"backend": backend, "device": device_name, "reason": f"{type(exc).__name__}: {exc}"},
            ) from exc

    def transcribe_faster_whisper(
        self,
        *,
        audio_path: Path,
        backend: str,
        model_path: Path,
        device: str,
        language: str | None,
        compute_type: str,
        beam_size: int,
    ) -> dict[str, Any]:
        device_name, device_index = self._parse_cuda_device(device)
        faster_whisper = self._import_optional("faster_whisper", backend, "cuda")
        self._require_model(model_path)
        info = validate_wav(audio_path)
        model_key = (str(model_path), device_name, device_index, compute_type)
        try:
            model = self._whisper_models.get(model_key)
            if model is None:
                model = faster_whisper.WhisperModel(
                    str(model_path),
                    device=device_name,
                    device_index=device_index,
                    compute_type=compute_type,
                    download_root=str(cache_directory()),
                    local_files_only=True,
                )
                self._whisper_models[model_key] = model
            segments_iter, detected = model.transcribe(
                str(audio_path),
                language=language,
                beam_size=beam_size,
                task="transcribe",
            )
            segments = [
                {"start": float(segment.start), "end": float(segment.end), "text": str(segment.text).strip()}
                for segment in segments_iter
            ]
            detected_language = language or getattr(detected, "language", None)
            probability = getattr(detected, "language_probability", None)
            return {
                "text": " ".join(segment["text"] for segment in segments).strip(),
                "language": detected_language,
                "languageProbability": float(probability) if probability is not None else None,
                "durationSeconds": info.duration_seconds,
                "segments": segments,
            }
        except WorkerError:
            raise
        except Exception as exc:
            raise WorkerError(
                "inference_failed",
                "faster-whisperの音声認識に失敗しました。",
                {
                    "backend": backend,
                    "device": device_name,
                    "deviceIndex": device_index,
                    "reason": f"{type(exc).__name__}: {exc}",
                },
            ) from exc

    @staticmethod
    def _import_optional(module_name: str, backend: str, extra: str) -> Any:
        try:
            return importlib.import_module(module_name)
        except (ImportError, OSError) as exc:
            raise WorkerError(
                "backend_unavailable",
                "選択された推論バックエンドを利用できません。",
                {
                    "backend": backend,
                    "module": module_name,
                    "install": f"uv sync --extra {extra}",
                    "reason": f"{type(exc).__name__}: {exc}",
                },
            ) from exc

    @staticmethod
    def _require_model(model_path: Path) -> None:
        if not model_path.is_dir():
            raise WorkerError(
                "model_not_found",
                "変換済みモデルが見つかりません。",
                {"modelPath": str(model_path)},
            )

    @staticmethod
    def _openvino_device(backend: str, requested: str) -> str:
        expected = backend.removeprefix("openvino_").upper()
        if requested.casefold() == "auto":
            return expected
        selected = requested.upper()
        if selected != expected:
            raise WorkerError(
                "invalid_request",
                "backendとdeviceの指定が一致しません。",
                {"backend": backend, "device": requested, "expected": expected},
            )
        return selected

    @staticmethod
    def _decoded_text(result: Any) -> str:
        texts = getattr(result, "texts", None)
        if texts:
            return str(texts[0]).strip()
        text = getattr(result, "text", None)
        if text is not None:
            return str(text).strip()
        if isinstance(result, str):
            return result.strip()
        raise WorkerError(
            "inference_failed",
            "OpenVINO Whisperから文字列結果を取得できませんでした。",
            {"resultType": type(result).__name__},
        )

    @classmethod
    def _openvino_result_language(cls, result: Any, text: str) -> str | None:
        for attribute in ("language", "languages"):
            value = getattr(result, attribute, None)
            if isinstance(value, (list, tuple)):
                value = value[0] if value else None
            normalized = cls._normalize_detected_language(value)
            if normalized is not None:
                return normalized
        return cls._language_from_text(text)

    @staticmethod
    def _normalize_detected_language(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        normalized = value.strip().casefold()
        if normalized.startswith("<|") and normalized.endswith("|>"):
            normalized = normalized[2:-2]
        if not normalized:
            return None
        # 既知の言語（ISO 639-1/-3、full-word、NLLBコード等）はWhisper 2文字コードへ寄せる。
        # Rust側は Whisper 2文字コード → NLLB source code の順で解決するため、
        # ここで NLLB canonical を経由して統一する。
        canonical = _LANGUAGE_ALIASES.get(normalized)
        if canonical is not None:
            return _WHISPER_CODES.get(canonical, canonical)
        # 未知の値は 2/3文字コードのままRust側へ渡す（Rust側で対応表になければ翻訳スキップ）。
        return normalized.split("-", 1)[0].split("_", 1)[0]

    @staticmethod
    def _language_from_text(text: str) -> str | None:
        has_japanese = any(
            "぀" <= character <= "ヿ"
            or "㐀" <= character <= "䶿"
            or "一" <= character <= "鿿"
            or "･" <= character <= "ﾟ"
            for character in text
        )
        if has_japanese:
            return "ja"
        if re.search(r"[A-Za-z]", text):
            return "en"
        return None

    @staticmethod
    def _parse_cuda_device(requested: str) -> tuple[str, int]:
        normalized = requested.strip().casefold()
        if normalized in {"auto", "gpu"}:
            return "cuda", 0
        match = re.fullmatch(r"cuda(?:(?::|_)(\d+))?", normalized)
        if match is None:
            raise WorkerError(
                "invalid_request",
                "CUDA deviceはcuda、cuda:0、cuda_0の形式で指定してください。",
                {"device": requested},
            )
        index = int(match.group(1) or 0)
        if index > 255:
            raise WorkerError(
                "invalid_request",
                "CUDA device indexが範囲外です。",
                {"device": requested, "deviceIndex": index},
            )
        return "cuda", index
