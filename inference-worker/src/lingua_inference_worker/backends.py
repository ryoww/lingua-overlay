from __future__ import annotations

import importlib
import logging
import re
from pathlib import Path
from typing import Any

from .errors import WorkerError
from .languages import _ALIASES as _LANGUAGE_ALIASES, _WHISPER_CODES, whisper_token
from .paths import cache_directory
from .wav_audio import read_normalized_samples, validate_wav

LOGGER = logging.getLogger(__name__)


class BackendManager:
    def __init__(self) -> None:
        self._translators: dict[tuple[str, str, str], Any] = {}
        self._tokenizers: dict[tuple[str, str], Any] = {}
        self._openvino_pipelines: dict[tuple[str, str], Any] = {}
        self._whisper_models: dict[tuple[str, str, int, str], Any] = {}

    def mock_translate(self, text: str, target_language: str) -> str:
        target = "ja" if target_language == "jpn_Jpan" else "en"
        return f"[mock {target}] {text}"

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
    ) -> str:
        ctranslate2 = self._import_optional("ctranslate2", backend, "translation")
        transformers = self._import_optional("transformers", backend, "translation")
        self._import_optional("sentencepiece", backend, "translation")
        self._require_model(model_path)
        device = "cuda" if backend == "ctranslate2_cuda" else "cpu"
        translator_key = (str(model_path), device, compute_type)
        try:
            translator = self._translators.get(translator_key)
            if translator is None:
                translator = ctranslate2.Translator(
                    str(model_path),
                    device=device,
                    compute_type=compute_type,
                )
                self._translators[translator_key] = translator

            tokenizer_key = (str(model_path), source_language)
            tokenizer = self._tokenizers.get(tokenizer_key)
            if tokenizer is None:
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    str(model_path),
                    src_lang=source_language,
                    local_files_only=True,
                    cache_dir=str(cache_directory()),
                )
                self._tokenizers[tokenizer_key] = tokenizer

            source_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
            results = translator.translate_batch(
                [source_tokens],
                target_prefix=[[target_language]],
                beam_size=beam_size,
            )
            target_tokens = results[0].hypotheses[0][1:]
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
        openvino_genai = self._import_optional("openvino_genai", backend, "openvino")
        numpy = self._import_optional("numpy", backend, "openvino")
        self._require_model(model_path)
        device_name = self._openvino_device(backend, device)
        info, samples = read_normalized_samples(audio_path)
        raw_speech = numpy.ascontiguousarray(samples, dtype=numpy.float32)
        pipeline_key = (str(model_path), device_name)
        try:
            pipeline = self._openvino_pipelines.get(pipeline_key)
            if pipeline is None:
                pipeline = openvino_genai.WhisperPipeline(str(model_path), device_name)
                self._openvino_pipelines[pipeline_key] = pipeline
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
