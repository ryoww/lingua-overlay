from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from . import __version__ as PACKAGE_VERSION
from .backends import BackendManager
from .errors import WorkerError, invalid_request
from .languages import normalize_language, optional_whisper_language
from .paths import cache_directory, model_directory, resolve_user_path
from .probe import collect_probe
from .wav_audio import validate_wav

_TRANSLATION_BACKENDS = {"mock", "ctranslate2_cpu", "ctranslate2_cuda"}
_TRANSCRIPTION_BACKENDS = {
    "mock",
    "openvino_npu",
    "openvino_gpu",
    "openvino_cpu",
    "faster_whisper_cuda",
}
_COMPUTE_TYPES = {
    "auto",
    "float32",
    "float16",
    "bfloat16",
    "int8",
    "int8_float16",
    "int8_float32",
}


class InferenceWorker:
    def __init__(self, backends: BackendManager | None = None) -> None:
        self.backends = backends or BackendManager()
        self._methods: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "ping": self.ping,
            "probe": self.probe,
            "translate": self.translate,
            "transcribe": self.transcribe,
        }

    def dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        handler = self._methods.get(method)
        if handler is None:
            raise WorkerError(
                "method_not_found",
                "指定されたmethodは存在しません。",
                {"method": method, "supported": sorted(self._methods)},
            )
        return handler(params)

    def ping(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_only(params, set())
        return {
            "status": "ok",
            "version": PACKAGE_VERSION,
            "pid": os.getpid(),
        }

    def probe(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_only(params, set())
        result = collect_probe()
        result["paths"] = {
            "modelDirectory": str(model_directory()),
            "cacheDirectory": str(cache_directory()),
        }
        return result

    def translate(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_only(
            params,
            {"text", "sourceLanguage", "targetLanguage", "backend", "modelPath", "computeType", "beamSize"},
        )
        text = self._required_string(params, "text")
        source_language = normalize_language(params.get("sourceLanguage"), field="sourceLanguage")
        target_language = normalize_language(params.get("targetLanguage"), field="targetLanguage")
        if source_language == target_language:
            raise invalid_request("翻訳元と翻訳先には異なる言語を指定してください。")
        backend = self._backend(params.get("backend", "mock"), _TRANSLATION_BACKENDS)
        compute_type = self._compute_type(params.get("computeType", "auto"))
        beam_size = self._positive_int(params.get("beamSize", 1), "beamSize", maximum=16)
        model_path = self._model_path(
            params.get("modelPath"),
            default_name="nllb-200-distilled-600M-ct2",
        )

        if backend == "mock":
            translated = self.backends.mock_translate(text, target_language)
        else:
            translated = self.backends.translate_ctranslate2(
                text=text,
                source_language=source_language,
                target_language=target_language,
                backend=backend,
                model_path=model_path,
                compute_type=compute_type,
                beam_size=beam_size,
            )
        return {
            "text": translated,
            "sourceLanguage": source_language,
            "targetLanguage": target_language,
            "backend": backend,
            "modelPath": str(model_path),
            "computeType": compute_type,
            "beamSize": beam_size,
        }

    def transcribe(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_only(
            params,
            {"audioPath", "backend", "modelPath", "device", "language", "computeType", "beamSize"},
        )
        audio_path = resolve_user_path(self._required_string(params, "audioPath"))
        backend = self._backend(params.get("backend", "mock"), _TRANSCRIPTION_BACKENDS)
        language = optional_whisper_language(params.get("language"))
        beam_size = self._positive_int(params.get("beamSize", 1), "beamSize", maximum=16)
        compute_type = self._compute_type(params.get("computeType", "auto"))
        default_model = "whisper-small-ct2" if backend == "faster_whisper_cuda" else "whisper-small-openvino"
        model_path = self._model_path(params.get("modelPath"), default_name=default_model)
        device = params.get("device", "auto")
        if not isinstance(device, str) or not device.strip():
            raise invalid_request("deviceには文字列を指定してください。")
        device = device.strip()

        if backend == "mock":
            info = validate_wav(audio_path)
            inference = {
                "text": "[mock transcription]",
                "language": language,
                "languageProbability": None,
                "durationSeconds": info.duration_seconds,
                "segments": [],
            }
        elif backend.startswith("openvino_"):
            inference = self.backends.transcribe_openvino(
                audio_path=audio_path,
                backend=backend,
                model_path=model_path,
                device=device,
                language=language,
                beam_size=beam_size,
            )
        else:
            inference = self.backends.transcribe_faster_whisper(
                audio_path=audio_path,
                backend=backend,
                model_path=model_path,
                device=device,
                language=language,
                compute_type=compute_type,
                beam_size=beam_size,
            )
        return {
            **inference,
            "backend": backend,
            "device": device,
            "modelPath": str(model_path),
            "computeType": compute_type,
            "beamSize": beam_size,
        }

    @staticmethod
    def _required_string(params: dict[str, Any], name: str) -> str:
        value = params.get(name)
        if not isinstance(value, str) or not value.strip():
            raise invalid_request(f"{name}には空でない文字列を指定してください。")
        return value.strip()

    @staticmethod
    def _positive_int(value: object, field: str, *, maximum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise invalid_request(
                f"{field}には1から{maximum}までの整数を指定してください。",
                {"field": field, "value": value},
            )
        return value

    @staticmethod
    def _backend(value: object, supported: set[str]) -> str:
        if not isinstance(value, str) or value not in supported:
            raise invalid_request(
                "未対応のbackendが指定されました。",
                {"value": value, "supported": sorted(supported)},
            )
        return value

    @staticmethod
    def _compute_type(value: object) -> str:
        if not isinstance(value, str) or value not in _COMPUTE_TYPES:
            raise invalid_request(
                "未対応のcomputeTypeが指定されました。",
                {"value": value, "supported": sorted(_COMPUTE_TYPES)},
            )
        return value

    @staticmethod
    def _model_path(value: object, *, default_name: str) -> Path:
        if value is None:
            return (model_directory() / default_name).resolve()
        if not isinstance(value, str) or not value.strip():
            raise invalid_request("modelPathには空でないパス文字列を指定してください。")
        return resolve_user_path(value.strip())

    @staticmethod
    def _require_only(params: dict[str, Any], allowed: set[str]) -> None:
        unexpected = sorted(set(params) - allowed)
        if unexpected:
            raise invalid_request("未対応のparamsが含まれています。", {"unexpected": unexpected})
