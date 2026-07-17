from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
from importlib import metadata
from typing import Any


_MODULE_PACKAGES = {
    "ctranslate2": "ctranslate2",
    "transformers": "transformers",
    "sentencepiece": "sentencepiece",
    "openvino": "openvino",
    "openvino_genai": "openvino-genai",
    "faster_whisper": "faster-whisper",
    "numpy": "numpy",
    "torch": "torch",
}


def _module_status(module_name: str, package_name: str) -> dict[str, Any]:
    installed = importlib.util.find_spec(module_name) is not None
    result: dict[str, Any] = {"installed": installed}
    if installed:
        try:
            result["version"] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            result["version"] = None
    return result


def _cuda_device_count(modules: dict[str, dict[str, Any]]) -> tuple[int, str | None]:
    if not modules["ctranslate2"]["installed"]:
        return 0, None
    try:
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count())
        if count > 0 and platform.system() == "Windows":
            win_dll = getattr(ctypes, "WinDLL", None)
            if win_dll is not None:
                search_roots = []
                cuda_path = os.environ.get("CUDA_PATH")
                if cuda_path:
                    search_roots.append(os.path.join(cuda_path, "bin"))
                search_roots.extend(os.environ.get("PATH", "").split(os.pathsep))
                for library in ("cublas64_12.dll", "cudart64_12.dll"):
                    try:
                        full_path = next(
                            (
                                os.path.join(root, library)
                                for root in search_roots
                                if root and os.path.isfile(os.path.join(root, library))
                            ),
                            library,
                        )
                        win_dll(full_path)
                    except OSError as exc:
                        return count, f"{library}をロードできません: {exc}"
        return count, None
    except Exception as exc:  # Why not fail probe: a broken optional runtime should remain diagnosable.
        return 0, f"{type(exc).__name__}: {exc}"


def _openvino_devices(modules: dict[str, dict[str, Any]]) -> tuple[list[str], str | None]:
    if not modules["openvino"]["installed"]:
        return [], None
    try:
        import openvino

        return [str(device).upper() for device in openvino.Core().available_devices], None
    except Exception as exc:  # Why not fail probe: the UI needs the import/device error to disable options.
        return [], f"{type(exc).__name__}: {exc}"


def collect_probe() -> dict[str, Any]:
    modules = {
        name: _module_status(name, package)
        for name, package in _MODULE_PACKAGES.items()
    }
    cuda_count, cuda_error = _cuda_device_count(modules)
    openvino_devices, openvino_error = _openvino_devices(modules)
    translation_ready = all(
        modules[name]["installed"] for name in ("ctranslate2", "transformers", "sentencepiece")
    )
    openvino_ready = modules["openvino_genai"]["installed"] and modules["numpy"]["installed"]
    faster_whisper_ready = modules["faster_whisper"]["installed"]

    backends = {
        "mock": {"available": True, "kind": "speech+translation"},
        "ctranslate2_cpu": {
            "available": translation_ready,
            "kind": "translation",
            "reason": None if translation_ready else "translation extraが未導入です。",
        },
        "ctranslate2_cuda": {
            "available": translation_ready and cuda_count > 0 and cuda_error is None,
            "kind": "translation",
            "reason": (
                None
                if translation_ready and cuda_count > 0 and cuda_error is None
                else cuda_error or "CUDA対応CTranslate2を利用できません。"
            ),
        },
        "openvino_cpu": {
            "available": openvino_ready and "CPU" in openvino_devices,
            "kind": "speech",
        },
        "openvino_gpu": {
            "available": openvino_ready and any(device.startswith("GPU") for device in openvino_devices),
            "kind": "speech",
        },
        "openvino_npu": {
            "available": openvino_ready and any(device.startswith("NPU") for device in openvino_devices),
            "kind": "speech",
        },
        "faster_whisper_cuda": {
            "available": faster_whisper_ready and cuda_count > 0 and cuda_error is None,
            "kind": "speech",
            "reason": (
                None
                if faster_whisper_ready and cuda_count > 0 and cuda_error is None
                else cuda_error or "CUDA対応faster-whisperを利用できません。"
            ),
        },
    }

    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": os.path.realpath(os.sys.executable),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logicalCores": os.cpu_count(),
        },
        "modules": modules,
        "devices": {
            "cuda": {"count": cuda_count, "error": cuda_error},
            "openvino": {"available": openvino_devices, "error": openvino_error},
        },
        "backends": backends,
    }
