from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from typing import Any


def run_worker(input_bytes: bytes) -> tuple[list[dict[str, Any]], bytes]:
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "cp1252"
    completed = subprocess.run(
        [sys.executable, "-m", "lingua_inference_worker"],
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        check=False,
        timeout=15,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"worker exited with {completed.returncode}: {completed.stderr.decode('utf-8', errors='replace')}"
        )
    decoded = completed.stdout.decode("utf-8", errors="strict")
    return [json.loads(line) for line in decoded.splitlines()], completed.stderr


def request_bytes(request: dict[str, Any]) -> bytes:
    return (json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


class WorkerProcessTests(unittest.TestCase):
    def test_ping_over_real_process(self) -> None:
        responses, _ = run_worker(request_bytes({"id": "ping", "method": "ping", "params": {}}))
        self.assertEqual(len(responses), 1)
        self.assertTrue(responses[0]["ok"])
        self.assertEqual(responses[0]["result"]["status"], "ok")

    def test_japanese_error_is_utf8_when_input_is_invalid_json(self) -> None:
        responses, _ = run_worker(b"{broken\n")
        self.assertEqual(responses[0]["error"]["code"], "invalid_request")
        self.assertEqual(responses[0]["error"]["message"], "JSONを解析できません。")

    def test_japanese_mock_translation_round_trips_as_utf8(self) -> None:
        request = {
            "id": "translate-ja",
            "method": "translate",
            "params": {
                "text": "こんにちは、世界。",
                "sourceLanguage": "ja",
                "targetLanguage": "en",
                "backend": "mock",
                "beamSize": 1,
            },
        }
        responses, _ = run_worker(request_bytes(request))
        self.assertTrue(responses[0]["ok"])
        self.assertEqual(responses[0]["result"]["text"], "[mock en] こんにちは、世界。")

    def test_invalid_cuda_device_is_rejected_before_loading_optional_backend(self) -> None:
        request = {
            "id": "bad-cuda",
            "method": "transcribe",
            "params": {
                "audioPath": "missing.wav",
                "backend": "faster_whisper_cuda",
                "device": "cuda:-1",
                "beamSize": 1,
            },
        }
        responses, _ = run_worker(request_bytes(request))
        self.assertFalse(responses[0]["ok"])
        self.assertEqual(responses[0]["error"]["code"], "invalid_request")


if __name__ == "__main__":
    unittest.main()
