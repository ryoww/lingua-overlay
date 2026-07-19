from __future__ import annotations

import tempfile
import unittest
import wave
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lingua_inference_worker.backends import BackendManager
from lingua_inference_worker.errors import WorkerError
from lingua_inference_worker.languages import normalize_language, optional_whisper_language
from lingua_inference_worker.paths import cache_directory
from lingua_inference_worker.wav_audio import read_normalized_samples, validate_wav
from lingua_inference_worker.worker import InferenceWorker


def write_wav(path: Path, *, rate: int = 16_000, channels: int = 1, frames: int = 1_600) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * frames * channels)


class LanguageTests(unittest.TestCase):
    def test_nllb_language_aliases_are_canonicalized(self) -> None:
        self.assertEqual(normalize_language("en", field="sourceLanguage"), "eng_Latn")
        self.assertEqual(normalize_language("日本語", field="targetLanguage"), "jpn_Jpan")

    def test_non_japanese_source_codes_are_canonicalized(self) -> None:
        self.assertEqual(normalize_language("zh", field="sourceLanguage"), "zho_Hans")
        self.assertEqual(normalize_language("ko", field="sourceLanguage"), "kor_Hang")
        self.assertEqual(normalize_language("fra_Latn", field="sourceLanguage"), "fra_Latn")

    def test_whisper_language_mapping_uses_short_codes(self) -> None:
        self.assertEqual(optional_whisper_language("eng_Latn"), "en")
        self.assertEqual(optional_whisper_language("ja"), "ja")
        self.assertEqual(optional_whisper_language("zh"), "zh")

    def test_unsupported_language_is_invalid_request(self) -> None:
        with self.assertRaises(WorkerError) as context:
            normalize_language("klingon", field="sourceLanguage")
        self.assertEqual(context.exception.code, "invalid_request")


class WavTests(unittest.TestCase):
    def test_valid_pcm16_wav_is_accepted_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "valid.wav"
            write_wav(path)
            info, samples = read_normalized_samples(path)
        self.assertAlmostEqual(info.duration_seconds, 0.1)
        self.assertEqual(len(samples), 1_600)
        self.assertTrue(all(value == 0.0 for value in samples))

    def test_wrong_sample_rate_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong-rate.wav"
            write_wav(path, rate=44_100)
            with self.assertRaises(WorkerError) as context:
                validate_wav(path)
        self.assertEqual(context.exception.code, "invalid_audio")

    def test_stereo_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            write_wav(path, channels=2)
            with self.assertRaises(WorkerError) as context:
                validate_wav(path)
        self.assertEqual(context.exception.code, "invalid_audio")


class WorkerTests(unittest.TestCase):
    def test_mock_translation_runs_without_optional_dependencies(self) -> None:
        result = InferenceWorker().translate(
            {
                "text": "Hello",
                "sourceLanguage": "en",
                "targetLanguage": "ja",
                "backend": "mock",
                "beamSize": 1,
            }
        )
        self.assertEqual(result["text"], "[mock ja] Hello")
        self.assertEqual(result["targetLanguage"], "jpn_Jpan")

    def test_mock_transcription_still_validates_wav(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "valid.wav"
            write_wav(path)
            result = InferenceWorker().transcribe(
                {"audioPath": str(path), "backend": "mock", "language": "en", "beamSize": 1}
            )
        self.assertEqual(result["text"], "[mock transcription]")
        self.assertEqual(result["language"], "en")

    def test_warmup_skips_mock_backends(self) -> None:
        result = InferenceWorker().warmup(
            {
                "speech": {"backend": "mock", "modelPath": "unused", "device": "cpu"},
                "translation": {"backend": "mock", "modelPath": "unused", "computeType": "auto"},
            }
        )
        self.assertEqual(result["speech"]["status"], "skipped")
        self.assertEqual(result["translation"]["status"], "skipped")

    def test_warmup_rejects_unknown_params(self) -> None:
        with self.assertRaises(WorkerError):
            InferenceWorker().warmup({"unknown_key": {}})

    def test_warmup_runs_real_speech_and_translation_paths(self) -> None:
        manager = BackendManager()
        with (
            patch.object(manager, "preload_openvino_pipeline", return_value=True),
            patch.object(manager, "warmup_openvino_pipeline") as speech_warmup,
            patch.object(manager, "preload_ctranslate2_translator", return_value=True),
            patch.object(manager, "translate_ctranslate2", return_value="warmed") as translation_warmup,
        ):
            result = InferenceWorker(manager).warmup(
                {
                    "speech": {
                        "backend": "openvino_npu",
                        "modelPath": "unused",
                        "device": "NPU",
                        "computeType": "int8",
                        "beamSize": 1,
                    },
                    "translation": {
                        "backend": "ctranslate2_cpu",
                        "modelPath": "unused",
                        "computeType": "int8",
                        "beamSize": 1,
                        "sourceLanguages": ["jpn_Jpan", "eng_Latn"],
                    },
                }
            )
        speech_warmup.assert_called_once()
        self.assertEqual(translation_warmup.call_count, 2)
        self.assertEqual(result["speech"]["inference"], "warmed")
        self.assertEqual(result["translation"]["inference"], "warmed")

    def test_missing_optional_module_is_backend_unavailable(self) -> None:
        manager = BackendManager()
        with patch(
            "lingua_inference_worker.backends.importlib.import_module",
            side_effect=ImportError("not installed"),
        ):
            with self.assertRaises(WorkerError) as context:
                manager.translate_ctranslate2(
                    text="Hello",
                    source_language="eng_Latn",
                    target_language="jpn_Jpan",
                    backend="ctranslate2_cpu",
                    model_path=Path("missing"),
                    compute_type="int8",
                    beam_size=1,
                )
        self.assertEqual(context.exception.code, "backend_unavailable")


class OpenVinoLanguageTests(unittest.TestCase):
    def test_result_language_metadata_has_priority(self) -> None:
        result = SimpleNamespace(language="<|ja|>")
        detected = BackendManager._openvino_result_language(result, "This text uses English letters.")
        self.assertEqual(detected, "ja")

    def test_text_script_fallback_detects_japanese_and_english(self) -> None:
        result = SimpleNamespace()
        self.assertEqual(BackendManager._openvino_result_language(result, "今日は晴れです。"), "ja")
        self.assertEqual(BackendManager._openvino_result_language(result, "It is sunny today."), "en")

    def test_text_script_fallback_prefers_japanese_when_present_and_returns_none_for_neutral_text(
        self,
    ) -> None:
        result = SimpleNamespace()
        self.assertEqual(BackendManager._openvino_result_language(result, "東京 Tokyo"), "ja")
        for text in ("", "1234 !?"):
            with self.subTest(text=text):
                self.assertIsNone(BackendManager._openvino_result_language(result, text))


class OpenVinoAudioTests(unittest.TestCase):
    def test_pipeline_receives_contiguous_float32_vector_with_normalized_values(self) -> None:
        captured: list[object] = []

        class FakeFloat32Array(list[float]):
            dtype = "float32"
            flags = SimpleNamespace(c_contiguous=True)

            @property
            def shape(self) -> tuple[int]:
                return (len(self),)

        class FakeNumpy:
            float32 = "float32"

            @staticmethod
            def ascontiguousarray(values: list[float], *, dtype: object) -> FakeFloat32Array:
                if dtype != FakeNumpy.float32:
                    raise AssertionError(f"unexpected dtype: {dtype}")
                return FakeFloat32Array(values)

        class FakePipeline:
            def generate(self, raw_speech: object, **kwargs: object) -> object:
                captured.append(raw_speech)
                return SimpleNamespace(texts=["hello"], language="en")

        fake_pipeline = FakePipeline()
        fake_openvino = SimpleNamespace(WhisperPipeline=lambda model_path, device: fake_pipeline)
        modules = {"openvino_genai": fake_openvino, "numpy": FakeNumpy}
        manager = BackendManager()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            audio = root / "audio.wav"
            with wave.open(str(audio), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16_000)
                wav.writeframes(struct.pack("<hhhh", -32768, 0, 16384, 32767))

            with patch.object(manager, "_import_optional", side_effect=lambda name, backend, extra: modules[name]):
                result = manager.transcribe_openvino(
                    audio_path=audio,
                    backend="openvino_cpu",
                    model_path=model,
                    device="CPU",
                    language=None,
                    beam_size=1,
                )

        self.assertEqual(result["text"], "hello")
        self.assertEqual(len(captured), 1)
        raw_speech = captured[0]
        self.assertEqual(raw_speech.dtype, "float32")
        self.assertEqual(raw_speech.shape, (4,))
        self.assertTrue(raw_speech.flags.c_contiguous)
        self.assertEqual(raw_speech[0], -1.0)
        self.assertEqual(raw_speech[1], 0.0)
        self.assertEqual(raw_speech[2], 0.5)
        self.assertAlmostEqual(raw_speech[3], 32767 / 32768)


class NllbContractTests(unittest.TestCase):
    def test_cpu_translation_uses_low_latency_thread_profile(self) -> None:
        created: list[dict[str, object]] = []

        class FakeTranslator:
            def __init__(self, model_path: str, **kwargs: object) -> None:
                created.append({"modelPath": model_path, **kwargs})

        manager = BackendManager()
        fake_ctranslate2 = SimpleNamespace(Translator=FakeTranslator)

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            with patch.object(manager, "_import_optional", return_value=fake_ctranslate2):
                manager.preload_ctranslate2_translator(
                    backend="ctranslate2_cpu",
                    model_path=model,
                    compute_type="int8",
                )

        self.assertEqual(
            created,
            [
                {
                    "modelPath": str(model),
                    "device": "cpu",
                    "compute_type": "int8",
                    "inter_threads": 1,
                    "intra_threads": 4,
                }
            ],
        )

    def test_cuda_translation_does_not_receive_cpu_thread_options(self) -> None:
        created: list[dict[str, object]] = []

        class FakeTranslator:
            def __init__(self, model_path: str, **kwargs: object) -> None:
                created.append({"modelPath": model_path, **kwargs})

        manager = BackendManager()
        fake_ctranslate2 = SimpleNamespace(Translator=FakeTranslator)

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            with patch.object(manager, "_import_optional", return_value=fake_ctranslate2):
                manager.preload_ctranslate2_translator(
                    backend="ctranslate2_cuda",
                    model_path=model,
                    compute_type="int8_float16",
                )

        self.assertEqual(
            created,
            [
                {
                    "modelPath": str(model),
                    "device": "cuda",
                    "compute_type": "int8_float16",
                }
            ],
        )

    def test_translation_uses_official_tokenization_and_target_prefix_shape(self) -> None:
        calls: dict[str, object] = {}

        class FakeTokenizer:
            def encode(self, text: str) -> list[int]:
                calls["encodedText"] = text
                return [10, 11]

            def convert_ids_to_tokens(self, values: list[int]) -> list[str]:
                return ["source-a", "source-b"]

            def convert_tokens_to_ids(self, values: list[str]) -> list[int]:
                calls["decodedTokens"] = values
                return [20, 2]

            def decode(self, values: list[int], *, skip_special_tokens: bool) -> str:
                calls["decodedIds"] = values
                calls["skipSpecialTokens"] = skip_special_tokens
                return "訳文"

        class FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(model_path: str, **kwargs: object) -> FakeTokenizer:
                calls["tokenizerArgs"] = kwargs
                return FakeTokenizer()

        class FakeTranslator:
            def translate_batch(self, source: object, **kwargs: object) -> list[object]:
                calls["source"] = source
                calls["translateArgs"] = kwargs
                return [SimpleNamespace(hypotheses=[["jpn_Jpan", "output", "</s>"]])]

        fake_ctranslate2 = SimpleNamespace(Translator=lambda *args, **kwargs: FakeTranslator())
        fake_transformers = SimpleNamespace(AutoTokenizer=FakeAutoTokenizer)
        modules = {
            "ctranslate2": fake_ctranslate2,
            "transformers": fake_transformers,
            "sentencepiece": SimpleNamespace(),
        }
        manager = BackendManager()

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            with patch.object(manager, "_import_optional", side_effect=lambda name, backend, extra: modules[name]):
                translated = manager.translate_ctranslate2(
                    text="Hello",
                    source_language="eng_Latn",
                    target_language="jpn_Jpan",
                    backend="ctranslate2_cpu",
                    model_path=model,
                    compute_type="int8",
                    beam_size=1,
                )

        self.assertEqual(translated, "訳文")
        self.assertEqual(calls["source"], [["source-a", "source-b"]])
        self.assertEqual(calls["translateArgs"], {"target_prefix": [["jpn_Jpan"]], "beam_size": 1})
        self.assertEqual(calls["decodedTokens"], ["output", "</s>"])


class OpusMtContractTests(unittest.TestCase):
    def test_opus_mt_uses_the_direction_specific_model_without_a_target_prefix(self) -> None:
        calls: dict[str, object] = {}

        class FakeTokenizer:
            def encode(self, text: str) -> list[int]:
                calls["encodedText"] = text
                return [10, 11]

            def convert_ids_to_tokens(self, values: list[int]) -> list[str]:
                return ["source-a", "</s>"]

            def convert_tokens_to_ids(self, values: list[str]) -> list[int]:
                calls["decodedTokens"] = values
                return [20, 2]

            def decode(self, values: list[int], *, skip_special_tokens: bool) -> str:
                calls["skipSpecialTokens"] = skip_special_tokens
                return "Hello"

        class FakeMarianTokenizer:
            @staticmethod
            def from_pretrained(model_path: str, **kwargs: object) -> FakeTokenizer:
                calls["tokenizerPath"] = model_path
                calls["tokenizerArgs"] = kwargs
                return FakeTokenizer()

        class FakeTranslator:
            def translate_batch(self, source: object, **kwargs: object) -> list[object]:
                calls["source"] = source
                calls["translateArgs"] = kwargs
                return [SimpleNamespace(hypotheses=[["output", "</s>"]])]

        fake_ctranslate2 = SimpleNamespace(Translator=lambda *args, **kwargs: FakeTranslator())
        fake_transformers = SimpleNamespace(MarianTokenizer=FakeMarianTokenizer)
        modules = {
            "ctranslate2": fake_ctranslate2,
            "transformers": fake_transformers,
            "sentencepiece": SimpleNamespace(),
        }
        manager = BackendManager()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "opus-mt-ja-en-ct2"
            (root / "ja-en").mkdir(parents=True)
            with patch.object(manager, "_import_optional", side_effect=lambda name, backend, extra: modules[name]):
                translated = manager.translate_ctranslate2(
                    text="こんにちは",
                    source_language="jpn_Jpan",
                    target_language="eng_Latn",
                    backend="ctranslate2_cpu",
                    model_path=root,
                    compute_type="int8",
                    beam_size=1,
                    model="opus-mt-ja-en",
                )

        self.assertEqual(translated, "Hello")
        self.assertEqual(calls["tokenizerPath"], str(root / "ja-en"))
        self.assertEqual(calls["tokenizerArgs"], {"local_files_only": True, "cache_dir": str(cache_directory())})
        self.assertEqual(calls["source"], [["source-a", "</s>"]])
        self.assertEqual(calls["translateArgs"], {"beam_size": 1})
        self.assertEqual(calls["decodedTokens"], ["output", "</s>"])


class QuickMtContractTests(unittest.TestCase):
    def test_quickmt_uses_direction_specific_sentencepiece_tokenizers_without_prefix(self) -> None:
        calls: dict[str, object] = {}

        class FakeSentencePieceProcessor:
            def __init__(self, *, model_file: str) -> None:
                calls.setdefault("tokenizerPaths", []).append(model_file)
                self.model_file = model_file

            def encode(self, text: str, *, out_type: type[str]) -> list[str]:
                calls["encodedText"] = text
                calls["outType"] = out_type
                return ["source-a", "source-b"]

            def decode(self, tokens: list[str]) -> str:
                calls["decodedTokens"] = tokens
                return "QuickMT訳文"

        class FakeTranslator:
            def translate_batch(self, source: object, **kwargs: object) -> list[object]:
                calls["source"] = source
                calls["translateArgs"] = kwargs
                return [SimpleNamespace(hypotheses=[["output", "</s>"]])]

        manager = BackendManager()
        modules = {
            "ctranslate2": SimpleNamespace(Translator=lambda *args, **kwargs: FakeTranslator()),
            "sentencepiece": SimpleNamespace(SentencePieceProcessor=FakeSentencePieceProcessor),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "quickmt-ja-en-ct2"
            (root / "ja-en").mkdir(parents=True)
            with patch.object(manager, "_import_optional", side_effect=lambda name, backend, extra: modules[name]):
                translated = manager.translate_ctranslate2(
                    text="こんにちは",
                    source_language="jpn_Jpan",
                    target_language="eng_Latn",
                    backend="ctranslate2_cpu",
                    model_path=root,
                    compute_type="int8",
                    beam_size=1,
                    model="quickmt-ja-en",
                )

        self.assertEqual(translated, "QuickMT訳文")
        self.assertEqual(calls["source"], [["source-a", "source-b"]])
        self.assertIs(calls["outType"], str)
        self.assertEqual(calls["translateArgs"], {"beam_size": 1})
        self.assertEqual(calls["decodedTokens"], ["output", "</s>"])
        self.assertEqual(
            calls["tokenizerPaths"],
            [str(root / "ja-en" / "src.spm.model"), str(root / "ja-en" / "tgt.spm.model")],
        )


class FasterWhisperDeviceTests(unittest.TestCase):
    def test_cuda_device_variants_are_parsed(self) -> None:
        self.assertEqual(BackendManager._parse_cuda_device("cuda"), ("cuda", 0))
        self.assertEqual(BackendManager._parse_cuda_device("cuda:2"), ("cuda", 2))
        self.assertEqual(BackendManager._parse_cuda_device("cuda_3"), ("cuda", 3))

    def test_invalid_cuda_index_is_invalid_request(self) -> None:
        for device in ("cuda:-1", "cuda:x", "cuda:256"):
            with self.subTest(device=device):
                with self.assertRaises(WorkerError) as context:
                    BackendManager._parse_cuda_device(device)
                self.assertEqual(context.exception.code, "invalid_request")

    def test_device_index_is_separate_and_part_of_model_cache_key(self) -> None:
        created: list[dict[str, object]] = []

        class FakeModel:
            def __init__(self, model_path: str, **kwargs: object) -> None:
                created.append({"modelPath": model_path, **kwargs})

            def transcribe(self, audio_path: str, **kwargs: object) -> tuple[list[object], object]:
                return [], SimpleNamespace(language="en", language_probability=0.9)

        fake_module = SimpleNamespace(WhisperModel=FakeModel)
        manager = BackendManager()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            audio = root / "audio.wav"
            write_wav(audio)
            with patch.object(manager, "_import_optional", return_value=fake_module):
                for device in ("cuda:0", "cuda_1"):
                    manager.transcribe_faster_whisper(
                        audio_path=audio,
                        backend="faster_whisper_cuda",
                        model_path=model,
                        device=device,
                        language=None,
                        compute_type="float16",
                        beam_size=1,
                    )

        self.assertEqual(len(created), 2)
        self.assertEqual(created[0]["device"], "cuda")
        self.assertEqual(created[0]["device_index"], 0)
        self.assertEqual(created[1]["device_index"], 1)


if __name__ == "__main__":
    unittest.main()
