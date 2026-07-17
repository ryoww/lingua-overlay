from __future__ import annotations

import struct
import wave
from dataclasses import dataclass
from pathlib import Path

from .errors import WorkerError


@dataclass(frozen=True, slots=True)
class WavInfo:
    path: Path
    frames: int
    sample_rate: int
    channels: int
    sample_width: int

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.sample_rate


def validate_wav(path: Path) -> WavInfo:
    if not path.is_file():
        raise WorkerError(
            "audio_not_found",
            "音声ファイルが見つかりません。",
            {"audioPath": str(path)},
        )
    try:
        with wave.open(str(path), "rb") as wav:
            info = WavInfo(
                path=path,
                frames=wav.getnframes(),
                sample_rate=wav.getframerate(),
                channels=wav.getnchannels(),
                sample_width=wav.getsampwidth(),
            )
            compression = wav.getcomptype()
    except (EOFError, wave.Error) as exc:
        raise WorkerError(
            "invalid_audio",
            "有効なPCM WAVファイルではありません。",
            {"audioPath": str(path), "reason": str(exc)},
        ) from exc

    problems: dict[str, object] = {}
    if info.sample_rate != 16_000:
        problems["sampleRate"] = info.sample_rate
    if info.channels != 1:
        problems["channels"] = info.channels
    if info.sample_width not in {1, 2, 3, 4}:
        problems["sampleWidthBytes"] = info.sample_width
    if info.frames <= 0:
        problems["frames"] = info.frames
    if compression != "NONE":
        problems["compression"] = compression
    if problems:
        problems["required"] = "16 kHz / mono / non-empty PCM WAV"
        raise WorkerError("invalid_audio", "音声は16 kHz・モノラルのPCM WAVにしてください。", problems)
    return info


def read_normalized_samples(path: Path) -> tuple[WavInfo, list[float]]:
    info = validate_wav(path)
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(info.frames)

    if info.sample_width == 1:
        samples = [(value - 128) / 128.0 for value in raw]
    elif info.sample_width == 2:
        samples = [value / 32768.0 for (value,) in struct.iter_unpack("<h", raw)]
    elif info.sample_width == 4:
        samples = [value / 2147483648.0 for (value,) in struct.iter_unpack("<i", raw)]
    else:
        samples = [_decode_pcm24(raw[index : index + 3]) for index in range(0, len(raw), 3)]
    return info, samples


def _decode_pcm24(chunk: bytes) -> float:
    value = int.from_bytes(chunk, "little", signed=False)
    if value & 0x800000:
        value -= 1 << 24
    return value / 8388608.0
