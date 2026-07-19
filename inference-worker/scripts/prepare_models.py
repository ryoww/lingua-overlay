from __future__ import annotations

import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("prepare-models")


def configured_directory(variable: str, default_name: str) -> Path:
    configured = os.environ.get(variable)
    path = Path(configured).expanduser() if configured else REPOSITORY_ROOT / default_name
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return path.resolve()


def command_path(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise SystemExit(
            f"{name}が見つかりません。先に `uv sync --locked --group model-prep` を実行してください。"
        )
    return executable


def ensure_output(output: Path, force: bool, *, dry_run: bool) -> None:
    if output.exists() and not output.is_dir():
        raise SystemExit(f"出力先がディレクトリではありません: {output}")
    if output.exists() and any(output.iterdir()) and not force:
        raise SystemExit(f"出力先が空ではありません: {output}（上書きする場合は --force）")
    if not dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)


def run_command(command: list[str], *, dry_run: bool) -> None:
    LOGGER.info("実行コマンド: %s", shlex.join(command))
    if dry_run:
        return
    environment = os.environ.copy()
    cache = configured_directory("LINGUA_CACHE_DIR", ".cache")
    cache.mkdir(parents=True, exist_ok=True)
    environment.setdefault("HF_HOME", str(cache / "huggingface"))
    environment.setdefault("HUGGINGFACE_HUB_CACHE", str(cache / "huggingface" / "hub"))
    subprocess.run(command, check=True, env=environment)


def prepare_nllb(args: argparse.Namespace) -> None:
    output = args.output or configured_directory("LINGUA_MODEL_DIR", "model") / "nllb-200-distilled-600M-ct2"
    output = output.resolve()
    ensure_output(output, args.force, dry_run=args.dry_run)
    command = [
        command_path("ct2-transformers-converter") if not args.dry_run else "ct2-transformers-converter",
        "--model",
        args.source,
        "--output_dir",
        str(output),
        "--quantization",
        args.quantization,
        "--copy_files",
        "generation_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer_config.json",
    ]
    if args.force:
        command.append("--force")
    run_command(command, dry_run=args.dry_run)


def prepare_opus_mt(args: argparse.Namespace) -> None:
    """Prepare the Japanese↔English OPUS-MT pair for the low-latency mode."""
    output = args.output or configured_directory("LINGUA_MODEL_DIR", "model") / "opus-mt-ja-en-ct2"
    output = output.resolve()
    ensure_output(output, args.force, dry_run=args.dry_run)
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)

    for source, direction in (
        ("Helsinki-NLP/opus-mt-ja-en", "ja-en"),
        ("Helsinki-NLP/opus-mt-en-jap", "en-ja"),
    ):
        command = [
            command_path("ct2-transformers-converter") if not args.dry_run else "ct2-transformers-converter",
            "--model",
            source,
            "--output_dir",
            str(output / direction),
            "--quantization",
            args.quantization,
            "--copy_files",
            "source.spm",
            "target.spm",
            "vocab.json",
            "tokenizer_config.json",
        ]
        if args.force:
            command.append("--force")
        run_command(command, dry_run=args.dry_run)


def prepare_quickmt(args: argparse.Namespace) -> None:
    output = args.output or configured_directory("LINGUA_MODEL_DIR", "model") / "quickmt-ja-en-ct2"
    output = output.resolve()
    ensure_output(output, args.force, dry_run=args.dry_run)
    if args.dry_run:
        return
    from huggingface_hub import snapshot_download

    output.mkdir(parents=True, exist_ok=True)
    for repository, direction in (("quickmt/quickmt-ja-en", "ja-en"), ("quickmt/quickmt-en-ja", "en-ja")):
        snapshot_download(
            repository,
            local_dir=output / direction,
            ignore_patterns=["eole-model/*", ".ipynb_checkpoints/*"],
        )


def prepare_openvino_whisper(args: argparse.Namespace) -> None:
    output = args.output or configured_directory("LINGUA_MODEL_DIR", "model") / "whisper-small-openvino"
    output = output.resolve()
    ensure_output(output, args.force, dry_run=args.dry_run)
    command = [
        command_path("optimum-cli") if not args.dry_run else "optimum-cli",
        "export",
        "openvino",
        "--model",
        args.source,
        "--task",
        "automatic-speech-recognition-with-past",
        "--weight-format",
        args.weight_format,
    ]
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command.append(str(output))
    run_command(command, dry_run=args.dry_run)


def path_argument(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return path.resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lingua Overlay用モデルを明示的に変換します。")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    nllb = subparsers.add_parser("nllb", help="NLLBをCTranslate2形式へ変換")
    nllb.add_argument("--source", default="facebook/nllb-200-distilled-600M")
    nllb.add_argument("--output", type=path_argument)
    nllb.add_argument("--quantization", choices=["int8", "float16", "float32"], default="int8")
    nllb.add_argument("--force", action="store_true")
    nllb.add_argument("--dry-run", action="store_true")
    nllb.set_defaults(handler=prepare_nllb)

    opus_mt = subparsers.add_parser("opus-mt", help="日英・英日のOPUS-MTをCTranslate2形式へ変換")
    opus_mt.add_argument("--output", type=path_argument)
    opus_mt.add_argument("--quantization", choices=["int8", "float16", "float32"], default="int8")
    opus_mt.add_argument("--force", action="store_true")
    opus_mt.add_argument("--dry-run", action="store_true")
    opus_mt.set_defaults(handler=prepare_opus_mt)

    quickmt = subparsers.add_parser("quickmt", help="日英・英日のQuickMTをダウンロード")
    quickmt.add_argument("--output", type=path_argument)
    quickmt.add_argument("--force", action="store_true")
    quickmt.add_argument("--dry-run", action="store_true")
    quickmt.set_defaults(handler=prepare_quickmt)

    whisper = subparsers.add_parser("openvino-whisper", help="WhisperをOpenVINO IRへ変換")
    whisper.add_argument("--source", default="openai/whisper-small")
    whisper.add_argument("--output", type=path_argument)
    whisper.add_argument("--weight-format", choices=["fp16", "int8"], default="fp16")
    whisper.add_argument("--trust-remote-code", action="store_true")
    whisper.add_argument("--force", action="store_true")
    whisper.add_argument("--dry-run", action="store_true")
    whisper.set_defaults(handler=prepare_openvino_whisper)
    return parser


def main() -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        args.handler(args)
    except subprocess.CalledProcessError as exc:
        LOGGER.error("モデル変換コマンドが終了コード%dで失敗しました。", exc.returncode)
        return exc.returncode or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
