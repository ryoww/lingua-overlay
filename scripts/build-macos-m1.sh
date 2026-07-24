#!/usr/bin/env bash

set -Eeuo pipefail

fail() {
    printf 'Error: %s\n' "$1" >&2
    exit 1
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || fail "Required command not found: $1"
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"

[[ "$(uname -s)" == "Darwin" ]] || fail "This script must be run on macOS."
[[ "$(uname -m)" == "arm64" ]] || fail "This script targets an Apple Silicon Mac (arm64)."

require_command xcode-select
require_command brew
require_command node
require_command pnpm
require_command rustc
require_command cargo
require_command uv
require_command curl
require_command shasum

xcode-select -p >/dev/null 2>&1 || fail "Xcode Command Line Tools are required. Run: xcode-select --install"

llvm_prefix="$(brew --prefix llvm 2>/dev/null)" || fail "Homebrew LLVM is required. Run: brew install llvm"
libclang_path="$llvm_prefix/lib"
[[ -f "$libclang_path/libclang.dylib" ]] || fail "libclang.dylib was not found. Run: brew install llvm"

node_version="$(node --version)"
pnpm_version="$(pnpm --version)"
[[ "$node_version" == "v24.14.0" ]] || fail "Node.js v24.14.0 is required; found $node_version"
[[ "$pnpm_version" == "10.33.0" ]] || fail "pnpm 10.33.0 is required; found $pnpm_version"

printf 'Repository: %s\n' "$repo_root"
printf 'Node.js: %s\n' "$node_version"
printf 'pnpm: %s\n' "$pnpm_version"
printf 'Rust: %s\n' "$(rustc --version)"
printf 'uv: %s\n' "$(uv --version)"

export LIBCLANG_PATH="$libclang_path"

model_root="$repo_root/model"
nllb_model_path="$model_root/nllb-200-distilled-600M-ct2"
whisper_model_path="$model_root/whisper/ggml-small-q5_1.bin"
whisper_model_url="https://huggingface.co/ggerganov/whisper.cpp/resolve/c521a4b02f422512d734391fdf08bb08c0862f68/ggml-small-q5_1.bin?download=true"
whisper_model_sha256="ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb"
export LINGUA_MODEL_DIR="$model_root"
export LINGUA_CACHE_DIR="$repo_root/.cache"

verify_whisper_model() {
    local model_path="$1"
    local actual_sha256
    actual_sha256="$(shasum -a 256 "$model_path" | cut -d ' ' -f 1)"
    [[ "$actual_sha256" == "$whisper_model_sha256" ]]
}

download_whisper_model() {
    if [[ -f "$whisper_model_path" ]]; then
        [[ -s "$whisper_model_path" ]] || fail "Whisper model is empty: $whisper_model_path"
        verify_whisper_model "$whisper_model_path" || fail "Whisper model checksum mismatch: $whisper_model_path"
        printf 'Whisper model already exists: %s\n' "$whisper_model_path"
        return
    fi

    mkdir -p "$(dirname -- "$whisper_model_path")"
    local temporary_path
    temporary_path="$(mktemp "${TMPDIR:-/tmp}/lingua-overlay-whisper.XXXXXX")"
    if ! curl --fail --location --retry 3 --retry-delay 2 --progress-bar --output "$temporary_path" "$whisper_model_url"; then
        rm -f "$temporary_path"
        fail "Whisper model download failed."
    fi

    if ! verify_whisper_model "$temporary_path"; then
        rm -f "$temporary_path"
        fail "Downloaded Whisper model checksum mismatch."
    fi
    mv "$temporary_path" "$whisper_model_path"
    printf 'Downloaded Whisper model: %s\n' "$whisper_model_path"
}

prepare_nllb_model() {
    if [[ -d "$nllb_model_path" ]]; then
        [[ -s "$nllb_model_path/config.json" && -s "$nllb_model_path/model.bin" ]] ||
            fail "NLLB model directory exists but is incomplete: $nllb_model_path"
        printf 'NLLB model already exists: %s\n' "$nllb_model_path"
        return
    fi

    cd -- "$repo_root/inference-worker"
    uv sync --locked --group model-prep
    uv run --no-sync python scripts/prepare_models.py nllb --quantization int8
}

download_whisper_model
prepare_nllb_model

cd -- "$repo_root"
pnpm install --frozen-lockfile

cd -- "$repo_root/inference-worker"
uv sync --locked --extra translation

cd -- "$repo_root"
pnpm tauri build --no-bundle --features whisper-metal

binary_path="$repo_root/src-tauri/target/release/lingua-overlay"
[[ -f "$binary_path" ]] || fail "Build succeeded but the executable was not found: $binary_path"

printf 'Build complete.\n'
printf 'Executable: %s\n' "$binary_path"
printf 'Size: %s bytes\n' "$(stat -f '%z' "$binary_path")"
