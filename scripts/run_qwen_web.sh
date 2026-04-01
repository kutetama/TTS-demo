#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/.venv/bin/activate"
VENV_UVICORN="${ROOT_DIR}/.venv/bin/uvicorn"

export QWEN_TTS_MODEL="${QWEN_TTS_MODEL:-Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign}"
export QWEN_TTS_MODE="${QWEN_TTS_MODE:-voice_design}"
export QWEN_TTS_DEVICE="${QWEN_TTS_DEVICE:-cuda:0}"
export QWEN_TTS_DTYPE="${QWEN_TTS_DTYPE:-bfloat16}"
export QWEN_TTS_HOST="${QWEN_TTS_HOST:-0.0.0.0}"
export QWEN_TTS_PORT="${QWEN_TTS_PORT:-8090}"

cd "${ROOT_DIR}"
"${VENV_UVICORN}" app.main:app --host "${QWEN_TTS_HOST}" --port "${QWEN_TTS_PORT}"
