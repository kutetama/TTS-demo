from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "output"
STATIC_DIR = BASE_DIR / "app" / "static"
VENDOR_DIR = BASE_DIR / "vendor" / "Qwen3-TTS"
VOICECLONE_SAMPLE_KEY = "voiceclone_demo"
VOICECLONE_SAMPLE_AUDIO = BASE_DIR / "김미애_광고 밝은_03.mp3"

APP_TITLE = "Qwen3-TTS DGX Spark Demo"
APP_VERSION = "0.2.0"

DEFAULT_MODEL = os.getenv("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
VOICE_DESIGN_MODEL = os.getenv("QWEN_TTS_MODEL_VOICE_DESIGN", DEFAULT_MODEL)
CUSTOM_VOICE_MODEL = os.getenv("QWEN_TTS_MODEL_CUSTOM_VOICE", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
BASE_MODEL = os.getenv("QWEN_TTS_MODEL_BASE", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
DEFAULT_DEVICE = os.getenv("QWEN_TTS_DEVICE", "cuda:0")
DEFAULT_DTYPE = os.getenv("QWEN_TTS_DTYPE", "bfloat16")
DEFAULT_LANGUAGE = os.getenv("QWEN_TTS_LANGUAGE", "Korean")
DEFAULT_MODE = os.getenv("QWEN_TTS_MODE", "voice_design")
DEFAULT_SPEAKER = os.getenv("QWEN_TTS_SPEAKER", "Chelsie")
DEFAULT_HOST = os.getenv("QWEN_TTS_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.getenv("QWEN_TTS_PORT", "8090"))
DEFAULT_TEMPERATURE = float(os.getenv("QWEN_TTS_TEMPERATURE", "0.7"))
DEFAULT_TOP_P = float(os.getenv("QWEN_TTS_TOP_P", "0.9"))
DEFAULT_TOP_K = int(os.getenv("QWEN_TTS_TOP_K", "40"))
DEFAULT_REPETITION_PENALTY = float(os.getenv("QWEN_TTS_REPETITION_PENALTY", "1.05"))
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("QWEN_TTS_MAX_NEW_TOKENS", "3072"))
APP_BASE_PATH = os.getenv("QWEN_TTS_BASE_PATH", "/tts")
ASSET_VERSION = os.getenv("QWEN_TTS_ASSET_VERSION", "20260403-4")
LONG_FORM_CHUNK_MAX_CHARS = int(os.getenv("QWEN_TTS_LONG_FORM_CHUNK_MAX_CHARS", "170"))
LONG_FORM_CHUNK_MIN_CHARS = int(os.getenv("QWEN_TTS_LONG_FORM_CHUNK_MIN_CHARS", "60"))
LONG_FORM_BATCH_SIZE = int(os.getenv("QWEN_TTS_LONG_FORM_BATCH_SIZE", "4"))
LONG_FORM_SILENCE_MS = int(os.getenv("QWEN_TTS_LONG_FORM_SILENCE_MS", "140"))
VOICE_DESIGN_REFERENCE_MAX_CHARS = int(os.getenv("QWEN_TTS_VOICE_DESIGN_REFERENCE_MAX_CHARS", "90"))

# FlashAttention can be disabled by default because ARM64 environments often
# require extra validation before enabling compiled attention backends.
DEFAULT_USE_FLASH_ATTN = os.getenv("QWEN_TTS_FLASH_ATTN", "0") == "1"
