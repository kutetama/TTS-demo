from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import soundfile as sf
from fastapi import UploadFile

from app.config import (
    BASE_MODEL,
    CUSTOM_VOICE_MODEL,
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODE,
    DEFAULT_MODEL,
    DEFAULT_SPEAKER,
    DEFAULT_USE_FLASH_ATTN,
    OUTPUT_DIR,
    VENDOR_DIR,
    VOICECLONE_SAMPLE_AUDIO,
    VOICECLONE_SAMPLE_KEY,
    VOICE_DESIGN_MODEL,
)


class TTSGenerationError(RuntimeError):
    pass


class QwenTTSService:
    def __init__(self) -> None:
        self.model_name = DEFAULT_MODEL
        self.device = DEFAULT_DEVICE
        self.dtype_name = DEFAULT_DTYPE
        self.mode = DEFAULT_MODE
        self.default_language = DEFAULT_LANGUAGE
        self.default_speaker = DEFAULT_SPEAKER
        self.default_max_new_tokens = DEFAULT_MAX_NEW_TOKENS
        self.use_flash_attn = DEFAULT_USE_FLASH_ATTN
        self.model_by_mode = {
            "voice_design": VOICE_DESIGN_MODEL,
            "custom_voice": CUSTOM_VOICE_MODEL,
            "base": BASE_MODEL,
        }
        self._model = None
        self._loaded_model_name: str | None = None
        self._loaded_mode: str | None = None
        self._torch = None
        self._load_lock = asyncio.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def generate(
        self,
        *,
        text: str,
        language: str,
        prompt: str,
        mode: str,
        speaker: str,
        temperature: float,
        top_p: float,
        top_k: int,
        max_new_tokens: int,
        ref_audio: UploadFile | None,
        ref_audio_preset: str,
        ref_text: str,
    ) -> dict[str, str | int | None | list[dict[str, str | int | None]]]:
        if not text.strip():
            raise TTSGenerationError("Text is required.")

        normalized_mode = (mode or self.mode).strip().lower()
        if normalized_mode == "voice_clone":
            normalized_mode = "base"
        model = await self._ensure_model_loaded(normalized_mode)
        normalized_language = (language or self.default_language).strip() or self.default_language
        normalized_prompt = (prompt or "").strip()
        normalized_speaker = (speaker or self.default_speaker).strip() or self.default_speaker
        speakers = [part.strip() for part in normalized_speaker.split(",") if part.strip()]
        if not speakers:
            speakers = [self.default_speaker]
        effective_max_new_tokens = max_new_tokens or self.default_max_new_tokens

        wavs, sample_rate = await asyncio.to_thread(
            self._run_generation,
            model,
            text.strip(),
            normalized_language,
            normalized_prompt,
            normalized_mode,
            speakers,
            temperature,
            top_p,
            top_k,
            effective_max_new_tokens,
            ref_audio,
            ref_audio_preset.strip(),
            ref_text.strip(),
        )

        if not wavs:
            raise TTSGenerationError("The model returned no audio.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_items: list[dict[str, str | int | None]] = []
        for index, wav in enumerate(wavs):
            output_path = OUTPUT_DIR / f"{uuid4().hex}.wav"
            normalized_wav = self._normalize_waveform(wav)
            sf.write(output_path, normalized_wav, sample_rate, subtype="PCM_16")
            item_speaker = speakers[index] if normalized_mode == "custom_voice" and index < len(speakers) else None
            output_items.append(
                {
                    "speaker": item_speaker,
                    "sample_rate": int(sample_rate),
                    "output_path": str(output_path),
                }
            )

        return {
            "text": text.strip(),
            "language": normalized_language,
            "mode": normalized_mode,
            "prompt": normalized_prompt,
            "speaker": ", ".join(speakers) if normalized_mode == "custom_voice" else None,
            "sample_rate": int(sample_rate),
            "output_path": str(output_items[0]["output_path"]),
            "model_name": self.model_by_mode.get(normalized_mode, self.model_name),
            "items": output_items,
        }

    async def _ensure_model_loaded(self, mode: str):
        requested_model_name = self._get_model_name_for_mode(mode)
        if self._model is not None and self._loaded_model_name == requested_model_name:
            return self._model

        async with self._load_lock:
            if self._model is not None and self._loaded_model_name == requested_model_name:
                return self._model

            if str(VENDOR_DIR) not in sys.path:
                sys.path.insert(0, str(VENDOR_DIR))

            try:
                import torch
                from qwen_tts import Qwen3TTSModel
            except Exception as exc:
                raise TTSGenerationError(
                    "Qwen3-TTS dependencies are not installed. Run scripts/setup_qwen_tts.sh first."
                ) from exc

            dtype = self._resolve_dtype(torch)
            model_kwargs = {
                "device_map": self.device,
                "dtype": dtype,
            }
            if self.use_flash_attn:
                model_kwargs["attn_implementation"] = "flash_attention_2"

            self._release_loaded_model()
            self._model = await asyncio.to_thread(
                Qwen3TTSModel.from_pretrained,
                requested_model_name,
                **model_kwargs,
            )
            self._torch = torch
            self._loaded_model_name = requested_model_name
            self._loaded_mode = mode
            self.model_name = requested_model_name

        return self._model

    def _get_model_name_for_mode(self, mode: str) -> str:
        normalized_mode = (mode or self.mode).strip().lower()
        if normalized_mode == "voice_clone":
            normalized_mode = "base"
        if normalized_mode not in self.model_by_mode:
            raise TTSGenerationError(f"Unsupported mode: {mode}")
        return self.model_by_mode[normalized_mode]

    def _release_loaded_model(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._loaded_model_name = None
        self._loaded_mode = None
        if self._torch is not None and hasattr(self._torch, "cuda") and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def _resolve_dtype(self, torch_module):
        name = self.dtype_name.lower()
        mapping = {
            "bf16": torch_module.bfloat16,
            "bfloat16": torch_module.bfloat16,
            "fp16": torch_module.float16,
            "float16": torch_module.float16,
            "fp32": torch_module.float32,
            "float32": torch_module.float32,
        }
        if name not in mapping:
            raise TTSGenerationError(f"Unsupported dtype: {self.dtype_name}")
        return mapping[name]

    def _run_generation(
        self,
        model,
        text: str,
        language: str,
        prompt: str,
        mode: str,
        speakers: list[str],
        temperature: float,
        top_p: float,
        top_k: int,
        max_new_tokens: int,
        ref_audio: UploadFile | None,
        ref_audio_preset: str,
        ref_text: str,
    ):
        common_kwargs = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
        }

        if mode == "voice_design":
            return model.generate_voice_design(
                text=text,
                language=language,
                instruct=prompt,
                **common_kwargs,
            )

        if mode == "custom_voice":
            return model.generate_custom_voice(
                text=[text] * len(speakers),
                language=[language] * len(speakers),
                speaker=speakers,
                instruct=[prompt] * len(speakers),
                **common_kwargs,
            )

        if mode == "base":
            preset_audio_path = self._resolve_preset_audio(ref_audio_preset)
            if ref_audio is None and preset_audio_path is None:
                raise TTSGenerationError("Reference audio is required for Base mode.")
            if not ref_text:
                raise TTSGenerationError("Reference transcript is required for Base mode.")

            temp_path = None
            try:
                ref_audio_input: str
                if preset_audio_path is not None:
                    ref_audio_input = str(preset_audio_path)
                else:
                    with NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                        shutil.copyfileobj(ref_audio.file, temp_file)
                        temp_path = temp_file.name
                    ref_audio_input = temp_path

                voice_clone_prompt = model.create_voice_clone_prompt(
                    ref_audio=ref_audio_input,
                    ref_text=ref_text,
                )
                return model.generate_voice_clone(
                    text=text,
                    language=language,
                    voice_clone_prompt=voice_clone_prompt,
                    **common_kwargs,
                )
            finally:
                if temp_path:
                    Path(temp_path).unlink(missing_ok=True)
                if ref_audio is not None:
                    ref_audio.file.seek(0)

        raise TTSGenerationError(f"Unsupported mode: {mode}")

    def _normalize_waveform(self, waveform) -> np.ndarray:
        audio = np.asarray(waveform, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)

        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak < 1e-6:
            return audio

        target_peak = 0.92
        gain = min(target_peak / peak, 8.0)
        return np.clip(audio * gain, -0.98, 0.98)

    def _resolve_preset_audio(self, preset_key: str) -> Path | None:
        if not preset_key:
            return None
        if preset_key != VOICECLONE_SAMPLE_KEY:
            raise TTSGenerationError(f"Unknown reference audio preset: {preset_key}")
        if not VOICECLONE_SAMPLE_AUDIO.exists():
            raise TTSGenerationError("VoiceClone sample audio is not available on the server.")
        return VOICECLONE_SAMPLE_AUDIO


_service: QwenTTSService | None = None


def get_tts_service() -> QwenTTSService:
    global _service
    if _service is None:
        _service = QwenTTSService()
    return _service
