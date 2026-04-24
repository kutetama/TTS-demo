from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import soundfile as sf
from fastapi import UploadFile

from app.config import (
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    OUTPUT_DIR,
)


class VoxCPMGenerationError(RuntimeError):
    pass


class VoxCPMService:
    def __init__(self) -> None:
        self.model_name = "VoxCPM2"
        self.device = DEFAULT_DEVICE
        self.dtype_name = DEFAULT_DTYPE
        self.default_language = DEFAULT_LANGUAGE
        self.default_temperature = DEFAULT_TEMPERATURE
        self.default_top_p = DEFAULT_TOP_P
        self.default_top_k = DEFAULT_TOP_K
        self.default_repetition_penalty = DEFAULT_REPETITION_PENALTY
        self.default_max_new_tokens = DEFAULT_MAX_NEW_TOKENS
        self._model = None
        self._load_lock = asyncio.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def _ensure_model_loaded(self) -> object:
        """VoxCPM2 모델을 로드합니다 (Coarse-to-Fine 구조)."""
        if self._model is not None:
            return self._model

        async with self._load_lock:
            if self._model is not None:
                return self._model

            try:
                from voxcpm import VoxCPM
            except ImportError as exc:
                raise VoxCPMGenerationError(
                    "VoxCPM dependencies are not installed. Run: pip install voxcpm"
                ) from exc

            self._model = await asyncio.to_thread(
                VoxCPM.from_pretrained,
                "openbmb/VoxCPM2",
                load_denoiser=False,
            )

        return self._model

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
        repetition_penalty: float,
        max_new_tokens: int,
        ref_audio: UploadFile | None,
        ref_audio_preset: str,
        ref_text: str,
        use_voiceclone_long_form: bool,
        voice_design_reference_text: str,
    ) -> dict:
        """VoxCPM2로 텍스트를 음성으로 변환합니다."""
        if not text.strip():
            raise VoxCPMGenerationError("Text is required.")

        model = await self._ensure_model_loaded()

        # VoxCPM2는 텍스트 -> 오디오 직접 변환 (Coarse-to-Fine)
        wav = await asyncio.to_thread(
            model.generate,
            text=text.strip(),
            cfg_value=temperature,  # cfg_value로 temperature 전달
            inference_timesteps=min(max(5, int(top_k / 4)), 20),  # 품질/속도 균형
        )

        if wav is None or len(wav) == 0:
            raise VoxCPMGenerationError("The model returned no audio.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / f"{uuid4().hex}.wav"

        # Normalize and save
        audio_array = np.asarray(wav, dtype=np.float32)
        peak = float(np.max(np.abs(audio_array))) if audio_array.size else 0.0
        if peak > 1e-6:
            target_peak = 0.92
            gain = min(target_peak / peak, 8.0)
            audio_array = np.clip(audio_array * gain, -0.98, 0.98)

        sample_rate = getattr(model.tts_model, "sample_rate", 24000)
        sf.write(output_path, audio_array, sample_rate, subtype="PCM_16")

        return {
            "text": text.strip(),
            "language": language or self.default_language,
            "mode": "voxcpm",
            "prompt": prompt,
            "speaker": None,
            "sample_rate": int(sample_rate),
            "output_path": str(output_path),
            "model_name": self.model_name,
            "items": [
                {
                    "speaker": None,
                    "sample_rate": int(sample_rate),
                    "output_path": str(output_path),
                }
            ],
        }


_service: VoxCPMService | None = None


def get_voxcpm_service() -> VoxCPMService:
    """VoxCPM 서비스 싱글턴을 반환합니다."""
    global _service
    if _service is None:
        _service = VoxCPMService()
    return _service
