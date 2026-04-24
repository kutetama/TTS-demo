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
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_SPEAKER,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    DEFAULT_USE_FLASH_ATTN,
    LONG_FORM_BATCH_SIZE,
    LONG_FORM_CHUNK_MAX_CHARS,
    LONG_FORM_CHUNK_MIN_CHARS,
    LONG_FORM_SILENCE_MS,
    OUTPUT_DIR,
    VENDOR_DIR,
    VOICE_DESIGN_REFERENCE_MAX_CHARS,
    VOICECLONE_SAMPLE_AUDIO,
    VOICECLONE_SAMPLE_KEY,
    VOICE_DESIGN_MODEL,
)
from app.services.long_form import merge_wavs_with_silence, select_reference_seed_text, split_long_form_text
from app.services.voxcpm import VoxCPMGenerationError, get_voxcpm_service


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
        self.default_temperature = DEFAULT_TEMPERATURE
        self.default_top_p = DEFAULT_TOP_P
        self.default_top_k = DEFAULT_TOP_K
        self.default_repetition_penalty = DEFAULT_REPETITION_PENALTY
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
        repetition_penalty: float,
        max_new_tokens: int,
        ref_audio: UploadFile | None,
        ref_audio_preset: str,
        ref_text: str,
        use_voiceclone_long_form: bool,
        voice_design_reference_text: str,
    ) -> dict[str, str | int | None | list[dict[str, str | int | None]]]:
        if not text.strip():
            raise TTSGenerationError("Text is required.")

        normalized_mode = (mode or self.mode).strip().lower()
        if normalized_mode == "voice_clone":
            normalized_mode = "base"
        normalized_language = (language or self.default_language).strip() or self.default_language
        normalized_prompt = (prompt or "").strip()
        normalized_speaker = (speaker or self.default_speaker).strip() or self.default_speaker
        speakers = [part.strip() for part in normalized_speaker.split(",") if part.strip()]
        if not speakers:
            speakers = [self.default_speaker]
        effective_temperature = temperature or self.default_temperature
        effective_top_p = top_p or self.default_top_p
        effective_top_k = top_k or self.default_top_k
        effective_repetition_penalty = repetition_penalty or self.default_repetition_penalty
        effective_max_new_tokens = max_new_tokens or self.default_max_new_tokens

        # VoxCPM 모드 추가 (tokenzier-free TTS)
        if normalized_mode == "voxcpm":
            service = get_voxcpm_service()
            return await service.generate(
                text=text.strip(),
                language=normalized_language,
                prompt=normalized_prompt,
                mode=normalized_mode,
                speaker=speaker,
                temperature=effective_temperature,
                top_p=effective_top_p,
                top_k=effective_top_k,
                repetition_penalty=effective_repetition_penalty,
                max_new_tokens=effective_max_new_tokens,
                ref_audio=ref_audio,
                ref_audio_preset=ref_audio_preset,
                ref_text=ref_text,
                use_voiceclone_long_form=use_voiceclone_long_form,
                voice_design_reference_text=voice_design_reference_text,
            )

        if normalized_mode == "voice_design" and use_voiceclone_long_form:
            return await self._generate_voice_design_long_form(
                text=text.strip(),
                language=normalized_language,
                prompt=normalized_prompt,
                temperature=effective_temperature,
                top_p=effective_top_p,
                top_k=effective_top_k,
                repetition_penalty=effective_repetition_penalty,
                max_new_tokens=effective_max_new_tokens,
                reference_text=voice_design_reference_text.strip(),
            )

        model = await self._ensure_model_loaded(normalized_mode)
        wavs, sample_rate = await asyncio.to_thread(
            self._run_generation,
            model,
            text.strip(),
            normalized_language,
            normalized_prompt,
            normalized_mode,
            speakers,
            effective_temperature,
            effective_top_p,
            effective_top_k,
            effective_repetition_penalty,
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

    async def _generate_voice_design_long_form(
        self,
        *,
        text: str,
        language: str,
        prompt: str,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        max_new_tokens: int,
        reference_text: str,
    ) -> dict[str, str | int | None | list[dict[str, str | int | None]]]:
        chunks = split_long_form_text(
            text,
            max_chars=LONG_FORM_CHUNK_MAX_CHARS,
            min_chars=LONG_FORM_CHUNK_MIN_CHARS,
        )
        if not chunks:
            raise TTSGenerationError("Long-form text is empty after normalization.")

        seed_text = (reference_text or "").strip() or select_reference_seed_text(
            text,
            max_chars=VOICE_DESIGN_REFERENCE_MAX_CHARS,
        )
        if not seed_text:
            raise TTSGenerationError("Reference seed text could not be prepared for long-form generation.")

        design_model = await self._ensure_model_loaded("voice_design")
        reference_wavs, reference_sample_rate = await asyncio.to_thread(
            design_model.generate_voice_design,
            text=seed_text,
            instruct=prompt,
            language=language,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens,
        )
        if not reference_wavs:
            raise TTSGenerationError("VoiceDesign failed to create a reference clip for long-form generation.")

        reference_audio = (np.asarray(reference_wavs[0], dtype=np.float32), int(reference_sample_rate))
        base_model = await self._ensure_model_loaded("base")
        prompt_items = await asyncio.to_thread(
            base_model.create_voice_clone_prompt,
            reference_audio,
            seed_text,
        )

        all_wavs: list[np.ndarray] = []
        sample_rate: int | None = None
        for start in range(0, len(chunks), LONG_FORM_BATCH_SIZE):
            batch = chunks[start : start + LONG_FORM_BATCH_SIZE]
            wavs, batch_sample_rate = await asyncio.to_thread(
                base_model.generate_voice_clone,
                batch,
                [language] * len(batch),
                voice_clone_prompt=prompt_items,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens,
            )
            if not wavs:
                raise TTSGenerationError("Long-form voice clone returned no audio for one of the segments.")
            sample_rate = int(batch_sample_rate)
            all_wavs.extend(np.asarray(wav, dtype=np.float32) for wav in wavs)

        if sample_rate is None or not all_wavs:
            raise TTSGenerationError("Long-form pipeline returned no audio.")

        merged_wav = merge_wavs_with_silence(
            all_wavs,
            sample_rate=sample_rate,
            silence_ms=LONG_FORM_SILENCE_MS,
        )
        output_path = OUTPUT_DIR / f"{uuid4().hex}.wav"
        sf.write(output_path, self._normalize_waveform(merged_wav), sample_rate, subtype="PCM_16")

        return {
            "text": text,
            "language": language,
            "mode": "voice_design",
            "prompt": prompt,
            "speaker": None,
            "pipeline": "voice_design_then_voice_clone",
            "segment_count": len(chunks),
            "reference_text": seed_text,
            "sample_rate": sample_rate,
            "output_path": str(output_path),
            "model_name": BASE_MODEL,
            "items": [],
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
        repetition_penalty: float,
        max_new_tokens: int,
        ref_audio: UploadFile | None,
        ref_audio_preset: str,
        ref_text: str,
    ):
        common_kwargs = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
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
            if ref_audio is not None:
                self._validate_reference_audio_upload(ref_audio)

            temp_source_path = None
            temp_wav_path = None
            try:
                ref_audio_input: str
                if preset_audio_path is not None:
                    ref_audio_input = self._prepare_reference_audio_path(preset_audio_path)
                    temp_wav_path = ref_audio_input
                else:
                    original_suffix = Path(ref_audio.filename or "").suffix or ".bin"
                    with NamedTemporaryFile(suffix=original_suffix, delete=False) as temp_file:
                        shutil.copyfileobj(ref_audio.file, temp_file)
                        temp_source_path = temp_file.name
                    ref_audio_input = self._prepare_reference_audio_path(Path(temp_source_path))
                    temp_wav_path = ref_audio_input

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
                if temp_source_path:
                    Path(temp_source_path).unlink(missing_ok=True)
                if temp_wav_path:
                    Path(temp_wav_path).unlink(missing_ok=True)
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

    def _validate_reference_audio_upload(self, ref_audio: UploadFile) -> None:
        suffix = Path(ref_audio.filename or "").suffix.lower()
        content_type = (ref_audio.content_type or "").lower()
        if suffix == ".mp3" or content_type in {"audio/mpeg", "audio/mp3"}:
            return
        raise TTSGenerationError("Reference audio must be an MP3 file.")

    def _prepare_reference_audio_path(self, source_path: Path) -> str:
        try:
            audio, sample_rate = sf.read(str(source_path), always_2d=False)
        except Exception as exc:
            try:
                import torchaudio

                waveform, sample_rate = torchaudio.load(str(source_path))
                audio = waveform.detach().cpu().numpy()
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=0)
            except Exception as fallback_exc:
                raise TTSGenerationError(f"Reference audio could not be decoded: {fallback_exc}") from fallback_exc

        audio_array = np.asarray(audio, dtype=np.float32)
        if audio_array.ndim > 1:
            audio_array = np.mean(audio_array, axis=-1)

        with NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            sf.write(temp_file.name, audio_array, sample_rate, subtype="PCM_16")
            return temp_file.name


_service: QwenTTSService | None = None


def get_tts_service() -> QwenTTSService:
    global _service
    if _service is None:
        _service = QwenTTSService()
    return _service
