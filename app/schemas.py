from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model: str
    mode: str
    device: str
    model_loaded: bool
    output_dir: str


class AudioItem(BaseModel):
    speaker: str | None = None
    sample_rate: int
    output_path: str
    audio_url: str | None = None
    audio_base64: str | None = None
    audio_mime: str = "audio/wav"


class GenerateResponse(BaseModel):
    text: str
    language: str
    mode: str
    prompt: str = Field(default="")
    speaker: str | None = None
    pipeline: str | None = None
    segment_count: int | None = None
    reference_text: str | None = None
    sample_rate: int
    output_path: str
    audio_url: str
    audio_base64: str | None = None
    audio_mime: str = "audio/wav"
    items: list[AudioItem] = Field(default_factory=list)
