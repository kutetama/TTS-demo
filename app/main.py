from __future__ import annotations

import base64
from pathlib import Path

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import (
    APP_BASE_PATH,
    APP_TITLE,
    APP_VERSION,
    ASSET_VERSION,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    OUTPUT_DIR,
    STATIC_DIR,
    VOICECLONE_SAMPLE_AUDIO,
)
from app.schemas import GenerateResponse, HealthResponse
from app.services.qwen_tts import QwenTTSService, TTSGenerationError, get_tts_service
from app.services.voxcpm import VoxCPMGenerationError


templates = Jinja2Templates(directory=str(STATIC_DIR))
api_router = APIRouter()

app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description="External-facing web demo for Qwen3-TTS running on DGX Spark.",
)


def _normalize_base_path(path: str) -> str:
    value = (path or "").strip()
    if not value:
        return ""
    value = "/" + value.strip("/")
    return "" if value == "/" else value


BASE_PATH = _normalize_base_path(APP_BASE_PATH)


def _describe_exception(exc: Exception) -> str:
    message = str(exc).strip()
    if message:
        return message
    return exc.__class__.__name__


def _render_index(request: Request, base_path: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "title": "TTS Demo",
            "base_path": base_path,
            "asset_version": ASSET_VERSION,
        },
    )


def _encode_audio_base64(file_path: Path) -> str:
    return base64.b64encode(file_path.read_bytes()).decode("ascii")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

if BASE_PATH:
    app.mount(f"{BASE_PATH}/static", StaticFiles(directory=STATIC_DIR), name="prefixed-static")


@app.get("/", include_in_schema=False, response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return _render_index(request, "")


if BASE_PATH:
    @app.get(BASE_PATH, include_in_schema=False, response_class=HTMLResponse)
    @app.get(f"{BASE_PATH}/", include_in_schema=False, response_class=HTMLResponse)
    async def index_prefixed(request: Request) -> HTMLResponse:
        return _render_index(request, BASE_PATH)


@api_router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    service = get_tts_service()
    return HealthResponse(
        status="ok",
        model=service.model_name,
        mode=service.mode,
        device=service.device,
        model_loaded=service.is_loaded,
        output_dir=str(OUTPUT_DIR),
    )


@app.get("/audio/{filename}", name="audio")
async def audio_file(filename: str) -> FileResponse:
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(file_path, media_type="audio/wav", filename=file_path.name)


@app.get("/sample-audio/voiceclone-demo", name="voiceclone-sample-audio")
async def voiceclone_sample_audio() -> FileResponse:
    if not VOICECLONE_SAMPLE_AUDIO.exists():
        raise HTTPException(status_code=404, detail="Sample audio file not found.")
    return FileResponse(VOICECLONE_SAMPLE_AUDIO, media_type="audio/mpeg", filename=VOICECLONE_SAMPLE_AUDIO.name)


if BASE_PATH:
    @app.get(f"{BASE_PATH}/audio/{{filename}}", name="prefixed-audio")
    async def prefixed_audio_file(filename: str) -> FileResponse:
        file_path = OUTPUT_DIR / filename
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found.")
        return FileResponse(file_path, media_type="audio/wav", filename=file_path.name)

    @app.get(f"{BASE_PATH}/sample-audio/voiceclone-demo", name="prefixed-voiceclone-sample-audio")
    async def prefixed_voiceclone_sample_audio() -> FileResponse:
        if not VOICECLONE_SAMPLE_AUDIO.exists():
            raise HTTPException(status_code=404, detail="Sample audio file not found.")
        return FileResponse(VOICECLONE_SAMPLE_AUDIO, media_type="audio/mpeg", filename=VOICECLONE_SAMPLE_AUDIO.name)


@api_router.post("/api/generate", response_model=GenerateResponse)
async def generate(
    request: Request,
    text: str = Form(...),
    language: str = Form("Korean"),
    prompt: str = Form(""),
    mode: str = Form("voice_design"),
    speaker: str = Form("Chelsie"),
    temperature: float = Form(DEFAULT_TEMPERATURE),
    top_p: float = Form(DEFAULT_TOP_P),
    top_k: int = Form(DEFAULT_TOP_K),
    repetition_penalty: float = Form(DEFAULT_REPETITION_PENALTY),
    max_new_tokens: int = Form(DEFAULT_MAX_NEW_TOKENS),
    ref_audio: UploadFile | None = File(default=None),
    ref_audio_preset: str = Form(""),
    ref_text: str = Form(""),
    use_voiceclone_long_form: bool = Form(False),
    voice_design_reference_text: str = Form(""),
) -> GenerateResponse:
    service = get_tts_service()
    try:
        result = await service.generate(
            text=text,
            language=language,
            prompt=prompt,
            mode=mode,
            speaker=speaker,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens,
            ref_audio=ref_audio,
            ref_audio_preset=ref_audio_preset,
            ref_text=ref_text,
            use_voiceclone_long_form=use_voiceclone_long_form,
            voice_design_reference_text=voice_design_reference_text,
        )
    except (TTSGenerationError, VoxCPMGenerationError) as exc:
        raise HTTPException(status_code=400, detail=_describe_exception(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {_describe_exception(exc)}") from exc

    audio_path = Path(result["output_path"])
    audio_route = "prefixed-audio" if BASE_PATH and request.url.path.startswith(f"{BASE_PATH}/") else "audio"
    result["audio_url"] = str(request.url_for(audio_route, filename=audio_path.name))
    result["audio_base64"] = _encode_audio_base64(audio_path)
    result["audio_mime"] = "audio/wav"
    if result.get("items"):
        for item in result["items"]:
            item_path = Path(str(item["output_path"]))
            item["audio_url"] = str(request.url_for(audio_route, filename=item_path.name))
            item["audio_base64"] = _encode_audio_base64(item_path)
            item["audio_mime"] = "audio/wav"
    return GenerateResponse(**result)


app.include_router(api_router)
if BASE_PATH:
    app.include_router(api_router, prefix=BASE_PATH)
