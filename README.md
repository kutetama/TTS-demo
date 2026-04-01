# Qwen3-TTS on DGX Spark

DGX Spark에서 [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 기반 음성 생성 서버를 띄우고,
외부 브라우저에서 바로 테스트할 수 있게 만든 웹 데모 프로젝트입니다.

기본값은 `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` 모델이며, 웹 UI에서 `VoiceDesign`, `CustomVoice`, `VoiceClone` 모드를 전환할 수 있습니다.

## What This Project Includes

- Qwen3-TTS 소스: `vendor/Qwen3-TTS`
- 외부 접근용 FastAPI 웹앱
- 브라우저 테스트 페이지
- DGX Spark용 설치 스크립트
- 생성 오디오 저장 경로: `output/`

## Environment Notes

- 현재 머신 확인값
  - OS/Arch: `Linux aarch64`
  - Python: `3.12.3`
  - GPU: `NVIDIA GB10`
  - IP 예시: `10.50.1.148`
- Qwen3-TTS 공식 README는 `qwen-tts-demo ... --ip 0.0.0.0 --port 8000` 방식의 웹 실행을 안내합니다.
- PyTorch는 공식 릴리스에서 Linux `aarch64`와 CUDA 13 계열 휠을 지원합니다.
  - 참고: PyTorch 2.9 릴리스 블로그
  - 참고: PyTorch previous versions page

## Quick Start

```bash
cd /home/minds/TTS
chmod +x scripts/setup_qwen_tts.sh scripts/run_qwen_web.sh
./scripts/setup_qwen_tts.sh
./scripts/run_qwen_web.sh
```

기본 접속 주소:

```text
http://127.0.0.1:8090
```

동일 네트워크의 외부 기기에서는:

```text
http://10.50.1.148:8090
```

## Tailscale Access

Tailnet 내부 전용 HTTPS 경로:

```text
https://promaxgb10-5bff.taild32e7f.ts.net:8443
```

현재 설정은 기존 `443` Funnel 공개 경로와 분리되어 있고, TTS는 `8443`에서 Tailnet 내부 사용자만 접근할 수 있습니다.

설정 확인:

```bash
tailscale serve status
```

해제:

```bash
tailscale serve --https=8443 off
```

## Configuration

환경 변수로 모델/포트를 바꿀 수 있습니다.

```bash
export QWEN_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
export QWEN_TTS_MODE=custom_voice
export QWEN_TTS_PORT=8000
./scripts/run_qwen_web.sh
```

주요 환경 변수:

- `QWEN_TTS_MODEL`
- `QWEN_TTS_MODE`
- `QWEN_TTS_DEVICE`
- `QWEN_TTS_DTYPE`
- `QWEN_TTS_PORT`
- `QWEN_TTS_FLASH_ATTN`

## API

- `GET /`
- `GET /health`
- `POST /api/generate`
- `GET /audio/<filename>`

## Project Structure

```text
TTS/
  app/
    config.py
    main.py
    schemas.py
    services/
      qwen_tts.py
    static/
      index.html
      styles.css
      app.js
  scripts/
    setup_qwen_tts.sh
    run_qwen_web.sh
  vendor/
    Qwen3-TTS/
  output/
```

## Notes

- 첫 요청은 모델 다운로드와 로딩 때문에 오래 걸릴 수 있습니다.
- `voice_clone` 모드는 레퍼런스 오디오와 해당 스크립트 텍스트가 모두 필요합니다.
- ARM64 환경이라 `FlashAttention`은 기본적으로 꺼두었습니다. 검증 후 `QWEN_TTS_FLASH_ATTN=1`로 켤 수 있습니다.
