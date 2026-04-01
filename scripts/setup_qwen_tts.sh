#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install "torch==2.9.0" "torchaudio==2.9.0" --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r "${ROOT_DIR}/requirements.txt"
python -m pip install -e "${ROOT_DIR}/vendor/Qwen3-TTS"

cat <<EOF

Setup complete.
Activate with:
  source ${VENV_DIR}/bin/activate

Start the web app with:
  ${ROOT_DIR}/scripts/run_qwen_web.sh
EOF
