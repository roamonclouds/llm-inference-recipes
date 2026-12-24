#!/usr/bin/env bash
# Download the validated Qwen4-35B-A3B-W4A16-FP8PLE checkpoint (~45.7 GB) from HuggingFace.
# Supports custom MODEL_PATH and optional HF_ENDPOINT mirror (e.g. https://hf-mirror.com).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${RECIPE_DIR}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${RECIPE_DIR}/.env"
fi

HF_REPO="${1:-Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE}"
TARGET_DIR="${2:-${MODEL_PATH:-${HOME}/models/Qwen4-35B-A3B-W4A16-FP8PLE}}"

echo "[download] Repository : ${HF_REPO}"
echo "[download] Target dir : ${TARGET_DIR}"
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "[download] HF mirror  : ${HF_ENDPOINT}"
fi

mkdir -p "${TARGET_DIR}"

if command -v hf >/dev/null 2>&1; then
  hf download "${HF_REPO}" --local-dir "${TARGET_DIR}"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "${HF_REPO}" --local-dir "${TARGET_DIR}"
else
  python3 - "${HF_REPO}" "${TARGET_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
path = snapshot_download(repo_id=repo_id, local_dir=local_dir)
print(f"Downloaded successfully to: {path}")
PY
fi

echo "[download] Verifying required checkpoint metadata..."
test -f "${TARGET_DIR}/config.json" || { echo "ERROR: config.json missing in ${TARGET_DIR}" >&2; exit 1; }
test -f "${TARGET_DIR}/model.safetensors.index.json" || { echo "ERROR: model.safetensors.index.json missing" >&2; exit 1; }
echo "[download] Ready: ${TARGET_DIR}"
