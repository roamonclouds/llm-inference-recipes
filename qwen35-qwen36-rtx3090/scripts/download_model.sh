#!/usr/bin/env bash
# Download any Qwen3.5 or Qwen3.6 checkpoint from HuggingFace (supports HF_ENDPOINT mirror).
# Usage examples:
#   bash ./scripts/download_model.sh                                          # Default: Qwen/Qwen3.5-35B-A3B-FP8
#   bash ./scripts/download_model.sh Qwen/Qwen3.6-35B-A3B-FP8 ~/models/Qwen3.6-35B-A3B-FP8
#   bash ./scripts/download_model.sh Qwen/Qwen3.5-27B-FP8     ~/models/Qwen3.5-27B-FP8
#   bash ./scripts/download_model.sh Qwen/Qwen3.6-27B-FP8     ~/models/Qwen3.6-27B-FP8
#   bash ./scripts/download_model.sh Qwen/Qwen3.5-9B          ~/models/Qwen3.5-9B
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${RECIPE_DIR}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${RECIPE_DIR}/.env"
fi

HF_REPO="${1:-Qwen/Qwen3.5-35B-A3B-FP8}"
DEFAULT_NAME="$(basename "${HF_REPO}")"
TARGET_DIR="${2:-${MODEL_PATH:-${HOME}/models/${DEFAULT_NAME}}}"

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

test -f "${TARGET_DIR}/config.json" || { echo "ERROR: config.json missing in ${TARGET_DIR}" >&2; exit 1; }
echo "[download] Ready: ${TARGET_DIR}"
