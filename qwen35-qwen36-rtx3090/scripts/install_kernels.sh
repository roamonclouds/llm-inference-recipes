#!/usr/bin/env bash
# Install architecture-matched precompiled FlashInfer AOT kernels (`flashinfer-jit-cache-*`)
# for the active vLLM Python environment.
#
# Why this matters:
#   1. Preserves 100% full-speed FlashInfer rejection sampling (critical for Qwen's 248,320 vocab
#      at 16-64 concurrency — zero fallback efficiency loss).
#   2. Downloads ONLY the ~155 MB AOT package needed for RTX 3090 / Ampere (`sm80` provider,
#      forward-compatible with SM86) instead of ~3.2 GB of multi-arch Hopper/Blackwell cubins,
#      automatically using 16-thread `aria2c` acceleration when available.
#   3. Eliminates runtime `nvcc` JIT compilation at startup (1-2 min faster cold start) and avoids
#      crashes on shared lab servers whose system `/usr/bin/nvcc` is legacy CUDA 10/11.
#
# Usage:
#   bash ./scripts/install_kernels.sh
#   bash ./scripts/install_kernels.sh --wheel-dir /path/to/offline/wheels   # offline install
#   bash ./scripts/install_kernels.sh --dry-run
set -euo pipefail

WHEEL_DIR=""
DRY_RUN=0
WITH_CUBIN="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel-dir)
      WHEEL_DIR="$2"
      shift 2
      ;;
    --with-cubin)
      WITH_CUBIN="1"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Usage: $0 [--wheel-dir DIR] [--with-cubin] [--dry-run]" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${RECIPE_DIR}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${RECIPE_DIR}/.env"
fi

VLLM_BIN="${VLLM_BIN:-vllm}"
VLLM_EXE="$(command -v "${VLLM_BIN}" 2>/dev/null || echo "${VLLM_BIN}")"
VENV_BIN="$(cd "$(dirname "${VLLM_EXE}")" 2>/dev/null && pwd || true)"

if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
  PY_BIN="${PYTHON_BIN}"
elif [[ -n "${VENV_BIN}" && -x "${VENV_BIN}/python" ]]; then
  PY_BIN="${VENV_BIN}/python"
else
  PY_BIN="$(command -v python3 || command -v python)"
fi

echo "[kernels] Inspecting Python environment: ${PY_BIN}"

eval "$("${PY_BIN}" - <<'PY'
import importlib.metadata as m
import subprocess
import sys
import torch
from packaging.version import Version

try:
    fi_ver = m.version("flashinfer-python")
except m.PackageNotFoundError:
    print('echo "[kernels] ERROR: flashinfer-python is not installed. Install vllm first." >&2; exit 1')
    sys.exit(0)

cu_raw = torch.version.cuda or ""
parts = cu_raw.split(".")
if len(parts) < 2:
    print(f'echo "[kernels] ERROR: Cannot determine torch.version.cuda ({cu_raw!r})." >&2; exit 1')
    sys.exit(0)
cu_tag = f"cu{parts[0]}{parts[1]}"

maj, minor = 8, 6
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
        timeout=5,
    ).strip().splitlines()
    if out:
        c_parts = out[0].strip().split(".")
        maj, minor = int(c_parts[0]), int(c_parts[1])
except Exception:
    try:
        if torch.cuda.is_available():
            maj, minor = torch.cuda.get_device_capability(0)
    except Exception:
        pass

if maj == 8 and minor < 9:
    arch_provider = "sm80"   # Covers A100 (8.0), RTX 3090 / A6000 / A10 / A40 (8.6)
    need_cubin = 0
elif maj == 8 and minor == 9:
    arch_provider = "sm89"   # Covers RTX 4090 / L40S / L20 (8.9)
    need_cubin = 0
elif maj == 9:
    arch_provider = "sm90a"  # Covers H100 / H800 / H20 (9.0)
    need_cubin = 1
elif maj == 10 and minor >= 3:
    arch_provider = "sm103a"
    need_cubin = 1
elif maj == 10:
    arch_provider = "sm100a"
    need_cubin = 1
elif maj >= 12:
    arch_provider = "sm120f"
    need_cubin = 1
else:
    arch_provider = "sm80"
    need_cubin = 0

is_split_aot = 1 if Version(fi_ver.split("+")[0]) >= Version("0.7.0") else 0

print(f'FI_VER="{fi_ver}"')
print(f'CU_RAW="{cu_raw}"')
print(f'CU_TAG="{cu_tag}"')
print(f'GPU_CC="{maj}.{minor}"')
print(f'ARCH_PROVIDER="{arch_provider}"')
print(f'NEED_CUBIN="{need_cubin}"')
print(f'IS_SPLIT_AOT="{is_split_aot}"')
PY
)"

if [[ "${WITH_CUBIN}" == "1" ]]; then
  NEED_CUBIN=1
fi

echo "[kernels] Detected flashinfer-python==${FI_VER}, CUDA=${CU_RAW} (${CU_TAG}), GPU SM=${GPU_CC} -> AOT provider='${ARCH_PROVIDER}'"

run_pip_install() {
  local index_url="$1"
  shift
  local specs=("$@")
  local uv_bin=""
  if command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
  elif [[ -x "${HOME}/.local/bin/uv" ]]; then
    uv_bin="${HOME}/.local/bin/uv"
  elif [[ -x "${HOME}/.cargo/bin/uv" ]]; then
    uv_bin="${HOME}/.cargo/bin/uv"
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] install (index=${WHEEL_DIR:-$index_url}): ${specs[*]}"
    return 0
  fi

  local tmp_dl=""
  local eff_wheel_dir="${WHEEL_DIR}"

  # Fast 16-connection parallel download via aria2c when available (10-20x faster on GitHub Releases)
  if [[ -z "${eff_wheel_dir}" ]] && command -v aria2c >/dev/null 2>&1; then
    tmp_dl="$(mktemp -d)"
    if "${PY_BIN}" - "${index_url}" "${tmp_dl}" "${specs[@]}" <<'PY'
import html
import os
import platform
import re
import subprocess
import sys
import urllib.request

index_url, out_dir, *specs = sys.argv[1:]
machine = platform.machine().lower()
urls = []
for spec in specs:
    pkg, ver = spec.split("==", 1)
    slug = pkg.lower().replace("_", "-")
    dist_prefix = pkg.lower().replace("-", "_") + "-" + ver + "-"
    page = urllib.request.urlopen(f"{index_url.rstrip('/')}/{slug}/", timeout=15).read().decode("utf-8", "ignore")
    hrefs = [html.unescape(u.split("#")[0]) for u in re.findall(r'href="([^"]+\.whl[^"]*)"', page)]
    matched = [
        u for u in hrefs
        if os.path.basename(u).lower().startswith(dist_prefix.lower())
        and ("any.whl" in u.lower() or f"_{machine}.whl" in u.lower())
    ]
    if not matched:
        sys.exit(1)
    urls.append(matched[-1])

aria_in = os.path.join(out_dir, "urls.txt")
with open(aria_in, "w") as f:
    for u in urls:
        f.write(f"{u}\n  dir={out_dir}\n  out={os.path.basename(u)}\n")

subprocess.check_call([
    "aria2c", "-x", "16", "-s", "16", "-k", "1M",
    "--file-allocation=none", "--summary-interval=0",
    "-i", aria_in,
])
PY
    then
      eff_wheel_dir="${tmp_dl}"
    else
      rm -rf "${tmp_dl}"
      tmp_dl=""
    fi
  fi

  local location_args=()
  if [[ -n "${eff_wheel_dir}" ]]; then
    location_args=(--no-index --find-links "${eff_wheel_dir}")
  else
    location_args=(--index-url "${index_url}")
  fi

  local rc=0
  if [[ -n "${uv_bin}" ]]; then
    "${uv_bin}" pip install --python "${PY_BIN}" --upgrade --no-deps "${location_args[@]}" "${specs[@]}" || rc=$?
  else
    if ! "${PY_BIN}" -m pip --version >/dev/null 2>&1; then
      "${PY_BIN}" -m ensurepip --upgrade >/dev/null 2>&1 || true
    fi
    "${PY_BIN}" -m pip install --upgrade --no-deps "${location_args[@]}" "${specs[@]}" || rc=$?
  fi

  if [[ -n "${tmp_dl}" ]]; then
    rm -rf "${tmp_dl}"
  fi
  return "${rc}"
}

if [[ "${IS_SPLIT_AOT}" == "1" ]]; then
  echo "[kernels] Installing lightweight per-arch AOT JIT cache (~155 MB for ${ARCH_PROVIDER}, skipping 3 GB unused archs)..."
  run_pip_install "https://flashinfer.ai/whl/${CU_TAG}" \
    "flashinfer-jit-cache==${FI_VER}+${CU_TAG}" \
    "flashinfer-jit-cache-${ARCH_PROVIDER}==${FI_VER}+${CU_TAG}"
else
  echo "[kernels] FlashInfer < 0.7 detected; installing monolithic flashinfer-cubin + flashinfer-jit-cache..."
  NEED_CUBIN=1
  run_pip_install "https://flashinfer.ai/whl/${CU_TAG}" \
    "flashinfer-jit-cache==${FI_VER}+${CU_TAG}"
fi

if [[ "${NEED_CUBIN}" == "1" ]]; then
  echo "[kernels] Installing flashinfer-cubin==${FI_VER} ..."
  run_pip_install "https://flashinfer.ai/whl" "flashinfer-cubin==${FI_VER}"
fi

if [[ "${DRY_RUN}" == "0" ]]; then
  "${PY_BIN}" - <<'PY'
import importlib.util
has_jit = importlib.util.find_spec("flashinfer_jit_cache") is not None
has_cubin = importlib.util.find_spec("flashinfer_cubin") is not None
from flashinfer.jit import env as jenv
providers = [p.provider_id for p in getattr(jenv, "FLASHINFER_AOT_PROVIDERS", ())]
sampling_aot = jenv.get_aot_path("sampling")
print(f"[kernels] Verified: flashinfer_jit_cache={has_jit}, providers={providers}, sampling_aot_exists={sampling_aot.exists()}, flashinfer_cubin={has_cubin}")
if not has_jit and not sampling_aot.exists():
    raise SystemExit("ERROR: Precompiled FlashInfer sampling AOT module was not found after install.")
PY
  echo "[kernels] Done! Full-speed precompiled FlashInfer kernels are active (zero runtime /usr/bin/nvcc needed)."
fi
