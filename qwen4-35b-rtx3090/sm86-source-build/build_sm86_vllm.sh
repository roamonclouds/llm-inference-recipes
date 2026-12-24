#!/usr/bin/env bash
# Fallback SM86 (RTX 3090) vLLM source build script for servers on older NVIDIA drivers
# (e.g., Driver 550-575 / CUDA 12.8-12.9) where prebuilt CUDA 13.0 PyPI wheels / Docker cannot run.
#
# Normal users on Driver >= 580 do NOT need this script — simply install `vllm>=0.35.0` or use `vllm/vllm-openai:qwen4`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${SCRIPT_DIR}/patches/qwen4_sm86.patch"

INSTALL_ROOT="${INSTALL_ROOT:-${HOME}/qwen4-vllm-sm86}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
MAX_JOBS="${MAX_JOBS:-16}"
VLLM_COMMIT="0f181375356112751d740953617772f1bccf874c"

echo "=== Building Qwen4-capable SM86 (RTX 3090) vLLM from source ==="
echo "  INSTALL_ROOT : ${INSTALL_ROOT}"
echo "  CUDA_HOME    : ${CUDA_HOME}"
echo "  PYTHON_BIN   : ${PYTHON_BIN}"
echo "  MAX_JOBS     : ${MAX_JOBS}"

mkdir -p "${INSTALL_ROOT}"
cd "${INSTALL_ROOT}"

if [[ ! -d "${INSTALL_ROOT}/venv" ]]; then
  "${PYTHON_BIN}" -m venv "${INSTALL_ROOT}/venv"
fi
# shellcheck disable=SC1091
source "${INSTALL_ROOT}/venv/bin/activate"
pip install -U pip setuptools wheel ninja cmake packaging
pip install --index-url https://download.pytorch.org/whl/cu129 "torch==2.13.0+cu129" || pip install "torch>=2.6.0"

if [[ ! -d "${INSTALL_ROOT}/vllm-src" ]]; then
  git clone https://github.com/vllm-project/vllm.git "${INSTALL_ROOT}/vllm-src"
  cd "${INSTALL_ROOT}/vllm-src"
  git checkout "${VLLM_COMMIT}"
  git apply "${PATCH_FILE}"
else
  cd "${INSTALL_ROOT}/vllm-src"
fi

python use_existing_torch.py
pip install -r requirements/build.txt
pip install -r requirements/common.txt "compressed-tensors>=0.20.0"

export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export TORCH_CUDA_ARCH_LIST="8.6"
export VLLM_TARGET_DEVICE="cuda"
export MAX_JOBS="${MAX_JOBS}"
export NVCC_THREADS=1
export VLLM_USE_PRECOMPILED=0

pip install --no-build-isolation -e .

cat > "${INSTALL_ROOT}/runtime_env.sh" <<EOF
#!/usr/bin/env bash
export PATH="${INSTALL_ROOT}/venv/bin:${CUDA_HOME}/bin:\${PATH}"
export CUDA_HOME="${CUDA_HOME}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
export VLLM_USE_RUST_FRONTEND=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_P2P_DISABLE=1
export NCCL_CUMEM_ENABLE=0
EOF

echo "=== Build Complete! ==="
echo "Set in qwen4-35b-rtx3090/.env:"
echo "  VLLM_BIN=\"${INSTALL_ROOT}/venv/bin/vllm\""
echo "  RUNTIME_ENV_SCRIPT=\"${INSTALL_ROOT}/runtime_env.sh\""
