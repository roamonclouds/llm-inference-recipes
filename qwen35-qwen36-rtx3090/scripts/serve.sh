#!/usr/bin/env bash
# Unified production serving manager for Qwen3.5 & Qwen3.6 (35B-A3B MoE / 27B / 9B) on RTX 3090 (SM86).
# Automatically detects FP8 vs AWQ vs BF16 from config.json and enables lossless `--mamba-ssm-cache-dtype float16`.
#
# Usage:
#   ./scripts/serve.sh start
#   ./scripts/serve.sh status
#   ./scripts/serve.sh logs
#   ./scripts/serve.sh stop
set -euo pipefail

ACTION="${1:-status}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${RECIPE_DIR}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${RECIPE_DIR}/.env"
fi

MODEL_PATH="${MODEL_PATH:-${HOME}/models/Qwen3.5-35B-A3B-FP8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen35-36}"
VLLM_BIN="${VLLM_BIN:-vllm}"
RUNTIME_ENV_SCRIPT="${RUNTIME_ENV_SCRIPT:-}"
TP_SIZE="${TP_SIZE:-2}"
GPU_SPEC="${GPU_SPEC:-auto}"
QUANTIZATION="${QUANTIZATION:-auto}"
DTYPE="${DTYPE:-auto}"
CONTEXT_TIER="${CONTEXT_TIER:-32k}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-float16}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
DEFAULT_ENABLE_THINKING="${DEFAULT_ENABLE_THINKING:-false}"
PRESERVE_THINKING="${PRESERVE_THINKING:-0}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"
INTERCONNECT="${INTERCONNECT:-pcie}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.94}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"
HOST="${HOST:-127.0.0.1}"
ROUTER_PORT="${ROUTER_PORT:-8000}"
REPLICA_BASE_PORT="${REPLICA_BASE_PORT:-8001}"

STATE_DIR="${RECIPE_DIR}/runtime_state"
LOG_DIR="${RECIPE_DIR}/logs"
mkdir -p "${STATE_DIR}" "${LOG_DIR}"

if [[ -n "${RUNTIME_ENV_SCRIPT}" && -f "${RUNTIME_ENV_SCRIPT}" ]]; then
  # shellcheck disable=SC1090
  source "${RUNTIME_ENV_SCRIPT}"
fi

configure_cuda_and_flashinfer() {
  local vllm_exe venv_bin py_bin
  vllm_exe="$(command -v "${VLLM_BIN}" 2>/dev/null || echo "${VLLM_BIN}")"
  venv_bin="$(cd "$(dirname "${vllm_exe}")" 2>/dev/null && pwd || true)"
  if [[ -n "${venv_bin}" && -d "${venv_bin}" ]]; then
    export PATH="${venv_bin}:${PATH}"
  fi
  if [[ -n "${venv_bin}" && -x "${venv_bin}/python" ]]; then
    py_bin="${venv_bin}/python"
  else
    py_bin="$(command -v python3 || command -v python)"
  fi

  eval "$("${py_bin}" - <<'PY'
import glob
import importlib.util
import os
import re
import shlex
import shutil
import site
import subprocess

has_fi = importlib.util.find_spec("flashinfer") is not None
has_cubin = importlib.util.find_spec("flashinfer_cubin") is not None
has_jit_cache = importlib.util.find_spec("flashinfer_jit_cache") is not None

def nvcc_major(nvcc_bin: str | None) -> int:
    if not nvcc_bin or not os.path.isfile(nvcc_bin) or not os.access(nvcc_bin, os.X_OK):
        return 0
    try:
        out = subprocess.check_output([nvcc_bin, "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
        m = re.search(r"release (\d+)\.(\d+)", out)
        return int(m.group(1)) if m else 0
    except Exception:
        return 0

cur_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
if cur_home:
    cur_nvcc = os.path.join(cur_home, "bin", "nvcc")
else:
    cur_nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"

cur_maj = nvcc_major(cur_nvcc)
sp_dirs = [p for p in site.getsitepackages() if os.path.isdir(p)]

# Auto-discover modern CUDA >= 12 toolkit (preferring pip-installed venv toolkit over legacy /usr/bin/nvcc)
if cur_maj < 12:
    candidates = []
    for sp in sp_dirs:
        candidates.extend(sorted(glob.glob(os.path.join(sp, "nvidia", "cu*", "bin", "nvcc")), reverse=True))
        candidates.append(os.path.join(sp, "nvidia", "cuda_nvcc", "bin", "nvcc"))
    candidates.extend(sorted(glob.glob("/usr/local/cuda-1[2-9]*/bin/nvcc"), reverse=True))
    candidates.append("/usr/local/cuda/bin/nvcc")
    for cand in candidates:
        maj = nvcc_major(cand)
        if maj >= 12:
            new_home = os.path.dirname(os.path.dirname(cand))
            cur_nvcc = cand
            cur_maj = maj
            q_home = shlex.quote(new_home)
            print(f"export CUDA_HOME={q_home}")
            print(f'export PATH={shlex.quote(new_home + "/bin")}:$PATH')
            break

# Wire pip-bundled CUDA headers (curand, cublas, cuda_runtime) into CPATH if present
inc_dirs = []
for sp in sp_dirs:
    for inc in sorted(glob.glob(os.path.join(sp, "nvidia", "*", "include"))):
        if os.path.isdir(inc):
            inc_dirs.append(inc)
if inc_dirs:
    joined_inc = ":".join(inc_dirs)
    print(f'export CPATH={shlex.quote(joined_inc)}${{CPATH:+:$CPATH}}')

if has_fi:
    if has_jit_cache:
        # On Ampere/Ada (RTX 3090 SM86 / A100 SM80 / RTX 4090 SM89), all FlashInfer ops live in
        # flashinfer-jit-cache-sm80/sm89; setting VLLM_HAS_FLASHINFER_CUBIN=1 satisfies vLLM's
        # preflight check even on hosts without /usr/bin/nvcc or the 1.7 GB Hopper cubin wheel.
        if not has_cubin:
            print("export VLLM_HAS_FLASHINFER_CUBIN=1")
        print('echo "[env] FlashInfer precompiled AOT JIT cache ready (100% full speed, zero nvcc needed)."')
    elif cur_maj >= 12:
        print(f'echo "[env] FlashInfer JIT compiler ready (nvcc CUDA {cur_maj}.x at {cur_nvcc})."')
    else:
        print('echo "[warn] Legacy or missing system nvcc (< CUDA 12) and flashinfer-jit-cache is not installed!" >&2')
        print('echo "[warn] Run: bash ./scripts/install_kernels.sh  (enables full-speed precompiled FlashInfer kernels)." >&2')
        if "VLLM_USE_FLASHINFER_SAMPLER" not in os.environ:
            print('echo "[warn] Auto-setting VLLM_USE_FLASHINFER_SAMPLER=0 for this run to prevent nvcc JIT crash." >&2')
            print("export VLLM_USE_FLASHINFER_SAMPLER=0")
PY
)"
}

stop_all() {
  local stopped=0
  shopt -s nullglob
  for pgf in "${STATE_DIR}"/*.pgid; do
    local name pgid
    name="$(basename "${pgf}" .pgid)"
    pgid="$(cat "${pgf}")"
    if [[ -n "${pgid}" ]] && kill -0 -- "-${pgid}" 2>/dev/null; then
      echo "[stop] Sending SIGTERM to ${name} (process group -${pgid})..."
      kill -TERM -- "-${pgid}" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 -- "-${pgid}" 2>/dev/null || break
        sleep 1
      done
      if kill -0 -- "-${pgid}" 2>/dev/null; then
        echo "[stop] Escalating to SIGKILL for ${name} (-${pgid})..."
        kill -KILL -- "-${pgid}" 2>/dev/null || true
      fi
      stopped=$((stopped + 1))
    fi
    rm -f "${pgf}" "${STATE_DIR}/${name}.pid" "${STATE_DIR}/${name}.port"
  done
  rm -f "${STATE_DIR}/backends.json"
  echo "[stop] Clean shutdown complete (${stopped} process group(s) terminated)."
}

show_status() {
  echo "=== Qwen3.5 / Qwen3.6 RTX 3090 Serving Status ==="
  shopt -s nullglob
  local any=0
  for pf in "${STATE_DIR}"/*.pid; do
    any=1
    local name pid port alive="DEAD" health="UNREACHABLE"
    name="$(basename "${pf}" .pid)"
    pid="$(cat "${pf}")"
    port="$(cat "${STATE_DIR}/${name}.port" 2>/dev/null || echo "?")"
    if kill -0 "${pid}" 2>/dev/null; then
      alive="RUNNING"
      if curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        health="READY (http://127.0.0.1:${port})"
      else
        health="WARMING_UP (port ${port})"
      fi
    fi
    printf "  %-16s pid=%-8s state=%-9s endpoint=%s\n" "${name}" "${pid}" "${alive}" "${health}"
  done
  if [[ "${any}" -eq 0 ]]; then
    echo "  No active Qwen3.5/3.6 replicas or router managed in ${STATE_DIR}."
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- GPU Memory & Utilization ---"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
  fi
}

inspect_checkpoint() {
  python3 - "${MODEL_PATH}" <<'PY'
import json, sys
from pathlib import Path

mdir = Path(sys.argv[1])
cfg = json.loads((mdir / "config.json").read_text())
qcfg = cfg.get("quantization_config") or {}
qmethod = str(qcfg.get("quant_method") or "").strip().lower()

# Check if chat_template supports Qwen3.6 `preserve_thinking`
ct_text = ""
for fname in ("chat_template.jinja", "tokenizer_config.json"):
    fp = mdir / fname
    if fp.exists():
        ct_text += fp.read_text(errors="ignore")
has_pt = 1 if "preserve_thinking" in ct_text else 0

print(f'DETECTED_QUANT="{qmethod}"')
print(f'SUPPORTS_PRESERVE_THINKING="{has_pt}"')
PY
}

start_cluster() {
  if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "ERROR: Checkpoint not found at MODEL_PATH=${MODEL_PATH}" >&2
    echo "Run ./scripts/download_model.sh first or set MODEL_PATH in .env." >&2
    exit 1
  fi

  configure_cuda_and_flashinfer
  eval "$(inspect_checkpoint)"
  eval "$(python3 "${SCRIPT_DIR}/detect_topology.py" --gpus "${GPU_SPEC}" --tp "${TP_SIZE}" --format shell)"
  if [[ "${NUM_REPLICAS:-0}" -lt 1 ]]; then
    echo "ERROR: No free TP=${TP_SIZE} GPU group(s) found (GPU_SPEC=${GPU_SPEC}). Check nvidia-smi." >&2
    exit 1
  fi

  local eff_quant="${QUANTIZATION}"
  if [[ "${eff_quant}" == "auto" ]]; then
    eff_quant="${DETECTED_QUANT}"
  fi

  local eff_dtype="${DTYPE}"
  if [[ "${eff_dtype}" == "auto" ]]; then
    case "${eff_quant}" in
      fp8|awq|awq_marlin|gptq|gptq_marlin)
        # RTX 3090 (SM86) Marlin W8A16 (FP8) and AWQ kernels run fastest with FP16 (`half`) activations
        eff_dtype="half"
        ;;
      *)
        eff_dtype="bfloat16"
        ;;
    esac
  fi

  local is_4bit=0
  if [[ "${eff_quant}" == *awq* || "${eff_quant}" == *gptq* || "${eff_quant}" == "compressed-tensors" ]]; then
    is_4bit=1
  fi

  local max_len max_seqs max_batch compile_cfg
  case "${CONTEXT_TIER}" in
    32k|32K)
      max_len=32768
      if [[ "${is_4bit}" -eq 1 ]]; then
        max_seqs=128
        max_batch=8192
      else
        max_seqs=64
        max_batch=4096
      fi
      compile_cfg='{"prefill_cudagraph_capture_token_sizes":[128,256,512,1024,2048],"decode_cudagraph_capture_request_sizes":[1,4,8,16,32,64]}'
      ;;
    64k|64K)
      max_len=65536
      if [[ "${is_4bit}" -eq 1 ]]; then
        max_seqs=64
        max_batch=8192
        compile_cfg='{"prefill_cudagraph_capture_token_sizes":[128,256,512,1024,2048],"decode_cudagraph_capture_request_sizes":[1,4,8,16,32,64]}'
      else
        max_seqs=32
        max_batch=4096
        compile_cfg='{"prefill_cudagraph_capture_token_sizes":[128,256,512,1024,2048],"decode_cudagraph_capture_request_sizes":[1,4,8,16,32]}'
      fi
      ;;
    128k|128K)
      max_len=131072
      max_seqs=16
      max_batch=4096
      compile_cfg='{"prefill_cudagraph_capture_token_sizes":[128,256,512,1024,2048],"decode_cudagraph_capture_request_sizes":[1,4,8,16]}'
      ;;
    *)
      echo "ERROR: Unsupported CONTEXT_TIER=${CONTEXT_TIER} (expected 32k, 64k, or 128k)" >&2
      exit 1
      ;;
  esac

  # Build default chat_template_kwargs (with automatic safety guard against preserve_thinking + qwen3_xml conflict!)
  local ct_json
  if [[ "${PRESERVE_THINKING}" == "1" && "${SUPPORTS_PRESERVE_THINKING}" == "1" && -z "${TOOL_CALL_PARSER}" ]]; then
    ct_json="{\"enable_thinking\":${DEFAULT_ENABLE_THINKING},\"preserve_thinking\":true}"
  else
    if [[ "${PRESERVE_THINKING}" == "1" && -n "${TOOL_CALL_PARSER}" ]]; then
      echo "[warn] Auto-disabling preserve_thinking because TOOL_CALL_PARSER=${TOOL_CALL_PARSER} is active (prevents XML parse errors)."
    fi
    ct_json="{\"enable_thinking\":${DEFAULT_ENABLE_THINKING}}"
  fi

  if [[ -d "${MODEL_PATH}" ]]; then
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  fi
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export OMP_NUM_THREADS=1
  export TOKENIZERS_PARALLELISM=false
  export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
  export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
  export CACHE_BASE="${CACHE_BASE:-${RECIPE_DIR}/.cache}"
  export HF_HOME="${HF_HOME:-${CACHE_BASE}/hf-home}"
  export HF_MODULES_CACHE="${HF_MODULES_CACHE:-${CACHE_BASE}/hf-modules}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_BASE}/xdg-cache}"
  export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${CACHE_BASE}/vllm}"
  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${CACHE_BASE}/inductor}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_BASE}/triton}"
  mkdir -p "${HF_HOME}" "${HF_MODULES_CACHE}" "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

  local backends_list=()
  for ((i = 0; i < NUM_REPLICAS; i++)); do
    local gpus_var="PAIR_GPUS_${i}"
    local cpus_var="PAIR_CPUS_${i}"
    local nvl_var="PAIR_NVLINK_${i}"
    local gpus="${!gpus_var}"
    local cpus="${!cpus_var}"
    local has_nvl="${!nvl_var}"
    local port bind_host

    if [[ "${NUM_REPLICAS}" -eq 1 ]]; then
      port="${ROUTER_PORT}"
      bind_host="${HOST}"
    else
      port=$((REPLICA_BASE_PORT + i))
      bind_host="127.0.0.1"
    fi

    local use_nvlink=0
    if [[ "${INTERCONNECT}" == "nvlink" ]] || [[ "${INTERCONNECT}" == "auto" && "${has_nvl}" == "1" ]]; then
      use_nvlink=1
    fi

    local extra_args=()
    if [[ -n "${eff_quant}" && "${eff_quant}" != "none" ]]; then
      extra_args+=(--quantization "${eff_quant}")
    fi
    if [[ "${TP_SIZE}" -gt 1 && "${use_nvlink}" -eq 0 ]]; then
      extra_args+=(--disable-custom-all-reduce)
    fi
    if [[ "${LANGUAGE_MODEL_ONLY}" == "1" ]]; then
      extra_args+=(--language-model-only)
    fi
    if [[ -n "${MAMBA_SSM_CACHE_DTYPE}" && "${MAMBA_SSM_CACHE_DTYPE}" != "auto" ]]; then
      extra_args+=(--mamba-ssm-cache-dtype "${MAMBA_SSM_CACHE_DTYPE}")
    fi
    if [[ "${KV_CACHE_DTYPE}" != "auto" ]]; then
      extra_args+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
    fi
    if [[ -n "${TOOL_CALL_PARSER}" ]]; then
      extra_args+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
    fi

    local tag="replica_${i}"
    local logf="${LOG_DIR}/${tag}_port${port}.log"
    echo "[start] Launching ${tag} on GPUs=${gpus} (TP=${TP_SIZE}, quant=${eff_quant:-bf16}, dtype=${eff_dtype}, mamba=${MAMBA_SSM_CACHE_DTYPE}, seqs=${max_seqs}, port=${port})..."

    (
      export CUDA_VISIBLE_DEVICES="${gpus}"
      if [[ "${TP_SIZE}" -gt 1 ]]; then
        if [[ "${use_nvlink}" -eq 1 ]]; then
          export NCCL_P2P_LEVEL=NVL
        else
          export NCCL_P2P_DISABLE=1
          export NCCL_CUMEM_ENABLE=0
        fi
      fi
      setsid taskset -c "${cpus}" "${VLLM_BIN}" serve "${MODEL_PATH}" \
        --served-model-name "${SERVED_MODEL_NAME}" \
        --host "${bind_host}" --port "${port}" \
        --tensor-parallel-size "${TP_SIZE}" \
        --dtype "${eff_dtype}" \
        --max-model-len "${max_len}" \
        --max-num-seqs "${max_seqs}" \
        --max-num-batched-tokens "${max_batch}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
        --enable-prefix-caching \
        --reasoning-parser qwen3 \
        --default-chat-template-kwargs "${ct_json}" \
        --compilation-config "${compile_cfg}" \
        --trust-remote-code \
        "${extra_args[@]}" \
        > "${logf}" 2>&1 < /dev/null &
      local pid=$!
      echo "${pid}" > "${STATE_DIR}/${tag}.pid"
      echo "${pid}" > "${STATE_DIR}/${tag}.pgid"
      echo "${port}" > "${STATE_DIR}/${tag}.port"
    )
    backends_list+=("\"http://127.0.0.1:${port}\"")
    sleep 2
  done

  if [[ "${NUM_REPLICAS}" -gt 1 ]]; then
    local joined
    joined="$(IFS=,; echo "${backends_list[*]}")"
    printf '{"backends":[%s]}\n' "${joined}" > "${STATE_DIR}/backends.json"
    local rlog="${LOG_DIR}/dp_router_port${ROUTER_PORT}.log"
    echo "[start] Launching Prefix-Cache-Aware DP Router on http://${HOST}:${ROUTER_PORT} -> ${NUM_REPLICAS} replicas..."
    setsid python3 -u "${RECIPE_DIR}/proxy/dp_router.py" \
      --host "${HOST}" \
      --port "${ROUTER_PORT}" \
      --config "${STATE_DIR}/backends.json" \
      > "${rlog}" 2>&1 < /dev/null &
    local rpid=$!
    echo "${rpid}" > "${STATE_DIR}/dp_router.pid"
    echo "${rpid}" > "${STATE_DIR}/dp_router.pgid"
    echo "${ROUTER_PORT}" > "${STATE_DIR}/dp_router.port"
  fi

  echo "[start] Cluster launched! Logs in ${LOG_DIR}/. Check readiness (~1-2 min) with: ./scripts/serve.sh status"
}

case "${ACTION}" in
  start)
    start_cluster
    ;;
  stop)
    stop_all
    ;;
  restart)
    stop_all
    sleep 2
    start_cluster
    ;;
  status)
    show_status
    ;;
  logs)
    tail -n 40 "${LOG_DIR}"/*.log
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs}" >&2
    exit 1
    ;;
esac
