# 旧驱动（CUDA 12.8 / Driver 550–575）RTX 3090 源码编译兜底说明

> **绝大多数机器无需看本目录！**
> 如果你的服务器显卡驱动 `>= 580`（支持 CUDA 13.0），直接用 `uv pip install "vllm>=0.35.0"` 或官方 Docker 镜像 `vllm/vllm-openai:qwen4` 即可直接启动，无需编译源码。

### 什么时候需要用本目录？
在高校/实验室共享的 `RTX 3090` 服务器上，经常没有 `root` 权限升级宿主机 NVIDIA 驱动（例如停留在 `Driver 570.x` / `CUDA 12.8`），导致预编译的 CUDA 13.0 wheel 或新版容器无法初始化显卡。

此时可使用本目录附带的 `SM86` 源码补丁一键编译原生 `FA2 + Marlin` 运行时（自动跳过 3090 用不到的 Hopper `FA3 / DeepGEMM` 算子）：

```bash
CUDA_HOME=/usr/local/cuda MAX_JOBS=16 bash build_sm86_vllm.sh
```

编译完成后，按终端提示在上一级 `.env` 中填入生成的 `VLLM_BIN` 和 `RUNTIME_ENV_SCRIPT` 即可正常执行 `./scripts/serve.sh start`。
