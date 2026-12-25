# RTX 3090 (24 GB) 部署 Qwen4-35B-A3B 开箱即用指南

本目录提供我们在多卡 **RTX 3090（24 GB, SM86）** 上经过上千次真实 Agent / 代码任务压测验证的 `Qwen4-35B-A3B` 最佳推理配置。**无需自己重新摸索量化选型、显存比例、NUMA 绑核或并发参数**，按下面 3 步做就能直接拿到最高吞吐和无损精度。

![双 RTX 3090 实测性价比对比](./assets/serving_economics_rtx3090.svg)

---

## 一、 核心实测结论（替你踩完的 4 个大坑）

在 `2×RTX 3090 (TP=2)` 上**不要跑官方 `Qwen4-35B-A3B-FP8`**，直接用 **`Qwen4-35B-A3B-W4A16-FP8PLE`**（路由专家 `INT4 group32` Marlin 内核 + 原封不动复用官方 `FP8` PLE 词表 + 其余骨干 `BF16`）：

| 部署方案（2×RTX 3090 `TP=2` 同题实测） | 单卡权重显存 | 可用 KV Cache 池 | SWE-bench 实测准确率 | 整批输出吞吐 / 性价比 |
| :--- | :---: | :---: | :---: | :---: |
| 官方 `Qwen4-35B-A3B-FP8` (`effort=off`, 并发 `3`) | `18.38 GiB` | `72K` tokens | `40.0%`（SM86 长文易复读卡死） | `152 tok/s` · `19.7` 题/GPU·时 |
| **`W4A16-FP8PLE` (`effort=off`, 并发 `8`)** | **`11.59 GiB`** | **`461K` tokens (`6.4×`)** | **`60.0%` (`+20.0pp`)** | `169 tok/s` · **`70.8` 题/GPU·时 (`3.59×`)** |
| **`W4A16-FP8PLE` (`effort=low`, 并发 `8`, 强烈推荐)** | **`11.59 GiB`** | **`461K` tokens (`6.4×`)** | **`73.3%` (`+33.3pp`)** | **`261 tok/s`** · `27.0` 题/GPU·时 |

1. **PLE 词表放内存 + 本地 NUMA 绑核（`serve.sh` 已自动完成）**：Qwen4 带有一张约 `20 GB` 的 FP8 PLE（n-gram）查找表。只要服务器内存 `>= 64 GB`，务必开启 `cpu_offload=true, disk_offload=false` 驻留主存（避免多卡多副本同时读 NVMe 产生 I/O 抢占），且**必须用 `taskset -c` 把进程绑在该双卡所属的本地 NUMA CPU 核上**。
2. **无 NVLink 桥接器的 3090 必关 P2P（默认已配好）**：绝大多数多卡 3090 服务器走 PCIe Switch，必须开启 `NCCL_P2P_DISABLE=1`、`NCCL_CUMEM_ENABLE=0` 和 `--disable-custom-all-reduce`，否则启动或高并发时会卡死。
3. **思考档位千万别盲选默认的 `high`**：实测 `Qwen4` 默认 `high` 单题动辄吐 `2万~9万` 思考 token，不仅慢一倍，在有步数/时间预算的任务上准确率反而不如 **`low`**（我们在 SWE-bench 和 Terminal-Bench 上实测 **`low` 全面击败 `high`，且省 `40%~52%` Token**）。
4. **开启思考时客户端必传 `skip_special_tokens: false`**：Qwen4 聊天模板在末尾预开了 `<think>`，如果按默认跳过特殊 token，闭合标签 `</think>` 会被吞掉导致无法分离思考过程与正式回答（`client/qwen4_client.py` 已封装好）。

---

## 二、 3 步开箱启动（支持 2 / 4 / 6 / 8 张 3090）

### 第 1 步：装好环境并拉取权重

```bash
# 1) 创建 Python 3.12 环境并安装 vLLM + 预编译 FlashInfer 内核（要求 NVIDIA 驱动 >= 580 / CUDA 13.0）
#    注：如果实验室服务器没法升级老驱动（如 550~575 / CUDA 12.8），请看 sm86-source-build/README.md 一键编译
uv venv --seed .venv --python 3.12 && source .venv/bin/activate
uv pip install "vllm>=0.35.0" "huggingface_hub[cli]" ninja

# 【必跑】一键按当前显卡架构预装匹配的 FlashInfer AOT 预编译内核（3090 仅需 ~155 MB 的 sm80 包）：
# 满血保留 25 万词表高并发 FlashInfer 采样加速，同时彻底绕开宿主机老旧 /usr/bin/nvcc 现场编译失败或冷启动慢的问题
bash ./scripts/install_kernels.sh

# 2) 下载验证好的 W4A16-FP8PLE 权重（约 45.7 GB；国内机器可先 export HF_ENDPOINT=https://hf-mirror.com）
bash ./scripts/download_model.sh
```

### 第 2 步：一键识别拓扑并启动服务

```bash
cp .env.example .env
# 默认自动选取机器上所有空闲显卡（GPU_PAIRS="auto"）并按 3090 最快参数（32K + CPU PLE + PCIe）启动；
# 如需只用指定卡（例如 0,1 或 0,1;2,3），改一行 .env 里的 GPU_PAIRS 即可。

# 预览自动识别到的双卡配对与本地 NUMA CPU 核：
python3 ./scripts/detect_topology.py

# 一键后台启动：
#   - 2 张卡：直接起 1 个 TP=2 实例监听 :8000
#   - 4/6/8 张卡：自动起 2/3/4 个独立 TP=2 实例（8001..8004），并在 :8000 自动挂载前缀缓存粘性负载均衡网关！
bash ./scripts/serve.sh start

# 查看启动状态（首次加载+捕获 CUDA Graph 约需 2~3 分钟，第二次起有本地缓存会快很多）：
bash ./scripts/serve.sh status
```

### 第 3 步：一键冒烟验证与压测

```bash
# 1) 验证服务健康度、off 模式以及 low 思考模式的 </think> 切分：
python3 ./client/smoke_test.py

# 2) （可选）实测你机器在 1 / 4 / 8 并发下的单流速度与总吞吐 tok/s：
python3 ./client/benchmark_concurrency.py --effort off --concurrency 1,4,8

# 3) 用完后一键干净停机（按进程组回收，100% 释放显存不留僵尸进程）：
bash ./scripts/serve.sh stop
```

---

## 三、 实测并发数（Concurrency）与档位黄金推荐表（直接照抄，不用自己试）

### 3.1 每 2 张 RTX 3090（1 个 `TP=2` 实例）客户端并发数 `T` 推荐值

> **原理提示**：Qwen4 含 30 层 Gated DeltaNet（线性注意力状态），vLLM 会把混合缓存块对齐到 **`1,088 tokens/块`**（每 2 张 3090 在 `0.94` 显存利用率下约 `420+` 个物理块，合 `461K` tokens）。多轮任务并发**不是越大越快**——超过下面区间上限后，等待工具返回期间的历史前缀会被 LRU 挤出缓存，导致 Prefix Cache 命中率下滑并触发重算。（若机器上起了多组 `TP=2` 副本，总并发按组数直接线性相乘即可。）

| 任务与上下文档位（每 `2 × RTX 3090`） | **推荐客户端并发区间 `T`** | **黄金甜点值** | 实测表现说明 |
| :--- | :---: | :---: | :--- |
| **多轮 Agent / 代码修复 / 工具调用（`32K` 默认档）** | **`6 ~ 10`** | **`8`** | Prefix Cache 命中率稳定 `~87%–90%`、零 KV 抢占，吞吐与单步响应最佳 |
| **单轮短对话 / 批量离线生成（`32K` 默认档）** | **`16 ~ 32`** | **`24`** | 单次上下文较短，高并发可拉满双卡解码吞吐 |
| **长上下文多文件 / 终端任务（`64K` 档）** | **`3 ~ 6`** | **`4`** | 单会话序列长，控制并发避免触发 KV 块抢占重算 |
| **超长文档（`256K` + `fp8` KV 档）** | **`1 ~ 3`** | **`2`** | 适合长文问答与超长轨迹分析 |

### 3.2 思考强度（`reasoning_effort`）与采样参数推荐表

| 档位 | 适用任务场景 | 推荐 `max_tokens` | 推荐采样参数 | 实测经验说明 |
| :---: | :--- | :---: | :---: | :--- |
| **`low`（主力首选）** | 代码修复、终端命令、复杂多步工具规划、日常高质量问答 | `3072 ~ 8192`<br/>(长任务 `16384`) | `temperature=0.6~1.0`<br/>`top_p=0.95, top_k=20` | **综合性价比第一**：准确率远超 `off`，同时比 `high` 节省约一半 Token 且不易超时。 |
| **`off`（极速高吞吐）** | Python REPL 短步交互、结构化信息抽取、分类打标、大批量离线生成 | `1024 ~ 4096` | 确定性任务 `temp=0.0`<br/>生成任务 `temp=0.6` | 速度最快（单卡时产出最高）；注意系统提示词保持精炼（建议 `<3 KB`），避免诱发正文复读。 |
| **`high` / `xhigh`** | 单轮数学竞赛（AIME）、极难算法证明等无严格墙钟超时限制的题目 | `16384 ~ 32768` | `temperature=0.6~1.0`<br/>`top_p=0.95, top_k=20` | 思考链极长，多轮 Agent 场景**不建议**默认开此档，容易撑爆上下文或超时。 |

### 3.3 `.env` 进阶开关速查（特殊硬件按需改）

- **机器总内存 `< 64 GB`**：把 `.env` 里 `PLE_OFFLOAD="cpu"` 改为 `PLE_OFFLOAD="disk"`（此时请把模型放在 NVMe 固态盘上）。
- **两张 3090 插了物理 NVLink 桥接器**：把 `INTERCONNECT="pcie"` 改为 `INTERCONNECT="nvlink"`（吞吐还能再快 `15%~20%`）。
- **只自己一个人单流聊天想更快**：把 `ENABLE_MTP="0"` 改为 `ENABLE_MTP="1"`（开启 1 token 投机解码，`1~4` 低并发下提速明显；`>=8` 高并发批跑时保持 `0` 即可）。
- **需要输入图片（多模态）**：把 `LANGUAGE_MODEL_ONLY="1"` 改为 `"0"`（默认 `"1"` 跳过视觉塔省显存给 KV Cache）。
- **需要跑 `256K` 超长上下文**：设 `CONTEXT_TIER="256k"` 并设 `KV_CACHE_DTYPE="fp8"`（KV 池可扩至 `~684K` tokens）。

---

## 四、 接入你自己的代码（请求格式模板）

可以直接复用零依赖的 [`client/qwen4_client.py`](./client/qwen4_client.py)：

```python
from client.qwen4_client import chat_qwen4

res = chat_qwen4(
    messages=[{"role": "user", "content": "写一个快速排序并解释边界条件"}],
    base_url="http://127.0.0.1:8000",
    model="qwen4-35b-w4",
    reasoning_effort="low",   # 可选: "off" | "low" | "high" | "xhigh"
    max_tokens=4096,
    temperature=0.6,
)
print("【思考过程】\n", res["thinking"])
print("【正式回答】\n", res["content"])
```

如果你用官方 `openai` Python SDK 或其他框架调 `/v1/chat/completions`，只需通过 `extra_body` 传入 `chat_template_kwargs` 和 `skip_special_tokens`：

```python
from openai import OpenAI
from client.qwen4_client import split_thinking

cli = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

# 1) 开启 low 思考模式（推荐）
resp = cli.chat.completions.create(
    model="qwen4-35b-w4",
    messages=[{"role": "user", "content": "分析一下这段代码的死锁原因..."}],
    max_tokens=4096,
    temperature=0.6,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
        "skip_special_tokens": False,  # 关键：保留 </think> 标签以便切分
    },
)
answer, thinking = split_thinking(resp.choices[0].message.content)

# 2) 关闭思考模式（off）
resp_off = cli.chat.completions.create(
    model="qwen4-35b-w4",
    messages=[{"role": "user", "content": "提取以下文本中的 JSON 字段..."}],
    max_tokens=1536,
    temperature=0.0,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
    },
)
```

---

## 致谢
- 基础模型来自 `Qwen/Qwen4-35B-A3B` 与 `Qwen/Qwen4-35B-A3B-FP8`（Apache-2.0），`W4A16-FP8PLE` 混合权重构建参考 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`（`compressed-tensors` INT4 专家 + 原版 FP8 PLE 表）。
