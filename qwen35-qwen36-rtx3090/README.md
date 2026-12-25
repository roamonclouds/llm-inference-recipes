# RTX 3090 (24 GB) 部署 Qwen3.5 / Qwen3.6 开箱即用指南

本目录提供 **`Qwen3.5` 与 `Qwen3.6` 全系列（`35B-A3B` MoE、`27B` Dense、`9B` Dense）** 在 **RTX 3090（24 GB, SM86）** 上的高吞吐通用部署方案。

> **架构同源说明**：经核对官方 `config.json`，**`Qwen3.6` 与 `Qwen3.5` 的底层网络结构 100% 完全一致**（连模型架构类名都直接共用 `Qwen3_5MoeForConditionalGeneration` / `Qwen3_5ForConditionalGeneration`：均采用 **`3:1` 交替的 Gated DeltaNet 线性注意力 + 全注意力混合结构**，且**都没有** Qwen4 那张 20 GB 的 PLE 词表）。因此两代模型的算子、显存占用与调优参数完全通用，唯一一处对话模板细节差异（`Qwen3.6` 新增的 `preserve_thinking` 开关）本脚本已自动识别适配。

![双 RTX 3090 Mamba-FP16 调优实测对比](./assets/mamba16_tuning_rtx3090.svg)

---

## 一、 核心提速与避坑结论（实测直接省掉摸索时间）

1. **无损必开大杀器 `--mamba-ssm-cache-dtype float16`（脚本已默认开启）**：
   - `Qwen3.5 / 3.6` 有 75% 的层是 Gated DeltaNet，vLLM 默认用 `FP32` 存 SSM 状态，导致混合缓存对齐块高达 **`1,088 tokens/块`**（双 3090 跑 `FP8` 仅能分出 `227` 个块，跑 `AWQ` 仅 `736` 个块）。
   - 改为 `float16` 后，物理对齐块直接减半至 **`576 tokens/块`**，**可用缓存块暴涨 `+70% ~ +89%`**（`FP8` 涨到 **`430` 块**，`AWQ` 涨到 **`1,390` 块**），单流与整批吞吐直接提升 **`+11% ~ +28%`**，且**完全无损**（`tau-bench` 实测准确率 `73.4% -> 75.0%`，`0` 解析错误）。
2. **`FP8` 与 `AWQ-4bit` 怎么选？（脚本自动从权重目录识别，无需手改参数）**：
   - **重代码修复 / 复杂长思考推理首选 `FP8`**（如 `Qwen3.5-35B-A3B-FP8`、`Qwen3.6-27B-FP8`）：在 3090 上配合 `--dtype half` 走 Marlin W8A16 内核，精度最稳，双 3090 稳态输出 **`321 ~ 403 tok/s`**（峰值 `550 tok/s`）。（注：不像 Qwen4 因额外挂了 PLE 导致 FP8 装不下，**Qwen3.5/3.6 没有 PLE 表，双 3090 跑 `FP8` 非常稳！**）
   - **超大并发多轮交互 / 极致吞吐首选 `AWQ-4bit`**：双 3090 缓存池极大，支持 `64` 路并发拉满，稳态输出高达 **`438 ~ 571 tok/s`（10s 峰值 `804 tok/s`）**。
   - **单卡 24G 用户**：选 **`9B`（`BF16` 或 `FP8`）**，在 `.env` 设 `TP_SIZE="1"` 即可单张 3090 直跑。
3. **替你排掉的两个隐蔽掉分雷区**：
   - **千万别开 `--use-replayssm`**：实测在 3090 上不仅会因为额外 ring buffer 反使可用块数减少（`430 -> 387`），还会导致任务准确率明显下滑（`-6.2pp`）。
   - **`Qwen3.6` 的 `preserve_thinking` 开关分场景用**：`Qwen3.6` 关思考时默认下一轮会回删历史空 `<think></think>` 导致多轮 Prefix Cache 失效；若跑**纯文本 / Bash 代码块 Agent**（不用原生 XML tool parser），在 `.env` 设 `PRESERVE_THINKING="1"` 可将 APC 命中率拉到 **`92%`**、吞吐再涨 **`+35%`**；但若开启了原生 `TOOL_CALL_PARSER="qwen3_xml"`，**必须保持 `PRESERVE_THINKING="0"`**（否则会引起约 10% 的 XML 解析报错，`serve.sh` 已内置自动互斥保护）。

---

## 二、 3 步开箱启动

### 第 1 步：装好 vLLM 与预编译 FlashInfer 内核，并下载权重

```bash
uv venv --seed .venv --python 3.12 && source .venv/bin/activate
uv pip install "vllm>=0.32.0" "huggingface_hub[cli]" ninja

# 【必跑】一键按当前显卡架构预装匹配的 FlashInfer AOT 预编译内核（3090 仅需 ~155 MB 的 sm80 包，自动跳过 3 GB 其他架构）：
#   1) 满血保留 25 万大词表（vocab=248,320）高并发下的 FlashInfer 原生采样加速，零降级损耗；
#   2) 彻底免除启动时现场调系统 nvcc 编译（冷启动快 1~2 分钟，且完全不受老服务器残留 CUDA 10/11 /usr/bin/nvcc 影响！）
bash ./scripts/install_kernels.sh

# 国内机器可先 export HF_ENDPOINT=https://hf-mirror.com
# 默认下载 Qwen/Qwen3.5-35B-A3B-FP8；也可传参下 Qwen3.6 或 27B / 9B / AWQ：
bash ./scripts/download_model.sh Qwen/Qwen3.5-35B-A3B-FP8
# 例如下 Qwen3.6-27B-FP8：
# bash ./scripts/download_model.sh Qwen/Qwen3.6-27B-FP8 ~/models/Qwen3.6-27B-FP8
```

### 第 2 步：配置 `.env` 并一键启动

```bash
cp .env.example .env
# 将 .env 中的 MODEL_PATH 指向刚下载的模型目录（如果是 9B 单卡跑，把 TP_SIZE 改成 "1"）

# 预览自动识别到的空闲显卡配对与本地 NUMA CPU 核：
python3 ./scripts/detect_topology.py

# 一键后台启动（自动识别 FP8 / AWQ / BF16，2 卡直出 :8000，多组双卡自动挂载 :8000 前缀缓存粘性网关）：
bash ./scripts/serve.sh start

# 查看就绪状态（约 1~2 分钟显示 READY）：
bash ./scripts/serve.sh status
```

### 第 3 步：一键测通与并发压测

```bash
# 1) 自动测通 /health、非思考模式（off）以及思考模式（on，原生拆解 reasoning_content）：
python3 ./client/smoke_test.py

# 2) （可选）实测你机器在不同并发下的单流与总吞吐 tok/s：
python3 ./client/benchmark_concurrency.py --thinking off --concurrency 1,8,16,24

# 3) 用完后一键干净停机释放显存：
bash ./scripts/serve.sh stop
```

---

## 三、 每 `2 × RTX 3090`（1 个 `TP=2` 实例）并发与参数黄金推荐表

> **说明**：多轮交互并发不宜超过混合缓存块池工作集的 `60%~70%`（超过后会触发 LRU 淘汰导致 Prefix Cache 命中率下跌）。如果机器起了多组 `TP=2` 副本，总并发按组数直接线性相乘即可。

### 3.1 客户端并发数 `T` 推荐范围与甜点值（每 `2 × RTX 3090`）

| 权重类型与上下文档位（每 `2 × RTX 3090`） | **多轮 Agent / 代码 / 工具交互推荐并发 `T`** | **黄金甜点值** | **单轮短请求 / 离线批处理推荐并发 `T`** | 实测稳态吞吐与缓存表现 |
| :--- | :---: | :---: | :---: | :--- |
| **`FP8` 权重（`35B-A3B` / `27B`，`32K` 默认档）** | **`12 ~ 24`** | **`20 ~ 24`** | `24 ~ 48`（甜点 `32`） | `321 ~ 403 tok/s`，APC 命中率 `85%~90%`，`0` 抢占 |
| **`AWQ-4bit` 权重（`35B-A3B` / `27B`，`32K` 默认档）** | **`32 ~ 64`** | **`48 ~ 64`** | `64 ~ 96`（甜点 `64`） | **`438 ~ 571 tok/s`**（峰值 `804`；并发超 `96` 会掉回 `508`） |
| **`64K` 长上下文档位（`FP8` 建议配 `KV_CACHE_DTYPE="fp8"`）** | **`6 ~ 12`（FP8）**<br/>**`16 ~ 32`（AWQ）** | **`8`（FP8）**<br/>**`24`（AWQ）** | — | 适合长轨迹 SWE 代码修复与终端排障 |
| *(附)* **单张 `1 × RTX 3090`（`9B` `TP_SIZE=1`，`32K` 档）** | **`12 ~ 24`** | **`16`** | `24 ~ 48` | 单卡高性价比轻量 Agent |

### 3.2 思考模式（`enable_thinking`）与采样参数推荐

`Qwen3.5 / 3.6` 使用布尔开关 `enable_thinking: true / false`（不像 Qwen4 分 `low/high`），服务端已默认挂载 `--reasoning-parser qwen3`，会自动将思考链拆入返回 JSON 的 `message.reasoning_content` 字段，无需手动切字符串：

| 模式 | 请求参数 `chat_template_kwargs` | 推荐 `max_tokens` | 推荐采样参数 | 适用场景 |
| :---: | :--- | :---: | :---: | :--- |
| **关闭思考（`off`）** | `{"enable_thinking": false}` | `1024 ~ 4096` | 确定性工具/代码 `temp=0.0`<br/>常规生成 `temp=0.6~0.7` | 高频工具调用、AppWorld REPL、数据清洗、快速对话 |
| **开启思考（`on`）** | `{"enable_thinking": true}` | `8192 ~ 16384` | **`temperature=0.6`**<br/>`top_p=0.95, top_k=20` | 跨文件代码缺陷修复（SWE-bench）、复杂排障与数学推理（开启思考时切勿设 `temp=0.0`，易导致思考复读） |

---

## 四、 客户端接入代码示例

直接调用本目录零依赖的 [`client/qwen35_client.py`](./client/qwen35_client.py)，或使用标准 `openai` SDK：

```python
from openai import OpenAI

cli = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

# 1) 开启思考模式（服务端 --reasoning-parser qwen3 已自动拆好 reasoning_content 和 content！）
resp = cli.chat.completions.create(
    model="qwen35-36",
    messages=[{"role": "user", "content": "排查这段 Python 异步代码的竞态条件..."}],
    max_tokens=8192,
    temperature=0.6,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": True},
    },
)
msg = resp.choices[0].message
print("【思考过程】\n", getattr(msg, "reasoning_content", ""))
print("【正式回答】\n", msg.content)

# 2) 关闭思考模式（极速直出）
resp_fast = cli.chat.completions.create(
    model="qwen35-36",
    messages=[{"role": "user", "content": "将下列日志转为 JSON..."}],
    max_tokens=2048,
    temperature=0.0,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
    },
)
print(resp_fast.choices[0].message.content)
```
