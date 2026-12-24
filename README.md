# LLM Inference Recipes

面向消费级与实验室常见显卡（如 `RTX 3090` 等）的大模型高吞吐、高性价比推理部署实操配置集。每个子目录都是**独立完整、经过真机压测、拿到就能照着跑通**的开箱即用部署包（含自动拓扑/NUMA 识别、一键启停脚本、并发甜点推荐表与防踩坑客户端示例）。

## 配方目录（Recipes）

| 子目录 | 适用模型 | 目标硬件 | 核心实测方案与亮点 |
| :--- | :--- | :--- | :--- |
| [**`qwen4-35b-rtx3090/`**](./qwen4-35b-rtx3090/) | `Qwen4-35B-A3B` | `2× RTX 3090 (24 GB)` 基本单元（自动扩展多组） | `W4A16-FP8PLE` + `TP=2` + `CPU PLE Offload` + 自动 `NUMA` 绑核（KV 池扩大 `6.4×` 至 `461K`，彻底规避 SM86 官方 FP8 长文复读掉分，含 `off/low/high` 档位与并发推荐表及老驱动编译兜底） |
| [**`qwen35-qwen36-rtx3090/`**](./qwen35-qwen36-rtx3090/) | `Qwen3.5` & `Qwen3.6` 全系<br/>(`35B-A3B` / `27B` / `9B`) | `2× RTX 3090`（`35B/27B`）或 `1× RTX 3090`（`9B`） | 两代 `3:1` Gated DeltaNet 混合架构完全通用：自动识别 `FP8` / `AWQ-4bit` / `BF16` + 核心无损 `--mamba-ssm-cache-dtype float16`（缓存块近翻倍、稳态 `321~571 tok/s`、峰值 `804 tok/s`）+ `Qwen3.6` `preserve_thinking` 互斥防踩坑保护 |

## 快速使用

进入对应子目录，参照各自 `README.md` 的 **3 步快速启动** 即可：

```bash
# 部署 Qwen4-35B-A3B：
cd qwen4-35b-rtx3090

# 部署 Qwen3.5 或 Qwen3.6（35B-A3B / 27B / 9B）：
cd qwen35-qwen36-rtx3090
```

## License

Apache-2.0
