#!/usr/bin/env python3
"""Zero-dependency concurrency & throughput benchmark for Qwen3.5 / Qwen3.6 on RTX 3090."""
from __future__ import annotations

import argparse
import concurrent.futures
import statistics
import time

from qwen35_client import chat_qwen35_36

PROMPTS = [
    "用 Python 实现一个带过期时间的线程安全 LRU 缓存，并简要分析时间复杂度。",
    "解释混合线性注意力（Gated DeltaNet）与全注意力模型在 vLLM 中混合缓存块大小对齐的原理。",
    "写一个无第三方依赖的 Python 令牌桶限流器类，并附带三行自测代码。",
    "对比 RTX 3090 双卡 PCIe 环境下 FP8 Marlin 与 AWQ-4bit 在高并发多轮 Agent 负载下的吞吐与显存权衡。",
]


def run_level(base_url: str, model: str, thinking: bool, max_tokens: int, conc: int, n_reqs: int) -> dict:
    def _one(i: int) -> dict:
        p = f"[Req-{conc}-{i}] {PROMPTS[i % len(PROMPTS)]}"
        return chat_qwen35_36(
            messages=[{"role": "user", "content": p}],
            base_url=base_url,
            model=model,
            enable_thinking=thinking,
            max_tokens=max_tokens,
            temperature=0.6,
        )

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(_one, range(n_reqs)))
    wall_s = time.monotonic() - t0

    total_comp = sum(r["completion_tokens"] for r in results)
    per_req_tps = [r["tok_per_s"] for r in results]
    lats = [r["latency_s"] for r in results]
    return {
        "concurrency": conc,
        "requests": n_reqs,
        "total_comp_tokens": total_comp,
        "wall_s": round(wall_s, 2),
        "total_tok_per_s": round(total_comp / max(wall_s, 1e-6), 2),
        "mean_req_tok_per_s": round(statistics.mean(per_req_tps), 2),
        "p50_latency_s": round(statistics.median(lats), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Qwen3.5 / Qwen3.6 throughput across concurrency levels")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen35-36")
    ap.add_argument("--thinking", choices=["off", "on"], default="off")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--concurrency", default="1,8,16,24", help="e.g. 1,8,16,24 for FP8 or 1,16,32,64 for AWQ")
    args = ap.parse_args()

    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    use_think = args.thinking == "on"
    print(f"Benchmarking {args.base_url} (model={args.model}, thinking={args.thinking}, max_tokens={args.max_tokens})...")
    chat_qwen35_36(
        messages=[{"role": "user", "content": "Reply OK."}],
        base_url=args.base_url,
        model=args.model,
        enable_thinking=False,
        max_tokens=16,
        temperature=0.0,
    )

    print(f"\n{'Concurrency':<13} {'Requests':<10} {'Out Tokens':<12} {'Wall (s)':<10} {'Per-Stream tok/s':<18} {'Total Output tok/s'}")
    print("-" * 84)
    for c in levels:
        n_reqs = max(c * 2, 4)
        st = run_level(args.base_url, args.model, use_think, args.max_tokens, c, n_reqs)
        print(
            f"{st['concurrency']:<13} {st['requests']:<10} {st['total_comp_tokens']:<12} "
            f"{st['wall_s']:<10} {st['mean_req_tok_per_s']:<18} {st['total_tok_per_s']}"
        )


if __name__ == "__main__":
    main()
