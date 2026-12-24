#!/usr/bin/env python3
"""Zero-dependency concurrency & throughput benchmark for Qwen4-35B-A3B on RTX 3090.

Measures wall-clock throughput (total output tok/s), per-request tok/s, and latency
across configurable concurrency levels (e.g., `--concurrency 1,4,8`) so users can
verify optimal client concurrency on their own hardware in one command.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import statistics
import time

from qwen4_client import chat_qwen4

PROMPTS = [
    "用 Python 实现一个线程安全的 LRU 缓存类（支持 TTL 过期），并附带简要复杂度说明。",
    "解释 Linux 下 NUMA 架构对多卡 PCIe GPU 推理时 CPU Offload 内存带宽的影响，以及如何用 taskset 排查。",
    "写一个无外部依赖的 Python 异步限流器（Token Bucket 算法），并给出单元测试示例。",
    "对比 MoE 模型在 Ampere (SM86) 架构下使用 W4A16 Marlin 内核与 W8A16 FP8 内核的显存带宽与吞吐差异。",
]


def run_level(base_url: str, model: str, effort: str, max_tokens: int, conc: int, n_reqs: int) -> dict:
    def _one(i: int) -> dict:
        # Prefix unique request tag so prompts don't trivially hit 100% identical cache
        p = f"[Req-{conc}-{i}] {PROMPTS[i % len(PROMPTS)]}"
        return chat_qwen4(
            messages=[{"role": "user", "content": p}],
            base_url=base_url,
            model=model,
            reasoning_effort=effort,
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
    ap = argparse.ArgumentParser(description="Benchmark Qwen4 throughput across concurrency levels")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-w4")
    ap.add_argument("--effort", choices=["off", "low", "high"], default="off")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--concurrency", default="1,4,8", help="Comma-separated concurrency list, e.g. 1,4,8,16")
    args = ap.parse_args()

    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    print(f"Benchmarking {args.base_url} (model={args.model}, effort={args.effort}, max_tokens={args.max_tokens})...")
    # Warmup 1 request
    chat_qwen4(
        messages=[{"role": "user", "content": "Reply OK."}],
        base_url=args.base_url,
        model=args.model,
        reasoning_effort="off",
        max_tokens=16,
        temperature=0.0,
    )

    print(f"\n{'Concurrency':<13} {'Requests':<10} {'Out Tokens':<12} {'Wall (s)':<10} {'Per-Stream tok/s':<18} {'Total Output tok/s'}")
    print("-" * 84)
    for c in levels:
        n_reqs = max(c * 2, 4)
        st = run_level(args.base_url, args.model, args.effort, args.max_tokens, c, n_reqs)
        print(
            f"{st['concurrency']:<13} {st['requests']:<10} {st['total_comp_tokens']:<12} "
            f"{st['wall_s']:<10} {st['mean_req_tok_per_s']:<18} {st['total_tok_per_s']}"
        )


if __name__ == "__main__":
    main()
