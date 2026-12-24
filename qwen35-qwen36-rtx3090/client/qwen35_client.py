#!/usr/bin/env python3
"""Minimal zero-dependency Python client for Qwen3.5 & Qwen3.6 vLLM OpenAI server.

Supports:
  - `enable_thinking=False` (fast direct output) and `enable_thinking=True` (chain-of-thought)
  - Optional `preserve_thinking=True` (Qwen3.6 multi-turn Prefix Cache append-only booster)
  - Automatic extraction from vLLM's `--reasoning-parser qwen3` (`message.reasoning_content`)
    with fallback `<think>...</think>` tag splitting if `reasoning_parser` was omitted.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from typing import Any

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def split_fallback_thinking(raw_text: str) -> tuple[str, str]:
    if not raw_text:
        return "", ""
    if "</think>" in raw_text:
        think_part, ans_part = raw_text.rsplit("</think>", 1)
        think_part = re.sub(r"^.*?<think>", "", think_part, count=1, flags=re.DOTALL).strip()
        return ans_part.strip(), think_part
    m = THINK_BLOCK_RE.search(raw_text)
    if m:
        return THINK_BLOCK_RE.sub("", raw_text).strip(), m.group(1).strip()
    return raw_text.strip(), ""


def chat_qwen35_36(
    messages: list[dict[str, str]],
    base_url: str = "http://127.0.0.1:8000",
    model: str = "qwen35-36",
    enable_thinking: bool = False,
    preserve_thinking: bool = False,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    timeout: float = 300.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    ct_kwargs: dict[str, Any] = {"enable_thinking": bool(enable_thinking)}
    if preserve_thinking:
        ct_kwargs["preserve_thinking"] = True

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": ct_kwargs,
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0

    choice = (obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    raw_content = msg.get("content") or ""
    reasoning_txt = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

    if enable_thinking and not reasoning_txt and "</think>" in raw_content:
        answer, reasoning_txt = split_fallback_thinking(raw_content)
    else:
        answer = raw_content.strip()

    usage = obj.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    return {
        "content": answer,
        "thinking": reasoning_txt,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": comp_toks,
        "latency_s": round(elapsed, 3),
        "tok_per_s": round(comp_toks / max(elapsed, 1e-6), 2),
        "finish_reason": choice.get("finish_reason"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Quick CLI chat client for Qwen3.5 / Qwen3.6")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen35-36")
    ap.add_argument("--thinking", choices=["off", "on"], default="off")
    ap.add_argument("--preserve-thinking", action="store_true", help="Enable Qwen3.6 append-only prefix cache flag")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--prompt", default="请用两句话说明为什么把 Mamba SSM 缓存设为 FP16 能在 3090 上提升并发吞吐。")
    ap.add_argument("--show-thinking", action="store_true")
    args = ap.parse_args()

    res = chat_qwen35_36(
        messages=[{"role": "user", "content": args.prompt}],
        base_url=args.base_url,
        model=args.model,
        enable_thinking=(args.thinking == "on"),
        preserve_thinking=args.preserve_thinking,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    if args.show_thinking and res["thinking"]:
        print("=== [Thinking] ===")
        print(res["thinking"])
        print()
    print("=== [Answer] ===")
    print(res["content"])
    print(
        f"\n[stats] thinking={args.thinking} | prompt_tok={res['prompt_tokens']} | "
        f"comp_tok={res['completion_tokens']} | latency={res['latency_s']}s ({res['tok_per_s']} tok/s)"
    )


if __name__ == "__main__":
    main()
