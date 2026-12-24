#!/usr/bin/env python3
"""Minimal zero-dependency Python client for Qwen4-35B-A3B vLLM OpenAI server.

Correctly handles Qwen4's reasoning modes (`off` / `low` / `high` / `xhigh`) and
`skip_special_tokens=False` so pre-opened `<think>...</think>` blocks are cleanly separated
from the final assistant reply.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from typing import Any

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
SPECIAL_TAIL_RE = re.compile(r"<\|(?:im_end|endoftext|im_start)\|>.*", re.DOTALL)


def split_thinking(raw_text: str) -> tuple[str, str]:
    """Return `(clean_answer, thinking_trace)` from raw Qwen4 completion text."""
    if not raw_text:
        return "", ""
    if "</think>" in raw_text:
        think_part, answer_part = raw_text.rsplit("</think>", 1)
        think_part = re.sub(r"^.*?<think>", "", think_part, count=1, flags=re.DOTALL).strip()
    else:
        think_part = ""
        answer_part = THINK_BLOCK_RE.sub("", raw_text)
    answer_part = SPECIAL_TAIL_RE.sub("", answer_part).strip()
    return answer_part, think_part


def chat_qwen4(
    messages: list[dict[str, str]],
    base_url: str = "http://127.0.0.1:8000",
    model: str = "qwen4-35b-w4",
    reasoning_effort: str = "low",
    max_tokens: int = 2048,
    temperature: float = 0.6,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Send a chat completion request to Qwen4 vLLM server."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    if reasoning_effort in ("off", "none", "false"):
        ct_kwargs: dict[str, Any] = {"enable_thinking": False}
        use_thinking = False
    else:
        ct_kwargs = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
        use_thinking = True

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": ct_kwargs,
    }
    # CRITICAL for Qwen4 thinking mode: keep special tokens so `</think>` is not stripped!
    if use_thinking:
        payload["skip_special_tokens"] = False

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
    reasoning_field = msg.get("reasoning_content") or ""
    if use_thinking:
        answer, parsed_think = split_thinking(raw_content)
        thinking = reasoning_field or parsed_think
    else:
        answer = SPECIAL_TAIL_RE.sub("", raw_content).strip()
        thinking = ""

    usage = obj.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    return {
        "content": answer,
        "thinking": thinking,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": comp_toks,
        "latency_s": round(elapsed, 3),
        "tok_per_s": round(comp_toks / max(elapsed, 1e-6), 2),
        "finish_reason": choice.get("finish_reason"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Quick CLI chat client for Qwen4 on RTX 3090")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-w4")
    ap.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="low")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--prompt", default="请用两句话解释为什么在 RTX 3090 上部署 MoE 模型适合用 W4A16 量化。")
    ap.add_argument("--show-thinking", action="store_true", help="Print internal thinking trace")
    args = ap.parse_args()

    res = chat_qwen4(
        messages=[{"role": "user", "content": args.prompt}],
        base_url=args.base_url,
        model=args.model,
        reasoning_effort=args.effort,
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
        f"\n[stats] effort={args.effort} | prompt_tok={res['prompt_tokens']} | "
        f"comp_tok={res['completion_tokens']} | latency={res['latency_s']}s ({res['tok_per_s']} tok/s)"
    )


if __name__ == "__main__":
    main()
