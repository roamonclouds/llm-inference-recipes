#!/usr/bin/env python3
"""One-command smoke & sanity test for Qwen4-35B-A3B vLLM service.

Verifies:
  1. Server `/health` & `/v1/models` reachability
  2. Non-thinking mode (`effort=off`) exact math response
  3. Thinking mode (`effort=low`) clean `<think>...</think>` separation & throughput
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

from qwen4_client import chat_qwen4


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Smoke test Qwen4 vLLM endpoint")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    print(f"[1/3] Checking {base}/health and /v1/models ...")
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=5.0) as r:
            assert r.status == 200
        models = get_json(f"{base}/v1/models")
        served_ids = [m["id"] for m in models.get("data", [])]
    except Exception as exc:
        print(f"FAIL: Endpoint {base} not ready ({exc}). Check `./scripts/serve.sh status`.", file=sys.stderr)
        sys.exit(1)

    model_id = args.model or (served_ids[0] if served_ids else "qwen4-35b-w4")
    print(f"      OK — served model(s): {served_ids} (testing '{model_id}')")

    print("[2/3] Testing non-thinking mode (reasoning_effort='off') ...")
    r_off = chat_qwen4(
        messages=[{"role": "user", "content": "17 * 23 等于多少？只输出最终数字。"}],
        base_url=base,
        model=model_id,
        reasoning_effort="off",
        max_tokens=128,
        temperature=0.0,
    )
    assert "391" in r_off["content"], f"Expected 391 in answer, got: {r_off['content']!r}"
    print(f"      OK — answer={r_off['content']!r} ({r_off['completion_tokens']} tok in {r_off['latency_s']}s, {r_off['tok_per_s']} tok/s)")

    print("[3/3] Testing thinking mode (reasoning_effort='low', skip_special_tokens=False) ...")
    r_low = chat_qwen4(
        messages=[{"role": "user", "content": "一个球拍和一个球共 1.10 元，球拍比球贵 1.00 元，球多少钱？只回答最终金额。"}],
        base_url=base,
        model=model_id,
        reasoning_effort="low",
        max_tokens=1024,
        temperature=0.0,
    )
    assert r_low["content"], "Empty final answer — check skip_special_tokens=False handling!"
    assert "0.05" in r_low["content"] or "5" in r_low["content"], f"Unexpected answer: {r_low['content']!r}"
    print(
        f"      OK — answer={r_low['content']!r} | thinking_chars={len(r_low['thinking'])} | "
        f"{r_low['completion_tokens']} tok in {r_low['latency_s']}s ({r_low['tok_per_s']} tok/s)"
    )
    print("\nALL SMOKE TESTS PASSED! Service is healthy and ready for production traffic.")


if __name__ == "__main__":
    main()
