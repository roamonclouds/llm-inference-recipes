#!/usr/bin/env python3
"""Zero-dependency Prefix-Cache-Aware Data-Parallel (DP) Router for multi-replica vLLM.

Routes multi-turn Agent sessions with identical prefix messages (`messages[:2]`) to the
same TP=2 replica via consistent MD5 hashing (maximizing vLLM Automatic Prefix Caching hits),
with bounded load-skew overflow protection and full SSE streaming support.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class BackendPool:
    def __init__(self, urls: list[str], max_skew: int = 4) -> None:
        self.urls = [u.rstrip("/") for u in urls]
        self.max_skew = max_skew
        self.lock = threading.Lock()
        self.inflight = [0] * len(self.urls)
        self.total_reqs = [0] * len(self.urls)

    def pick(self, prefix_key: str | None) -> int:
        with self.lock:
            n = len(self.urls)
            min_load = min(self.inflight)
            if prefix_key:
                h = int(hashlib.md5(prefix_key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
                preferred = h % n
                if self.inflight[preferred] <= min_load + self.max_skew:
                    self.inflight[preferred] += 1
                    self.total_reqs[preferred] += 1
                    return preferred
            # Fallback to least-loaded replica
            best = min(range(n), key=lambda i: (self.inflight[i], self.total_reqs[i]))
            self.inflight[best] += 1
            self.total_reqs[best] += 1
            return best

    def release(self, idx: int) -> None:
        with self.lock:
            self.inflight[idx] = max(0, self.inflight[idx] - 1)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "backends": [
                    {"url": u, "inflight": self.inflight[i], "total_requests": self.total_reqs[i]}
                    for i, u in enumerate(self.urls)
                ]
            }


def extract_prefix_key(raw_body: bytes) -> str | None:
    if not raw_body:
        return None
    try:
        obj = json.loads(raw_body)
        msgs = obj.get("messages")
        if isinstance(msgs, list) and msgs:
            head = msgs[:2]
            return json.dumps(head, sort_keys=True, ensure_ascii=False)
        prompt = obj.get("prompt")
        if isinstance(prompt, str) and prompt:
            return prompt[:1024]
    except Exception:
        return None
    return None


def make_handler(pool: BackendPool):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/router/stats":
                self._send_json(200, pool.snapshot())
                return
            if self.path == "/health":
                for u in pool.urls:
                    parsed = urllib.parse.urlsplit(u)
                    try:
                        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=2.0)
                        conn.request("GET", "/health")
                        resp = conn.getresponse()
                        resp.read()
                        conn.close()
                        if resp.status == 200:
                            continue
                        self._send_json(503, {"status": "degraded", "failed_backend": u})
                        return
                    except Exception:
                        self._send_json(503, {"status": "warming_up", "pending_backend": u})
                        return
                self._send_json(200, {"status": "ok", "num_replicas": len(pool.urls)})
                return
            self._forward(b"")

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b""
            self._forward(body)

        def _forward(self, body: bytes) -> None:
            pkey = extract_prefix_key(body) if self.command == "POST" else None
            idx = pool.pick(pkey)
            target = pool.urls[idx]
            parsed = urllib.parse.urlsplit(target)
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=1800.0)
                fwd_headers = {
                    k: v for k, v in self.headers.items()
                    if k.lower() not in ("host", "connection", "transfer-encoding")
                }
                fwd_headers["Host"] = f"{parsed.hostname}:{parsed.port}"
                conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)
                resp = conn.getresponse()

                self.send_response(resp.status)
                is_chunked = False
                has_clen = False
                for hk, hv in resp.getheaders():
                    hl = hk.lower()
                    if hl in ("connection", "transfer-encoding"):
                        if hl == "transfer-encoding" and "chunked" in hv.lower():
                            is_chunked = True
                        continue
                    if hl == "content-length":
                        has_clen = True
                    self.send_header(hk, hv)

                if is_chunked or not has_clen:
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    self.close_connection = True
                else:
                    self.end_headers()
                    data = resp.read()
                    if data:
                        self.wfile.write(data)
            except Exception as exc:
                try:
                    self._send_json(502, {"error": f"Backend {target} error: {exc}"})
                except Exception:
                    pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                pool.release(idx)

    return ProxyHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Prefix-Cache-Aware DP Router for vLLM replicas")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", required=True, help="JSON file with {'backends': ['http://127.0.0.1:8001', ...]}")
    ap.add_argument("--max-skew", type=int, default=4)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    urls = cfg.get("backends") or []
    if not urls:
        raise SystemExit("ERROR: No backend URLs configured.")
    pool = BackendPool(urls, max_skew=args.max_skew)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(pool))
    print(f"[dp_router] Listening on http://{args.host}:{args.port} -> {urls}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
