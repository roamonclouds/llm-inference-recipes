#!/usr/bin/env python3
"""Automatic GPU pairing & local NUMA CPU-affinity detector for TP=2 RTX 3090 serving.

Inspects `nvidia-smi`, `nvidia-smi topo -m`, and `/sys/bus/pci/devices/<bus>/local_cpulist`
to pair GPUs sharing an NVLink bridge or PCIe switch (`PIX` / `PXB`) and bind each `TP=2`
vLLM worker group to its exact local NUMA CPU cores (critical for `cpu_offload=true` PLE bandwidth).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

TOPO_SCORE = {
    "NV1": 100, "NV2": 102, "NV4": 104, "NV6": 106, "NV12": 112, "NV18": 118,
    "PIX": 80,
    "PXB": 65,
    "PHB": 45,
    "NODE": 35,
    "SYS": 10,
}


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        return r.stdout
    except Exception:
        return ""


def _all_online_cpus() -> str:
    p = Path("/sys/devices/system/cpu/online")
    if p.exists():
        return p.read_text().strip()
    cnt = os.cpu_count() or 16
    return f"0-{cnt - 1}"


def _normalize_pci_bus(raw_bus: str) -> str:
    # nvidia-smi often outputs 00000000:1A:00.0 while sysfs uses 0000:1a:00.0
    parts = raw_bus.strip().lower().split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        parts[0] = parts[0][-4:]
    return ":".join(parts)


def query_gpus() -> list[dict[str, Any]]:
    out = _run([
        "nvidia-smi",
        "--query-gpu=index,name,pci.bus_id,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[dict[str, Any]] = []
    default_cpus = _all_online_cpus()
    for line in out.splitlines():
        if not line.strip():
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 5:
            continue
        idx = int(cols[0])
        bus = _normalize_pci_bus(cols[2])
        sys_dir = Path(f"/sys/bus/pci/devices/{bus}")
        numa = -1
        cpulist = default_cpus
        if (sys_dir / "numa_node").exists():
            try:
                numa = int((sys_dir / "numa_node").read_text().strip())
            except ValueError:
                numa = -1
        if (sys_dir / "local_cpulist").exists():
            raw_cpus = (sys_dir / "local_cpulist").read_text().strip()
            if raw_cpus:
                cpulist = raw_cpus
        gpus.append({
            "index": idx,
            "name": cols[1],
            "pci_bus": bus,
            "mem_total_mib": int(float(cols[3])),
            "mem_used_mib": int(float(cols[4])),
            "numa_node": numa,
            "local_cpulist": cpulist,
        })
    return gpus


def query_topo_matrix() -> dict[tuple[int, int], str]:
    raw = _run(["nvidia-smi", "topo", "-m"])
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    clean = ansi_re.sub("", raw)
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if not lines:
        return {}
    header_cols: list[int] = []
    matrix: dict[tuple[int, int], str] = {}
    for ln in lines:
        toks = ln.split()
        if not header_cols and any(t.startswith("GPU") for t in toks):
            for pos, t in enumerate(toks):
                if re.fullmatch(r"GPU\d+", t):
                    header_cols.append(int(t[3:]))
            continue
        if header_cols and re.fullmatch(r"GPU\d+", toks[0]):
            r_gpu = int(toks[0][3:])
            for c_pos, c_gpu in enumerate(header_cols):
                if 1 + c_pos < len(toks):
                    matrix[(r_gpu, c_gpu)] = toks[1 + c_pos]
    return matrix


def score_link(tag: str) -> int:
    if tag in TOPO_SCORE:
        return TOPO_SCORE[tag]
    if tag.startswith("NV"):
        return 100
    return 20


def build_pairs(
    gpus: list[dict[str, Any]],
    topo: dict[tuple[int, int], str],
    explicit_spec: str,
    max_used_mib: int,
) -> list[dict[str, Any]]:
    by_idx = {g["index"]: g for g in gpus}
    pairs_idx: list[tuple[int, int]] = []

    if explicit_spec and explicit_spec.lower() != "auto":
        # Supports "0,1;2,3" or "0,1,2,3"
        chunks = [c.strip() for c in explicit_spec.replace(" ", "").split(";") if c.strip()]
        flat: list[int] = []
        for ch in chunks:
            nums = [int(x) for x in ch.split(",") if x != ""]
            if len(nums) == 2:
                pairs_idx.append((nums[0], nums[1]))
            else:
                flat.extend(nums)
        if flat:
            if len(flat) % 2 != 0:
                raise SystemExit(f"ERROR: TP=2 requires an even number of GPUs, got: {explicit_spec}")
            for i in range(0, len(flat), 2):
                pairs_idx.append((flat[i], flat[i + 1]))
    else:
        free = [g["index"] for g in gpus if g["mem_used_mib"] <= max_used_mib]
        cand_edges: list[tuple[int, int, int]] = []
        for i in range(len(free)):
            for j in range(i + 1, len(free)):
                u, v = free[i], free[j]
                tag = topo.get((u, v), "NODE" if by_idx[u]["numa_node"] == by_idx[v]["numa_node"] else "SYS")
                same_numa_bonus = 5 if by_idx[u]["numa_node"] == by_idx[v]["numa_node"] else 0
                adjacent_bonus = 2 if abs(u - v) == 1 else 0
                cand_edges.append((score_link(tag) + same_numa_bonus + adjacent_bonus, -u, -v))
        cand_edges.sort(reverse=True)
        used: set[int] = set()
        raw_chosen: list[tuple[int, int]] = []
        for _, neg_u, neg_v in cand_edges:
            u, v = -neg_u, -neg_v
            if u not in used and v not in used:
                used.add(u)
                used.add(v)
                raw_chosen.append((min(u, v), max(u, v)))
        pairs_idx = sorted(raw_chosen)

    results: list[dict[str, Any]] = []
    for rank, (u, v) in enumerate(pairs_idx):
        gu = by_idx.get(u, {"index": u, "name": "GPU", "numa_node": -1, "local_cpulist": _all_online_cpus()})
        gv = by_idx.get(v, {"index": v, "name": "GPU", "numa_node": -1, "local_cpulist": _all_online_cpus()})
        link = topo.get((u, v), "PIX" if gu["numa_node"] == gv["numa_node"] else "SYS")
        has_nvlink = link.startswith("NV")
        results.append({
            "replica_id": rank,
            "gpus": f"{u},{v}",
            "gpu_list": [u, v],
            "link": link,
            "has_nvlink": has_nvlink,
            "numa_node": gu["numa_node"],
            "cpulist": gu["local_cpulist"],
            "gpu_name": gu["name"],
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-detect TP=2 GPU pairs and NUMA CPU lists.")
    ap.add_argument("--gpus", default="auto", help='Explicit GPU pairs (e.g. "0,1;2,3") or "auto"')
    ap.add_argument("--max-used-mib", type=int, default=1024, help="Max VRAM in MiB to consider a GPU free in auto mode")
    ap.add_argument("--format", choices=["table", "json", "shell"], default="table")
    args = ap.parse_args()

    gpus = query_gpus()
    if not gpus and args.gpus == "auto":
        if args.format == "json":
            print(json.dumps({"gpus": [], "pairs": []}, indent=2))
        elif args.format == "shell":
            print("NUM_REPLICAS=0")
        else:
            print("No NVIDIA GPUs detected via nvidia-smi.", file=sys.stderr)
        return

    topo = query_topo_matrix()
    pairs = build_pairs(gpus, topo, args.gpus, args.max_used_mib)

    if args.format == "json":
        print(json.dumps({"gpus": gpus, "pairs": pairs}, indent=2))
    elif args.format == "shell":
        print(f"NUM_REPLICAS={len(pairs)}")
        for idx, p in enumerate(pairs):
            print(f'PAIR_GPUS_{idx}="{p["gpus"]}"')
            print(f'PAIR_CPUS_{idx}="{p["cpulist"]}"')
            print(f'PAIR_LINK_{idx}="{p["link"]}"')
            print(f'PAIR_NVLINK_{idx}="{1 if p["has_nvlink"] else 0}"')
    else:
        print(f"Detected {len(gpus)} GPU(s); formed {len(pairs)} TP=2 replica pair(s):")
        print(f"{'Replica':<9} {'GPUs':<8} {'Interconnect':<14} {'NUMA':<6} {'Local CPU Affinity (taskset -c)'}")
        print("-" * 74)
        for p in pairs:
            nv_tag = f"{p['link']} (NVLink)" if p["has_nvlink"] else f"{p['link']} (PCIe)"
            print(f"r{p['replica_id']:<8} {p['gpus']:<8} {nv_tag:<14} {str(p['numa_node']):<6} {p['cpulist']}")


if __name__ == "__main__":
    main()
