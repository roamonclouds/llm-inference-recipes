#!/usr/bin/env python3
"""Automatic GPU pairing (TP=2 or TP=1) & local NUMA CPU-affinity detector for RTX 3090."""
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
    clean = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    header_cols: list[int] = []
    matrix: dict[tuple[int, int], str] = {}
    for ln in lines:
        toks = ln.split()
        if not header_cols and any(t.startswith("GPU") for t in toks):
            for t in toks:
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
    return 100 if tag.startswith("NV") else 20


def build_groups(
    gpus: list[dict[str, Any]],
    topo: dict[tuple[int, int], str],
    explicit_spec: str,
    tp_size: int,
    max_used_mib: int,
) -> list[dict[str, Any]]:
    by_idx = {g["index"]: g for g in gpus}
    groups: list[list[int]] = []

    if explicit_spec and explicit_spec.lower() != "auto":
        chunks = [c.strip() for c in explicit_spec.replace(" ", "").split(";") if c.strip()]
        flat: list[int] = []
        for ch in chunks:
            nums = [int(x) for x in ch.split(",") if x != ""]
            if len(nums) == tp_size:
                groups.append(nums)
            else:
                flat.extend(nums)
        if flat:
            if len(flat) % tp_size != 0:
                raise SystemExit(f"ERROR: TP_SIZE={tp_size} requires GPU count divisible by {tp_size}, got: {explicit_spec}")
            for i in range(0, len(flat), tp_size):
                groups.append(flat[i : i + tp_size])
    else:
        free = [g["index"] for g in gpus if g["mem_used_mib"] <= max_used_mib]
        if tp_size == 1:
            groups = [[u] for u in free]
        elif tp_size == 2:
            cand_edges: list[tuple[int, int, int]] = []
            for i in range(len(free)):
                for j in range(i + 1, len(free)):
                    u, v = free[i], free[j]
                    tag = topo.get((u, v), "NODE" if by_idx[u]["numa_node"] == by_idx[v]["numa_node"] else "SYS")
                    bonus = (5 if by_idx[u]["numa_node"] == by_idx[v]["numa_node"] else 0) + (2 if abs(u - v) == 1 else 0)
                    cand_edges.append((score_link(tag) + bonus, -u, -v))
            cand_edges.sort(reverse=True)
            used: set[int] = set()
            chosen: list[tuple[int, int]] = []
            for _, neg_u, neg_v in cand_edges:
                u, v = -neg_u, -neg_v
                if u not in used and v not in used:
                    used.update((u, v))
                    chosen.append((min(u, v), max(u, v)))
            groups = [[u, v] for u, v in sorted(chosen)]
        else:
            for i in range(0, len(free) - tp_size + 1, tp_size):
                groups.append(free[i : i + tp_size])

    results: list[dict[str, Any]] = []
    for rank, grp in enumerate(groups):
        g0 = by_idx.get(grp[0], {"index": grp[0], "name": "GPU", "numa_node": -1, "local_cpulist": _all_online_cpus()})
        link = "SINGLE" if len(grp) == 1 else topo.get((grp[0], grp[1]), "PIX")
        results.append({
            "replica_id": rank,
            "gpus": ",".join(str(x) for x in grp),
            "gpu_list": grp,
            "link": link,
            "has_nvlink": link.startswith("NV"),
            "numa_node": g0["numa_node"],
            "cpulist": g0["local_cpulist"],
            "gpu_name": g0["name"],
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-detect TP=2 or TP=1 GPU groups and NUMA CPU lists.")
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-used-mib", type=int, default=1024)
    ap.add_argument("--format", choices=["table", "json", "shell"], default="table")
    args = ap.parse_args()

    gpus = query_gpus()
    if not gpus and args.gpus == "auto":
        if args.format == "shell":
            print("NUM_REPLICAS=0")
        elif args.format == "json":
            print(json.dumps({"gpus": [], "groups": []}, indent=2))
        else:
            print("No NVIDIA GPUs detected via nvidia-smi.", file=sys.stderr)
        return

    topo = query_topo_matrix()
    groups = build_groups(gpus, topo, args.gpus, args.tp, args.max_used_mib)

    if args.format == "json":
        print(json.dumps({"gpus": gpus, "groups": groups}, indent=2))
    elif args.format == "shell":
        print(f"NUM_REPLICAS={len(groups)}")
        for idx, g in enumerate(groups):
            print(f'PAIR_GPUS_{idx}="{g["gpus"]}"')
            print(f'PAIR_CPUS_{idx}="{g["cpulist"]}"')
            print(f'PAIR_LINK_{idx}="{g["link"]}"')
            print(f'PAIR_NVLINK_{idx}="{1 if g["has_nvlink"] else 0}"')
    else:
        print(f"Detected {len(gpus)} GPU(s); formed {len(groups)} TP={args.tp} replica(s):")
        print(f"{'Replica':<9} {'GPUs':<8} {'Interconnect':<14} {'NUMA':<6} {'Local CPU Affinity (taskset -c)'}")
        print("-" * 74)
        for g in groups:
            print(f"r{g['replica_id']:<8} {g['gpus']:<8} {g['link']:<14} {str(g['numa_node']):<6} {g['cpulist']}")


if __name__ == "__main__":
    main()
