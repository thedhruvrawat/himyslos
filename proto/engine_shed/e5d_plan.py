#!/usr/bin/env python3
"""E5d run plan (DESIGN_ENGINE_SHED "Amendment E5d"; exploratory screen, not evidence). Shaped like e5c_plan.py.

Slices (conversation trace; each 66 trace s: 6 s of unscored warm-up, then the 60 s scored window):
  d_k = scored trace [3258 + 66k, 3318 + 66k), k = 0 to 3, warm-up from 3252 + 66k (after E5c's A/A, which ends at
  3252). The same four windows at both cells: compress 0.1 (E5c's load, the screen) and 0.05 (descriptive).
Arms: fifo, mh_opt, mh_rw, interleaved within each window and rotated by window (k mod 3). mh_opt and mh_rw take
run_e5.sh's R_OPT; mh_rw also takes RW_STALL, RW_FLOOR and RW_WINDOW, and an E5d tree.
Phases (one run_e5.sh call each): c0.1, then c0.05 only if the hours allow (E5d.4).

usage: python e5d_plan.py slices OUTDIR      cut the 8 trace slices into OUTDIR/e5d/ (OUTDIR = run_e5.sh's $S/e5)
       python e5d_plan.py items c0.1|c0.05
       python e5d_plan.py counts OUTDIR      the slices' scored counts
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("fifo", "mh_opt", "mh_rw")
CELLS = (0.1, 0.05)
WARMUP_TRACE_S = 6.0
WINDOW_TRACE_S = 60.0
N_WINDOWS = 4
D0 = 3258.0  # first scored trace second of d0
STRIDE = WARMUP_TRACE_S + WINDOW_TRACE_S  # 66: each window carries its own warm-up
END = 3516.0  # the four windows end here


def window(k: int) -> tuple[float, float]:
    a = D0 + STRIDE * k
    return a, a + WINDOW_TRACE_S


def slice_name(c: float, k: int) -> str:
    return f"e5d/c{c:g}_d{k}.jsonl"


def slice_args(c: float, k: int) -> list[str]:
    a, b = window(k)
    start = a - WARMUP_TRACE_S
    return ["--trace", "mooncake_conversation", "--start-s", f"{start:g}", "--wall-s", f"{(b - start) / c:g}",
            "--compress", f"{c:g}", "--seed", "0", "--max-prompt", "30000"]


def rotated(k: int) -> list[str]:
    return list(ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)])


def run_name(c: float, k: int, arm: str) -> str:
    return f"c{c:g}_d{k}_{arm}"


def items(phase: str) -> list[str]:
    cells = {f"c{c:g}": c for c in CELLS}
    if phase not in cells:
        raise ValueError(f"phase must be one of {sorted(cells)}, got {phase!r}")
    c = cells[phase]
    return [f"run:{arm}:{run_name(c, k, arm)}:{slice_name(c, k)}" for k in range(N_WINDOWS) for arm in rotated(k)]


def counts(out: Path) -> dict:
    res = {}
    for c in CELLS:
        for k in range(N_WINDOWS):
            rows = [json.loads(x) for x in (out / slice_name(c, k)).read_text().splitlines() if x.strip()]
            res[f"c{c:g}_d{k}"] = {"rows": len(rows), "scored": sum(r["arrival_s"] >= WARMUP_TRACE_S / c for r in rows)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["slices", "items", "counts"])
    ap.add_argument("arg")
    a = ap.parse_args()
    if a.mode == "items":
        print(" ".join(items(a.arg)))
        return
    out = Path(a.arg)
    if a.mode == "slices":
        for c in CELLS:
            for k in range(N_WINDOWS):
                p = out / slice_name(c, k)
                p.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, str(ROOT / "proto/deadline/make_slice.py"), *slice_args(c, k),
                                "--out", str(p)], check=True)
    print(json.dumps(counts(out), indent=1))


if __name__ == "__main__":
    main()
