#!/usr/bin/env python3
"""E5 v3 run plan (DESIGN_ENGINE_SHED "Amendment E5 v3" and "E5 v3 fixes after review"; D188, D189).

Cells: compress 0.1 (primary) and 0.05 (secondary), unthrottled. Eval windows wk = trace [1800 + kS, 1800 + (k+1)S),
S = 600 c. Each slice also replays the 6 trace seconds before its window as an unscored warm-up (D174), so a run is
(S + 6) / c wall seconds and requests with arrival_s < 6 / c are not scored.
Arms: fifo, class, srpt, edf, mh (the patched tree); the A/A's stock side runs the unpatched tree (run_e5.sh stock).

Phases, in the frozen order (each phase is one run_e5.sh call; the scorer's gates run on the laptop between them):
  aa         stock FIFO and patched FIFO on w0 to w2 at 0.1 (6 runs; the side that goes first alternates by window)
  band005    patched FIFO on w0 to w2 at 0.05 (3 runs, named band_c0.05_w<k>_fifo), only if 0.1 falls outside the
             FIFO band; they decide the band at 0.05 and set the power there, and are not reused as primary rows
  primary    five arms on w0 to w9 at the primary cell (0.1, or 0.05 when the band rule makes it primary), arms
             rotated by window (50 runs)
  repeats    one repeat of every arm on w0 at the primary cell (5 runs, D189 item 3)
  secondary  five arms on w0 to w2 at the other cell (15 runs; reported, no test). With 0.05 primary, 0.1 is the
             secondary, and its fifo rows are fresh runs (the A/A's runs stay the A/A's)
  e5b        (Amendment E5b, D223) rfifo on w0 to w9 at 0.1 (10 runs, named c0.1_w<k>_rfifo), after the
             secondary; reported outside the family (e5_score.py "e5b")
Run names never repeat across phases, so the scorer can refuse duplicates (review H2); a 6.8 rerun uses the same name
in a separate run root, passed to e5_score.py with --rerun.

usage: python e5_v3_plan.py slices OUTDIR          cut the 20 slices, ten windows per cell (laptop: needs the trace)
       python e5_v3_plan.py items PHASE [--primary 0.1|0.05]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("fifo", "class", "srpt", "edf", "mh")
WARMUP_TRACE_S = 6.0


def cell_name(c: float) -> str:
    return f"c{c:g}"


def window(c: float, k: int) -> tuple[float, float]:
    s = 600.0 * c
    return 1800.0 + k * s, 1800.0 + (k + 1) * s


def slice_name(c: float, k: int) -> str:
    return f"v3/{cell_name(c)}_w{k}.jsonl"


def slice_args(c: float, k: int) -> list[str]:
    a, b = window(c, k)
    start = a - WARMUP_TRACE_S
    return ["--trace", "mooncake_conversation", "--start-s", f"{start:g}", "--wall-s", f"{(b - start) / c:g}",
            "--compress", f"{c:g}", "--seed", "0", "--max-prompt", "30000"]


def rotated(k: int) -> list[str]:
    return list(ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)])


def run_item(arm: str, c: float, k: int, suffix: str = "", prefix: str = "") -> str:
    name = f"{prefix}{cell_name(c)}_w{k}_{arm}{suffix}"
    return f"run:{arm}:{name}:{slice_name(c, k)}"


def items(phase: str, primary: float = 0.1) -> list[str]:
    other = 0.05 if primary == 0.1 else 0.1
    if phase == "aa":
        out = []
        for k in range(3):
            pair = [f"stock:aa_{cell_name(0.1)}_w{k}_stock:{slice_name(0.1, k)}",
                    run_item("fifo", 0.1, k, prefix="aa_")]
            out += pair if k % 2 == 0 else pair[::-1]
        return out
    if phase == "band005":
        return [run_item("fifo", 0.05, k, prefix="band_") for k in range(3)]
    if phase == "primary":
        return [run_item(arm, primary, k) for k in range(10) for arm in rotated(k)]
    if phase == "repeats":
        return [run_item(arm, primary, 0, "_rep") for arm in reversed(rotated(0))]
    if phase == "secondary":
        return [run_item(arm, other, k) for k in range(3) for arm in rotated(k)]
    if phase == "e5b":
        return [run_item("rfifo", 0.1, k) for k in range(10)]
    raise ValueError(phase)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["slices", "items"])
    ap.add_argument("arg")
    ap.add_argument("--primary", type=float, default=0.1, choices=[0.1, 0.05])
    a = ap.parse_args()
    if a.mode == "items":
        print(" ".join(items(a.arg, a.primary)))
        return
    out = Path(a.arg)
    for c in (0.1, 0.05):
        for k in range(10):  # 0.05 gets ten too, in case the band rule makes it primary
            p = out / slice_name(c, k)
            p.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(ROOT / "proto/deadline/make_slice.py"), *slice_args(c, k),
                            "--out", str(p)], check=True)


if __name__ == "__main__":
    main()
