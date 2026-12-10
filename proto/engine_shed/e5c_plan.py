#!/usr/bin/env python3
"""E5c run plan (DESIGN_ENGINE_SHED "Amendment E5c"; D249, D251, D252, D253, D254).

Slices (compress 0.1, each with 6 trace seconds of unscored warm-up before its window):
  primary  x_k = trace [2406 + 60k, 2466 + 60k), k = 0 to 11, run in the order x0, x1, ...
  A/A      a_j = trace [3132 + 60j, 3192 + 60j), j = 0, 1 (separate from the primary windows)
  calib    calib_alone.jsonl: CALIB_ATTEMPTS synthetic rows of min(CALIB_TOKENS, one prefill chunk) prompt tokens
           (D254 item 2) and 16 output tokens. The chunk is the testbed's configured chunked_prefill_size: launch.sh's
           --chunked-prefill-size if it passes one, else SGLang's resolved value in the server_args line of a p0.log
           from the same launch config (--chunk-from). The size and its source go to calib_alone.notes.json.
           replayed by replay_direct.py --alone CALIB_ATTEMPTS (serial, 5 s idle; D253 item 2): every row runs, and
           e5c_calib.py takes the first CALIB_VALID valid ones, so the 5 spare rows are the at most 5 re-runs of
           broken repeats, whether the client or the server log finds them broken. No trace slice is involved.
Arms: fifo, srpt, edf, mh_opt, interleaved within each window and rotated by window (k mod 4). mh_opt is order mh
with SGLANG_TRANSFER_ORDER_MH_RATE_BPS = R_OPT (run_e5.sh refuses it without R_OPT).
Phases (one run_e5.sh call each, in this order): calib, aa (stock and patched fifo on a0, a1; the side that goes
first alternates by window), primary (n windows from the shrink rule, x0 upward; whole windows are cut from the end).

usage: python e5c_plan.py slices OUTDIR --chunk-from P0LOG   cut the 14 trace slices into OUTDIR/e5c/, write the
                                                 calib slice and its notes
                                                 (OUTDIR = run_e5.sh's $S/e5, so items' e5c/... paths resolve)
       python e5c_plan.py items calib|aa|primary [--n 12]
       python e5c_plan.py counts OUTDIR         the slices' scored counts (printed before the calibration run)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("fifo", "srpt", "edf", "mh_opt")
C = 0.1
WARMUP_TRACE_S = 6.0
WINDOW_TRACE_S = 60.0
N_PRIMARY = 12
N_AA = 2
X0, A0 = 2406.0, 3132.0  # first scored trace second of x0 and of a0
CALIB_TOKENS = 6909  # the amendment's target: the conversation trace's median prompt (traces/STATS.md)
LAUNCH_SH = Path(__file__).resolve().parent / "launch.sh"
CALIB_OUTPUT = 16
CALIB_VALID = 10
CALIB_ATTEMPTS = CALIB_VALID + 5  # D253 item 2: a broken repeat is re-run at most 5 times
CALIB_IDLE_S = 5.0  # D253 item 2


def window(kind: str, k: int) -> tuple[float, float]:
    a = {"x": X0, "a": A0}[kind] + WINDOW_TRACE_S * k
    return a, a + WINDOW_TRACE_S


def slice_name(kind: str, k: int) -> str:
    return f"e5c/c{C:g}_{kind}{k}.jsonl"


def slice_args(kind: str, k: int) -> list[str]:
    a, b = window(kind, k)
    start = a - WARMUP_TRACE_S
    return ["--trace", "mooncake_conversation", "--start-s", f"{start:g}", "--wall-s", f"{(b - start) / C:g}",
            "--compress", f"{C:g}", "--seed", "0", "--max-prompt", "30000"]


def configured_chunk(launch_sh: str, p0: str | None) -> tuple[int, str]:
    """The testbed's prefill chunk in tokens and where it came from (D254 item 2)."""
    m = re.search(r"--chunked-prefill-size[ =](-?\d+)", launch_sh)
    if m:
        return int(m.group(1)), "launch.sh --chunked-prefill-size"
    m = re.search(r"chunked_prefill_size=(-?\d+)", p0 or "")
    if m is None:
        raise ValueError("launch.sh sets no --chunked-prefill-size and the p0.log has no server_args "
                         "chunked_prefill_size: the configured chunk is unknown")
    return int(m.group(1)), "p0.log server_args chunked_prefill_size (launch.sh passes none: SGLang's default)"


def calib_tokens(chunk: int) -> int:
    """The smaller of the amendment's target and one chunk (chunk <= 0: SGLang does not chunk)."""
    return CALIB_TOKENS if chunk <= 0 else min(CALIB_TOKENS, chunk)


def calib_rows(tokens: int = CALIB_TOKENS) -> list[dict]:
    """Distinct rids, so prompt ids differ between repeats (replay.prompt_ids seeds by rid): no prefix-cache hit."""
    return [{"rid": f"calib_alone_{i}", "arrival_s": 0.0, "tokens": tokens, "served_tokens": tokens,
             "output": CALIB_OUTPUT, "klass": "short", "slo": 2.0} for i in range(CALIB_ATTEMPTS)]


def rotated(k: int) -> list[str]:
    return list(ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)])


def run_item(arm: str, kind: str, k: int, prefix: str = "") -> str:
    return f"run:{arm}:{prefix}c{C:g}_{kind}{k}_{arm}:{slice_name(kind, k)}"


def items(phase: str, n: int = N_PRIMARY) -> list[str]:
    if phase == "calib":
        return [f"calib:calib_e5c_alone:e5c/calib_alone.jsonl:{CALIB_ATTEMPTS}"]  # every row runs
    if phase == "aa":
        out = []
        for j in range(N_AA):
            pair = [f"stock:aa_c{C:g}_a{j}_stock:{slice_name('a', j)}", run_item("fifo", "a", j, prefix="aa_")]
            out += pair if j % 2 == 0 else pair[::-1]
        return out
    if phase == "primary":
        if not 1 <= n <= N_PRIMARY:
            raise ValueError(f"n must be in [1, {N_PRIMARY}], got {n}")
        return [run_item(arm, "x", k) for k in range(n) for arm in rotated(k)]
    raise ValueError(phase)


def counts(out: Path) -> dict:
    res = {}
    for kind, n in (("x", N_PRIMARY), ("a", N_AA)):
        for k in range(n):
            rows = [json.loads(x) for x in (out / slice_name(kind, k)).read_text().splitlines() if x.strip()]
            res[f"{kind}{k}"] = {"rows": len(rows), "scored": sum(r["arrival_s"] >= WARMUP_TRACE_S / C for r in rows),
                                 "prompt_tokens_scored": sum(r["served_tokens"] for r in rows
                                                             if r["arrival_s"] >= WARMUP_TRACE_S / C)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["slices", "items", "counts"])
    ap.add_argument("arg")
    ap.add_argument("--n", type=int, default=N_PRIMARY, help="primary windows (the shrink rule's n)")
    ap.add_argument("--chunk-from", type=Path, help="slices: a p0.log from the same launch config (server_args)")
    a = ap.parse_args()
    if a.mode == "items":
        print(" ".join(items(a.arg, a.n)))
        return
    out = Path(a.arg)
    if a.mode == "counts":
        print(json.dumps(counts(out), indent=1))
        return
    chunk, source = configured_chunk(LAUNCH_SH.read_text(), a.chunk_from.read_text(errors="replace")
                                     if a.chunk_from else None)
    for kind, n in (("x", N_PRIMARY), ("a", N_AA)):
        for k in range(n):
            p = out / slice_name(kind, k)
            p.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(ROOT / "proto/deadline/make_slice.py"), *slice_args(kind, k),
                            "--out", str(p)], check=True)
    p = out / "e5c" / "calib_alone.jsonl"
    tokens = calib_tokens(chunk)
    p.write_text("".join(json.dumps(r) + "\n" for r in calib_rows(tokens)))
    (out / "e5c" / "calib_alone.notes.json").write_text(json.dumps(
        {"calib_tokens": tokens, "target_tokens": CALIB_TOKENS, "chunked_prefill_size": chunk, "chunk_source": source,
         "chunk_from": str(a.chunk_from) if a.chunk_from else None, "rule": "min(target, one chunk), D254 item 2"},
        indent=1) + "\n")
    print(json.dumps(counts(out), indent=1))


if __name__ == "__main__":
    main()
