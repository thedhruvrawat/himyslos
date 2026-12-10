#!/usr/bin/env python3
"""D161: one line per setup and pair from diag_join.py's pair_*.join.json (medians over the 5 repeats).

Columns: Y's first token after Y's send (TTFT_Y), Y's wait from its forward end to its first KV send call (the
handoff wait), Y's forward span, X's total send time, and the same for each request alone (solo).

usage: python diag_summary.py DIAG_DIR   (holds one directory per setup)
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def summarize(f):
    rows = json.loads(f.read_text())
    by = {r["name"]: r for r in rows}
    ys = [r for r in rows if r["name"].startswith("r") and r["name"].endswith("Y")]
    xs = [r for r in rows if r["name"].startswith("r") and r["name"].endswith("X")]

    def wait(r):
        return None if r.get("send_first_t0") is None or r.get("fwd_end") is None else r["send_first_t0"] - r["fwd_end"]
    return {"pair": f.stem.replace(".join", ""),
            "ttft_Y": med(r.get("first_token") for r in ys),
            "ttft_Y_solo": (by.get("soloY") or {}).get("first_token"),
            "handoff_wait_Y": med(wait(r) for r in ys),
            "fwd_span_Y": med(r["fwd_end"] - r["fwd_start"] for r in ys if r.get("fwd_end") is not None),
            "send_s_X": med(r.get("send_s") for r in xs), "send_s_X_solo": (by.get("soloX") or {}).get("send_s"),
            "ttft_X": med(r.get("first_token") for r in xs), "ttft_X_solo": (by.get("soloX") or {}).get("first_token"),
            "runs_X": med(r.get("runs") for r in xs)}


if __name__ == "__main__":
    for d in sorted(p for p in Path(sys.argv[1]).iterdir() if p.is_dir()):
        for f in sorted(d.glob("pair_*.join.json")):
            print(d.name, json.dumps(summarize(f)))
