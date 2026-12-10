"""Requests from the processed traces: window, time compression, tick jitter, KV size and SLO classes.

from_frame works on any DataFrame with arrival_s (or tick_lo_s and tick_hi_s for tick-quantized traces) and
input_tokens, so tests need no trace files. from_trace reads traces/processed through traces/prepare.py.

- Window [start_s, end_s) of the trace's own clock, shifted to start at 0; replicates use disjoint windows.
- compress > 1 divides arrival times, raising the offered load by that factor (the goodput bisection).
- Every trace with tick columns gets seeded uniform jitter inside each timestamp's tick (D8): 3 s for Mooncake,
  its timestamp unit (1 ms, 0.1 us, 1 s) for the others.
- kv_bits = 8 x (input_tokens x kv_bytes_per_token + fixed_bytes); fixed_bytes is a hybrid model's recurrent state.
- output: output_tokens when the frame has them (kvsim.handoff), else 0.
- classes: (name, ttft_budget_s, min_tokens) rows. A request takes the last row whose min_tokens it reaches, so the
  rows go from short to long prompts (for example interactive, then long-context).
"""
import importlib.util
import pathlib

import numpy as np

from kvsim.compute import Request

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _prepare():
    spec = importlib.util.spec_from_file_location("prepare", ROOT / "traces" / "prepare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def from_frame(df, kv_bytes_per_token, classes, start_s=0.0, end_s=float("inf"), compress=1.0, seed=0,
               fixed_bytes=0, jitter=True):
    if compress <= 0:
        raise ValueError("compress must be positive")
    if jitter and "tick_lo_s" in df and "tick_hi_s" in df:
        lo, hi = df["tick_lo_s"].to_numpy(dtype=float), df["tick_hi_s"].to_numpy(dtype=float)
        t = lo + (hi - lo) * np.random.default_rng(seed).random(len(df))
    else:
        t = df["arrival_s"].to_numpy(dtype=float)
    tokens = df["input_tokens"].to_numpy(dtype=np.int64)
    outputs = (df["output_tokens"].to_numpy(dtype=np.int64) if "output_tokens" in df
               else np.zeros(len(df), dtype=np.int64))
    keep = (t >= start_s) & (t < end_s)
    order = np.argsort(t[keep], kind="stable")
    t, tokens, outputs = (t[keep][order] - start_s) / compress, tokens[keep][order], outputs[keep][order]
    bounds = sorted(classes, key=lambda c: c[2])
    if not bounds or bounds[0][2] > 0:
        raise ValueError("classes need a row with min_tokens 0, so every request has a class")
    out = []
    for i, (a, n, o) in enumerate(zip(t, tokens, outputs, strict=True)):
        name, slo, _ = next(c for c in reversed(bounds) if n >= c[2])
        out.append(Request(i, float(a), int(n), name, float(slo), 8.0 * (int(n) * kv_bytes_per_token + fixed_bytes),
                           output=max(int(o), 0)))
    return out


def from_trace(name, kv_bytes_per_token, classes, **kw):
    """Requests from traces/processed/<name>.parquet (run make traces first)."""
    df, _meta = _prepare().read_processed(name)
    return from_frame(df, kv_bytes_per_token, classes, **kw)
