#!/usr/bin/env python3
"""Figure data: per-request wait from the end of its own prefill to its KV landing, testbed run (stock SGLang,
compress 0.1), as an empirical CDF for requests that met and that missed their deadline.

usage: uv run python -I analysis/report/fig_sendwait.py
Reads results/engine_e0/diag/L0_stock_c0.1/c0.1.join.json (diag_join.py output; per request fwd_end, kv_landed,
met); writes build/figdata/sendwait_{met,missed}.dat (the report prints only the medians). Testbed: one A100,
SGLang with Mooncake over loopback TCP.
"""
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "results/engine_e0/diag/L0_stock_c0.1/c0.1.join.json"


def main():
    rows = json.loads(SRC.read_text())
    out = {"met": [], "missed": []}
    for r in rows:
        if r.get("kv_landed") is None or r.get("fwd_end") is None:
            continue
        out["met" if r["met"] else "missed"].append(r["kv_landed"] - r["fwd_end"])
    for k, xs in out.items():
        xs.sort()
        n = len(xs)
        lines = [f"# testbed; {k}, n = {n}",
                 "wait_s cdf"] + [f"{x:.4f} {(i + 1) / n:.4f}" for i, x in enumerate(xs)]
        (ROOT / "build/figdata").mkdir(parents=True, exist_ok=True)
        (ROOT / f"build/figdata/sendwait_{k}.dat").write_text("\n".join(lines) + "\n")
        p10, p90 = (xs[min(n - 1, int(p * n))] for p in (0.1, 0.9))
        print(f"{k}: n {n}, median {statistics.median(xs):.3f} s, p10 {p10:.3f}, p90 {p90:.3f}, "
              f"max {xs[-1]:.3f}; share above 1 s {sum(x > 1 for x in xs) / n:.3f}")
    print(f"rows without stamps: {len(rows) - sum(len(v) for v in out.values())} of {len(rows)}")


if __name__ == "__main__":
    main()
