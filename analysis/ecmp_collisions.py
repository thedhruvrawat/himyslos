#!/usr/bin/env python3
"""Exact ECMP collision loss for n equal flows hashed uniformly onto P equal paths.

With counts (N_1..N_P) ~ Multinomial(n, 1/P), P(max <= k) = W_k / P^n, where W_k counts assignments of n labeled
flows to P paths with at most k flows per path (integer DP: f_b(m) = sum_j C(m, j) f_{b-1}(m - j), j <= k).
E[max] = sum_{k >= 0} (1 - P(max <= k)). If n equal flows start together and the most loaded path finishes last,
the fabric delivers a fraction (n / P) / E[max] of pooled capacity. Analysis, exact arithmetic, no simulation.

usage: uv run python -I analysis/ecmp_collisions.py [--out results/phase2_ecmp]
Writes results/<out>/<run_id>/summary.md, summary.csv and run.json, and prints the table.
"""
import argparse
import csv
import datetime as dt
import json
import math
import pathlib
import platform
import subprocess
import sys
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[1]
FLOWS = (2, 4, 8, 16, 32, 64)
PATHS = (2, 4, 8, 16)


def count_at_most(n, paths, k):
    """Assignments of n labeled flows to `paths` paths with every path holding at most k flows."""
    f = [1] + [0] * n  # zero paths so far: only m = 0 possible
    for _ in range(paths):
        g = [0] * (n + 1)
        for m in range(n + 1):
            g[m] = sum(math.comb(m, j) * f[m - j] for j in range(min(k, m) + 1))
        f = g
    return f[n]


def expected_max(n, paths):
    total = paths ** n
    return sum(1 - Fraction(count_at_most(n, paths, k), total) for k in range(n))


def run_record(out, args):
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"command": " ".join(sys.argv), "args": vars(args), "commit": git("rev-parse", "HEAD"),
            "dirty_files": [ln[3:] for ln in git("status", "--porcelain", "--untracked-files=no").splitlines()
                            if ln[3:] not in ("traces/MANIFEST.md", "traces/STATS.md")], "host": platform.node(),
            "python": platform.python_version(), "time": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "out": str(out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="results/phase2_ecmp")
    args = ap.parse_args()
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ROOT / args.out / run_id
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in FLOWS:
        for p in PATHS:
            em = expected_max(n, p)
            share = 1 - (1 - Fraction(1, p)) ** (n - 1)  # chance a given flow shares its path with another
            rows.append({"flows": n, "paths": p, "mean_per_path": n / p, "expected_max": float(em),
                         "efficiency": float(Fraction(n, p) / em), "p_share_path": float(share)})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# ECMP collisions: n equal flows on P equal paths (analysis, exact)", "",
             "Efficiency = (n/P) / E[max load]: the share of pooled capacity that synchronized equal flows get when "
             "the most loaded path finishes last. p_share = chance a given flow shares its path with another.", "",
             "| Flows n | Paths P | Mean per path | E[max] | Efficiency | p_share |", "|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['flows']} | {r['paths']} | {r['mean_per_path']:.2f} | {r['expected_max']:.3f} | "
              f"{r['efficiency']:.3f} | {r['p_share_path']:.3f} |" for r in rows]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "run.json").write_text(json.dumps(run_record(out, args), indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
