#!/usr/bin/env python3
"""EXPLORATORY scorer for the background-order screen (D334, fixed by D335, D336 and D337), written before any run.

usage: python -I analysis/exploratory/e5twin_scav_score.py results/e5twin_scav/<run_id>

Reads cells.csv and lateness.csv from e5twin_scav.py. Pooled over x0 to x11, per arm:
- on-time share = sum met / sum scored;
- served-within-cap share = sum served within (1 + g) x slo / sum scored, for g = 1 and 2 (an mh_scav arm's own cap
  is its G);
- victims' served share = victims served / victims (victims: every request the scheme handled, moved to the
  background or failed at its cap, the same at every G; D336 B1, D337 N1);
- lateness of served misses, p50/p90/p99 by numpy.percentile (linear), 0.0 when there is none, and the count of
  failed requests (descriptive only; no rule reads them, D337 N2).
The rule (D334 as fixed by D336 and D337), for each G in {1, 2} over that G's four arms:
- eligible: on-time share >= mh_opt's - 0.01;
- the best served-within-cap share among eligible arms; every arm within 0.01 of it ties; ties go to the simpler
  order (arrival, cap, srpt, mh), so oldest first wins any tie (D337 N2);
- with no eligible arm: the highest on-time share (exact ties by simplicity), and its cost against mh_opt.
G = the smallest of {1, 2} whose chosen arm has a victims' served share of at least 0.5; if neither, G = 2, with the
limit stated. G is a convenience choice guided by the twin, not a screened result (D337 N1). Shares are exact
fractions of integer counts.
Refusals: a missing, extra or duplicate (window, arm) cell; a lateness row outside x0 to x11 or the known arms; a
chosen arm with no scored victim.
Writes scav_score.json next to the inputs and prints the table.
"""
import csv
import hashlib
import json
import pathlib
import sys
from fractions import Fraction

import numpy as np

ORDERS = ("arrival", "cap", "srpt", "mh")
GS = (1, 2)
CANDIDATES = [f"mh_scav_{o}_g{g}" for o in ORDERS for g in GS]
SIMPLICITY = {f"mh_scav_{o}_g{g}": (i, g) for i, o in enumerate(ORDERS) for g in GS}
REFS = ("fifo", "mh_opt")
ARMS = (*REFS, *CANDIDATES)
WINDOWS = [f"x{k}" for k in range(12)]
POINT = Fraction(1, 100)
VICTIM_BAR = Fraction(1, 2)  # D336 B1


def g_of(arm):
    return int(arm.rsplit("_g", 1)[1])


def arms_at(g):
    return [f"mh_scav_{o}_g{g}" for o in ORDERS]


def _pct(xs):
    return {q: float(np.percentile(xs, q)) if len(xs) else 0.0 for q in (50, 90, 99)}


def table(cells, lateness):
    """Per-arm pooled counts, shares and lateness percentiles; checks every (window, arm) cell is present once and
    every lateness row names a screen window and arm."""
    seen = {(c["window"], c["arm"]) for c in cells}
    want = {(w, a) for w in WINDOWS for a in ARMS}
    if len(seen) != len(cells) or seen != want:
        raise SystemExit(f"cells: missing {sorted(want - seen)[:5]}, extra {sorted(seen - want)[:5]}, "
                         f"duplicates {len(cells) - len(seen)}")
    bad = sorted({(x["window"], x["arm"]) for x in lateness} - want)
    if bad:
        raise SystemExit(f"lateness: rows outside the screen's windows or arms {bad[:5]}")
    out = {}
    for arm in ARMS:
        cs = [c for c in cells if c["arm"] == arm]
        scored, met = sum(int(c["scored"]) for c in cs), sum(int(c["met"]) for c in cs)
        vic, vic_s = sum(int(c["victims"]) for c in cs), sum(int(c["victims_served"]) for c in cs)
        rows = [x for x in lateness if x["arm"] == arm]
        served_late = [float(x["lateness_s"]) for x in rows if x["failed"] == "0"]
        row = {"scored": scored, "met": met, "on_time": Fraction(met, scored), "victims": vic,
               "victims_served": vic_s, "victims_served_share": Fraction(vic_s, vic) if vic else None}
        for g in GS:
            row[f"within_g{g}"] = Fraction(sum(int(c[f"served_within_g{g}"]) for c in cs), scored)
        row["late_n"] = len(served_late)
        for q, v in _pct(served_late).items():
            row[f"late_p{q}_s"] = v
        if arm in CANDIDATES:
            row["within_cap"] = row[f"within_g{g_of(arm)}"]
            row["failed_at_cap_n"] = sum(x["failed"] == "1" for x in rows)
        out[arm] = row
    return out


def select(t, g):
    """D334's order rule over the four arms at G = g; returns (pick, eligible list, fallback flag, on-time cost)."""
    floor = t["mh_opt"]["on_time"] - POINT
    arms = arms_at(g)
    elig = [a for a in arms if t[a]["on_time"] >= floor]
    if elig:
        best = max(t[a]["within_cap"] for a in elig)
        tied = [a for a in elig if t[a]["within_cap"] >= best - POINT]
        return min(tied, key=lambda a: SIMPLICITY[a]), elig, False, None
    top = max(t[a]["on_time"] for a in arms)
    pick = min((a for a in arms if t[a]["on_time"] == top), key=lambda a: SIMPLICITY[a])
    return pick, elig, True, float(t["mh_opt"]["on_time"] - top)


def choose(t):
    """D336: the order pick at each G, then G = the smallest with a victims' served share >= 0.5, else 2."""
    per_g = {}
    for g in GS:
        pick, elig, fb, cost = select(t, g)
        share = t[pick]["victims_served_share"]
        if share is None:
            raise SystemExit(f"{pick}: no scored victim, so the victims' served share is undefined")
        per_g[g] = {"pick": pick, "eligible": elig, "fallback": fb, "fallback_on_time_cost": cost,
                    "victims_served_share": share, "meets_bar": share >= VICTIM_BAR}
    g = next((g for g in GS if per_g[g]["meets_bar"]), None)
    return {"G": g or 2, "pick": per_g[g or 2]["pick"], "bar_met": g is not None, "per_G": per_g}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _plain(v):
    return float(v) if isinstance(v, Fraction) else v


def main(run_dir):
    run = pathlib.Path(run_dir)
    t = table(read(run / "cells.csv"), read(run / "lateness.csv"))
    ch = choose(t)
    js = {"label": "exploratory, simulation (kvsim twin), D334/D336/D337 background-order screen; the order is "
                   "a ranking, G a convenience choice; not evidence",
          "scorer_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
          "inputs_sha256": {n: hashlib.sha256((run / n).read_bytes()).hexdigest()
                            for n in ("cells.csv", "lateness.csv")},
          "G": ch["G"], "pick": ch["pick"], "order": ch["pick"].split("_")[2], "victim_bar_met": ch["bar_met"],
          "limit": None if ch["bar_met"] else "neither G reaches a victims' served share of 0.5; G = 2",
          "per_G": {str(g): {k: ([*v] if isinstance(v, list) else _plain(v)) for k, v in r.items()}
                    for g, r in ch["per_G"].items()},
          "arms": {a: {k: _plain(v) for k, v in r.items()} for a, r in t.items()}}
    (run / "scav_score.json").write_text(json.dumps(js, indent=1))
    for a, r in t.items():
        vs = r["victims_served_share"]
        print(f"{a:20s} on_time {float(r['on_time']):.4f} within_g1 {float(r['within_g1']):.4f} "
              f"within_g2 {float(r['within_g2']):.4f} victims {r['victims']} served "
              f"{'-' if vs is None else f'{float(vs):.3f}'} late p50/p90/p99 {r['late_p50_s']:.2f}/"
              f"{r['late_p90_s']:.2f}/{r['late_p99_s']:.2f} s"
              + (f" failed at cap {r['failed_at_cap_n']}" if "failed_at_cap_n" in r else ""))
    for g, r in ch["per_G"].items():
        print(f"G = {g}: pick {r['pick']}, victims' served share {float(r['victims_served_share']):.3f}, "
              f"eligible {len(r['eligible'])}, fallback {r['fallback']}")
    print(f"chosen: G = {ch['G']}, {ch['pick']}" + ("" if ch["bar_met"] else " (limit: neither G reaches 0.5)"))


if __name__ == "__main__":
    main(sys.argv[1])
