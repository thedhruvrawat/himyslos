#!/usr/bin/env python3
"""EXPLORATORY, POST HOC (D484 step 1). Hardware (SGLang, E9). Re-score E9 under the lateness-decay value model.

V_i = 1 if first token by the deadline; else exp(-lateness_i / (k * budget_i)); V = 0 for a request the E9 scorer
does not count as served (no first token, abort or error). k = 0 is the on-time metric (P.met).
Per window: mean V over scored requests (arrival >= 60 s). Contrast A/B: geometric mean of per-window ratios, exact
sign-flip 95% CI on the log ratios (the e5_score.contrast method, vectorized here and checked against it at k = 0).
Request sets: the windows (family.windows) and each run's refusals are read from the frozen score/e9s.json (D376);
nothing is recomputed from logs except the late-tier pick lines of mh_reorder.

usage: python analysis/exploratory/e9_decay_rescore.py   (seconds; reads about 11 MB of records)
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto" / "engine_shed"))
import e5_pilot as P  # noqa: E402
import e5_score as S  # noqa: E402
import e9s_score as E9  # noqa: E402

SCORE = ROOT / "results/engine_e5/v3/score/e9s.json"
KS = (0, 0.1, 0.25, 0.5, 1, 2, 5, 10)
ARMS = ("fifo", "fifo_late", "mh_opt", "fifo_mh", "mh_scav", "mh_reorder")
WARM = E9.WARM
PAIRS = [("fifo_late", "fifo"), ("mh_opt", "fifo"), ("fifo_mh", "fifo"), ("mh_scav", "fifo"), ("mh_reorder", "fifo"),
         ("mh_reorder", "fifo_late"), ("mh_reorder", "mh_opt"), ("mh_reorder", "mh_scav"), ("mh_scav", "fifo_late"),
         ("mh_opt", "fifo_late")]
LINE = re.compile(r"TRANSFER_ORDER (scav|pick) (.*)$")
KV = re.compile(r"(\w+)=(\S+)")


def value(r: dict, k: float) -> float:
    if k == 0:
        return float(P.met(r))
    if not E9.served(r):
        return 0.0
    late = r["first_token_s"] - r["arrival_s"] - r["slo"]
    return 1.0 if late <= 0 else math.exp(-late / (k * r["slo"]))


def signflip_ci(x, level=0.95, grid=4001):
    """Vectorized S.signflip_ci (same grid and rule)."""
    x = np.asarray(x, float)
    s = S._signs(len(x))
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return math.exp(lo), math.exp(hi)
    d = np.linspace(lo, hi, grid)
    sx, ss = s @ x, s.sum(1)
    p = np.empty(grid)
    for j in range(0, grid, 200):  # chunks keep memory near 26 MB
        dd = d[j:j + 200]
        sums = sx[:, None] - np.outer(ss, dd)  # signed sums of x - d
        p[j:j + 200] = (np.abs(sums) >= np.abs(x.sum() - len(x) * dd)[None, :] - 1e-12).mean(0)
    keep = d[p > 1 - level]
    return (math.nan, math.nan) if keep.size == 0 else (math.exp(keep.min()), math.exp(keep.max()))


def contrast(a: list[float], b: list[float]) -> dict:
    x = [math.log(u / v) for u, v in zip(a, b, strict=True)]
    lo, hi = signflip_ci(x)
    return {"gm": math.exp(float(np.mean(x))), "ci": (lo, hi), "n": len(x), "x": x}


def load_recs(d: Path) -> list[dict]:
    return [r for r in (json.loads(x) for x in (d / "replay" / "requests.jsonl").read_text().splitlines() if x.strip())
            if r["arrival_s"] >= WARM]


def late_tier(d: Path, scored_rooms: set) -> dict:
    """Late-tier (bg=1) picks of one mh_reorder run. A room is in the tier from its scav line until its pick with last=1.
    At each bg=1 pick, co-waiters are other tier rooms already entered and not yet finished; an inversion is a pick
    whose room has an earlier module deadline (more late) than some co-waiter. Readiness per room is not logged."""
    enter, dl, exit_, picks = {}, {}, {}, []
    for line in (d / "p0.log").read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        f = dict(KV.findall(m.group(2)))
        room = int(f["room"])
        if m.group(1) == "scav":
            enter.setdefault(room, float(f["now"]))
            dl[room] = float(f["deadline"])
        elif f.get("bg") == "1":
            t = float(f["now"])
            picks.append((t, room, float(f["deadline"])))
            if f.get("last") == "1":
                exit_.setdefault(room, t)
    depth, inv, deficit, pairs, inv_pairs, first_pick = [], 0, [], 0, 0, {}
    for t, room, d_r in picks:
        first_pick.setdefault(room, (t, d_r))
        if room not in scored_rooms:
            continue
        co = [q for q, e in enter.items() if q != room and e <= t and exit_.get(q, math.inf) > t]
        depth.append(len(co))
        later = [dl[q] - d_r for q in co if dl[q] > d_r]
        if later:
            inv += 1
            deficit.append(max(later))
    # pairs of scored tier rooms both waiting when the first of them got its first late-tier pick
    rooms = [q for q in first_pick if q in scored_rooms]
    for i, j in itertools.combinations(rooms, 2):
        (ti, di), (tj, dj) = first_pick[i], first_pick[j]
        if tj < ti:
            (i, ti, di), (j, tj, dj) = (j, tj, dj), (i, ti, di)
        if enter.get(j, math.inf) <= ti:  # j was in the tier when i was first served
            pairs += 1
            inv_pairs += dj > di  # i (more late) went first
    return {"picks": len(depth), "inv_picks": inv, "depth": depth, "deficit": deficit, "pairs": pairs,
            "inv_pairs": inv_pairs, "tier_rooms": len(rooms),
            "with_cowaiter": sum(1 for q in rooms if any(enter.get(o, math.inf) <= first_pick[q][0]
                                                         and exit_.get(o, math.inf) > first_pick[q][0]
                                                         for o in rooms if o != q))}


def main() -> None:
    sj = json.loads(SCORE.read_text())
    wins = sj["family"]["windows"]
    runs, bad = {}, []
    for w in wins:
        for a in ARMS:
            st = sj["runs"][f"{w}_{a}"]
            recs = load_recs(ROOT / st["dir"])
            met = sum(map(P.met, recs))
            if (met, len(recs)) != (st["met"], st["scored"]):
                bad.append(f"{w}_{a}: met/scored {met}/{len(recs)} vs stored {st['met']}/{st['scored']}")
            assert all(r["slo"] == E9.BUDGET[r["klass"]] for r in recs)
            runs[(w, a)] = {"recs": recs, "refused": bool(st["refuse"]), "dir": ROOT / st["dir"]}
    print("## Gate: per-run met/scored against e9s.json:", "all 84 match" if not bad else bad)
    if bad:
        sys.exit("gate failed")
    mv = {(w, a, k): float(np.mean([value(r, k) for r in runs[(w, a)]["recs"]])) for w in wins for a in ARMS for k in KS}
    ok = lambda w, a: not runs[(w, a)]["refused"]  # noqa: E731

    def pair(a, b, k, common=False):
        use = [w for w in wins if (all(ok(w, z) for z in ARMS) if common else ok(w, a) and ok(w, b))]
        return contrast([mv[(w, a, k)] for w in use], [mv[(w, b, k)] for w in use]) | {"wins": use}

    # gate on D376's stored contrasts
    print("\n## Gate: k=0 against stored reported contrasts")
    for name in ("fifo_late/fifo", "mh_opt/fifo", "mh_reorder/fifo", "fifo_mh/fifo_late", "mh_opt/fifo_mh"):
        a, b = name.split("/")
        c = pair(a, b, 0)
        st = sj["reported"][name]
        ref = S.signflip_ci(c["x"])
        print(f"{name}: ours {c['gm']:.4f} [{c['ci'][0]:.4f}, {c['ci'][1]:.4f}] n={c['n']}; stored {st['gm']:.4f} "
              f"[{st['ci'][0]:.4f}, {st['ci'][1]:.4f}] n={st.get('n', len(st['log_ratios']))}; S.signflip_ci {ref[0]:.4f}, {ref[1]:.4f}")
        if abs(c["gm"] - st["gm"]) > 1e-9 or max(abs(c["ci"][i] - st["ci"][i]) for i in (0, 1)) > 1e-9 \
                or c["n"] != st.get("n", len(st["log_ratios"])):
            sys.exit("k=0 gate failed")

    print("\n## Mean V per request (mean over the arm's unrefused windows)")
    print("| arm | n | " + " | ".join(f"k={k}" for k in KS) + " |\n|---|---|" + "---|" * len(KS))
    for a in ARMS:
        use = [w for w in wins if ok(w, a)]
        print(f"| {a} | {len(use)} | " + " | ".join(f"{np.mean([mv[(w, a, k)] for w in use]):.3f}" for k in KS) + " |")

    for common in (False, True):
        lab = "13 windows common to all arms (d2 out)" if common else "windows where both runs are unrefused"
        print(f"\n## Ratio to fifo, gm [95% exact sign-flip CI], {lab}")
        print("| arm/fifo | n | " + " | ".join(f"k={k}" for k in KS) + " |\n|---|---|" + "---|" * len(KS))
        for a in ARMS[1:]:
            cs = [pair(a, "fifo", k, common) for k in KS]
            print(f"| {a} | {cs[0]['n']} | " + " | ".join(f"{c['gm']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]"
                                                         for c in cs) + " |")

    print("\n## Rank by mean V on the 13 common windows (1 = best)")
    com = [w for w in wins if all(ok(w, z) for z in ARMS)]
    print("| k | ranking |\n|---|---|")
    for k in KS:
        m = {a: np.mean([mv[(w, a, k)] for w in com]) for a in ARMS}
        print(f"| {k} | " + " > ".join(f"{a} ({m[a]:.3f})" for a in sorted(ARMS, key=lambda z: -m[z])) + " |")

    print("\n## Direct paired contrasts (both-unrefused windows), gm [CI]; unadjusted")
    print("| contrast | n | " + " | ".join(f"k={k}" for k in KS) + " |\n|---|---|" + "---|" * len(KS))
    for a, b in PAIRS[5:]:
        cs = [pair(a, b, k) for k in KS]
        print(f"| {a}/{b} | {cs[0]['n']} | " + " | ".join(f"{c['gm']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]"
                                                         for c in cs) + " |")

    print("\n## Per arm, pooled over unrefused windows: late answers, lateness (s), failed/dropped")
    print("| arm | scored | on time | served late | lateness p50 | p90 | p99 | max | not served (V=0) | "
          "first token but abort/error |\n|---|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        rs = [r for w in wins if ok(w, a) for r in runs[(w, a)]["recs"]]
        lat = [r["first_token_s"] - r["arrival_s"] - r["slo"] for r in rs if E9.served(r) and not P.met(r)]
        ns = sum(not E9.served(r) for r in rs)
        ftx = sum(r["first_token_s"] is not None and not E9.served(r) for r in rs)
        print(f"| {a} | {len(rs)} | {sum(map(P.met, rs)) / len(rs):.3f} | {len(lat) / len(rs):.3f} | "
              f"{E9.pct(lat, 50):.2f} | {E9.pct(lat, 90):.2f} | {E9.pct(lat, 99):.2f} | {max(lat):.2f} | "
              f"{ns / len(rs):.3f} ({ns}) | {ftx} |")
    # cross-check per-run late tails against stored
    worst = 0.0
    for w in wins:
        for a in ARMS:
            rs = runs[(w, a)]["recs"]
            lat = [r["first_token_s"] - r["arrival_s"] - r["slo"] for r in rs if E9.served(r) and not P.met(r)]
            st = sj["runs"][f"{w}_{a}"]["late_tail"]
            if lat:
                worst = max(worst, abs(E9.pct(lat, 50) - st["p50"]), abs(E9.pct(lat, 99) - st["p99"]))
            assert len(lat) == st["n"]
    print(f"\nCross-check: per-run late_tail n equal to e9s.json for all runs; max |p50/p99 diff| = {worst:.2e} s")

    print("\n## mh_reorder late tier (bg=1 picks, scored rooms, 13 unrefused windows)")
    tot = {"picks": 0, "inv_picks": 0, "pairs": 0, "inv_pairs": 0, "tier_rooms": 0, "with_cowaiter": 0}
    depth, deficit = [], []
    for w in wins:
        if not ok(w, "mh_reorder"):
            continue
        rooms = {int(r["room"]) for r in runs[(w, "mh_reorder")]["recs"] if r.get("room") is not None}
        lt = late_tier(runs[(w, "mh_reorder")]["dir"], rooms)
        for key in tot:
            tot[key] += lt[key]
        depth += lt["depth"]
        deficit += lt["deficit"]
    print(f"late-tier rooms {tot['tier_rooms']}; with a co-waiter at their first late pick {tot['with_cowaiter']}")
    print(f"late-tier picks {tot['picks']}; co-waiters per pick p50 {E9.pct(depth, 50)}, p90 {E9.pct(depth, 90)}, "
          f"max {max(depth)}; share of picks with zero co-waiters {np.mean(np.array(depth) == 0):.3f}")
    print(f"picks with a less-late co-waiter passed over: {tot['inv_picks']} ({tot['inv_picks'] / tot['picks']:.3f})"
          f"; deadline gap to the least-late co-waiter p50 {E9.pct(deficit, 50):.2f} s, p90 {E9.pct(deficit, 90):.2f} s")
    print(f"co-waiting room pairs {tot['pairs']}; more-late served first {tot['inv_pairs']} "
          f"({tot['inv_pairs'] / max(tot['pairs'], 1):.3f})")


if __name__ == "__main__":
    main()
