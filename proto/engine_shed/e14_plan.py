#!/usr/bin/env python3
"""E14 design numbers (docs/explore/E14_PLAN.md v0.3).

Every number the plan freezes is computed here from traces/processed, never typed by hand:
- the class cut-points of azure2023_conv (section 3): LONG = the integer c minimising |share(tokens < c) - 0.79|,
  VERY_LONG = the integer c minimising |share(tokens >= c) - 0.03|, over the whole trace, ties to the smaller c
  (E13's mix was about 79% short, 18% long, 3% very_long; names and budgets 2, 6 and 10 s unchanged);
- the 97 disjoint windows w_j = trace [36 j, 36 j + 36), j = 0 to 96; held out for calibration c1 to c4 = w_6, w_30,
  w_54, w_78; the 93 others are design windows, run in the order numpy.random.default_rng(14).permutation;
- the arm order of window j's block: default_rng(1400 + j).permutation(ARMS);
- the load-grid anchor c0 = E13's compress (0.0772, host2) x (mooncake_toolagent served prompt tokens per trace
  second over E13's e0 to e35 span) / (azure2023_conv's over the whole trace); grid = c0 x 1.25^j, j = -3 to 3, at 3
  significant figures;
- the host lists, fixed now: the design order dealt alternately to host1 (positions 0, 2, 4, ...) and host3
  (1, 3, 5, ...), the two gio-dec10 hosts. Arming is per host and never moves a window: a host runs its own list in
  order, truncated to its capacity B_h = floor((END - t_h - 6 L_h) / (3 L_h)) blocks. A host that is dropped before
  it arms (model, load or binding check failed, or never up) gives its whole list to one adopter, named at the
  adopter's arming (--adopt): the adopter's list is its own followed by the adopted one. host2 has no own list and
  may only adopt. A window is therefore in at most one armed list.

usage: python proto/engine_shed/e14_plan.py [--json OUT]               (the frozen design numbers)
       python proto/engine_shed/e14_plan.py --arm HOST START_UTC L_HOURS [--adopt HOST] [--prior ARMED.json ...] \
           --set compress=C demote_rate=ewma|ropt decode_step_s=S ewma_init_bps=B r_opt_bps=R --out ARMED.json
START_UTC needs an explicit offset (+00:00). --prior: every armed list already logged; overlaps are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRACE = "azure2023_conv"
ARMS = ("fifo", "srpt_cap", "cascade")
WIN_S, NWIN, WARM_S = 36.0, 97, 6.0
HELD_OUT = {"c1": 6, "c2": 30, "c3": 54, "c4": 78}
ORDER_SEED, BLOCK_SEED0 = 14, 1400
SHORT_SHARE, VLONG_SHARE = 0.79, 0.03
E13_COMPRESS = 0.0772  # host2's chosen E13 compress (docs/STATUS.md, calibration line)
E13_SPAN = (600.0, 600.0 + 60.0 * 35 + 36.0)  # e0 start to e35 end
MAX_PROMPT = 30000  # E13's clip; azure2023_conv's longest prompt is far below it
GRID_J = range(-3, 4)
END_UTC = "2026-12-12T00:00:00+00:00"  # every run ends by then (fixed 2026-12-10)
HOSTS = ("host1", "host3")  # own lists, dealt alternately
ADOPTERS = HOSTS + ("host2",)
RESERVE_L = 6  # E13's reserve: reruns and slack, in run lengths


def sig3(x: float) -> float:
    return float(f"{x:.3g}")


def cut_points(tokens) -> tuple[int, int]:
    t = np.sort(np.asarray(tokens, dtype=np.int64))
    cand = np.unique(np.append(t, t[-1] + 1))  # share(tokens < c) changes only at a token value
    below = np.searchsorted(t, cand, side="left") / len(t)  # share(tokens < c)
    lo = int(cand[np.argmin(np.abs(below - SHORT_SHARE))])  # argmin takes the first, the smaller c
    hi = int(cand[np.argmin(np.abs((1.0 - below) - VLONG_SHARE))])
    if not 0 < lo < hi:
        raise ValueError(f"cut-points {lo}, {hi} are not 0 < LONG < VERY_LONG")
    return lo, hi


def windows(t_max: float) -> dict:
    if WIN_S * NWIN > t_max:
        raise ValueError(f"{NWIN} windows of {WIN_S} s do not fit a trace of {t_max} s")
    held = set(HELD_OUT.values())
    design = [j for j in range(NWIN) if j not in held]
    order = [design[i] for i in np.random.default_rng(ORDER_SEED).permutation(len(design))]
    return {"held_out": dict(HELD_OUT), "design_order": order}


def arm_order(j: int) -> list[str]:
    return [ARMS[i] for i in np.random.default_rng(BLOCK_SEED0 + j).permutation(len(ARMS))]


def capacity(t_start: float, L_h: float, end: float) -> int:
    if L_h <= 0:
        raise ValueError("L must be positive")
    return max(0, math.floor((end - t_start - RESERVE_L * L_h * 3600) / (len(ARMS) * L_h * 3600)))


def host_lists(order: list[int]) -> dict[str, list[int]]:
    return {h: order[k::len(HOSTS)] for k, h in enumerate(HOSTS)}


def design_numbers() -> dict:
    sys.path.insert(0, str(ROOT / "sim"))
    from kvsim.workload import _prepare
    pr = _prepare()
    df, _ = pr.read_processed(TRACE)
    tok, t = df["input_tokens"].to_numpy(np.int64), df["arrival_s"].to_numpy(float)
    lo, hi = cut_points(tok)
    w = windows(float(t.max()))
    mix = [float((tok < lo).mean()), float(((tok >= lo) & (tok < hi)).mean()), float((tok >= hi).mean())]
    per = []
    for j in range(NWIN):
        m = (t >= WIN_S * j + WARM_S) & (t < WIN_S * (j + 1))
        per.append({"j": j, "scored": int(m.sum()), "short": int((m & (tok < lo)).sum()),
                    "long": int((m & (tok >= lo) & (tok < hi)).sum()), "very_long": int((m & (tok >= hi)).sum())})
    ta, _ = pr.read_processed("mooncake_toolagent")
    tt, tk = ta["arrival_s"].to_numpy(float), ta["input_tokens"].to_numpy(np.int64)
    span = (tt >= E13_SPAN[0]) & (tt < E13_SPAN[1])
    rate_ta = float(np.minimum(tk[span], MAX_PROMPT).sum() / (E13_SPAN[1] - E13_SPAN[0]))
    rate_az = float(np.minimum(tok[t < WIN_S * NWIN], MAX_PROMPT).sum() / (WIN_S * NWIN))  # the 97 windows
    c0 = E13_COMPRESS * rate_ta / rate_az
    scored = [p["scored"] for p in per if p["j"] in w["design_order"]]
    sc = [p["scored"] for p in per]
    parquet = ROOT / "traces" / "processed" / f"{TRACE}.parquet"
    held_all = {}
    for name, j in HELD_OUT.items():  # every row of the slice (alone run A picks from these, warm-up included)
        m = (t >= WIN_S * j) & (t < WIN_S * (j + 1))
        held_all[name] = {"rows": int(m.sum()), "short": int((m & (tok < lo)).sum()),
                          "long": int((m & (tok >= lo) & (tok < hi)).sum()), "very_long": int((m & (tok >= hi)).sum())}
    lists = host_lists(w["design_order"])
    return {
        "trace": TRACE, "parquet_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        "requests": len(tok), "t_max_s": float(t.max()), "max_prompt_tokens": int(tok.max()),
        "class_cuts": [lo, hi], "class_mix_whole_trace": mix,
        "windows": NWIN, "held_out": w["held_out"], "design_order": w["design_order"],
        "arm_orders": {j: arm_order(j) for j in w["design_order"]},
        "scored_per_window_design": {"min": min(scored), "median": float(np.median(scored)), "max": max(scored)},
        "scored_per_window_all": {"min": min(sc), "median": float(np.median(sc)), "max": max(sc)},
        "per_window": per,
        "served_tok_per_trace_s": {"mooncake_toolagent_e13_span": rate_ta, TRACE: rate_az},
        "grid_anchor_c0": c0, "grid": [sig3(c0 * 1.25 ** j) for j in GRID_J],
        "wall_s_at_c0": WIN_S / c0,
        "share_at_least_8192_tokens": float((tok >= 8192).mean()),
        "share_over_4096_tokens": float((tok > 4096).mean()),  # more than one chunk at E13's chunked_prefill_size
        "mass_points": {"share_1310_to_1319": float(((tok >= 1310) & (tok < 1320)).mean()),
                        "share_4080_to_4096": float(((tok >= 4080) & (tok <= 4096)).mean())},
        "held_out_rows": held_all, "host_lists": lists,
        "sizing_placeholder": [sizing_example(lists, L) for L in (0.06, 0.17, 0.30)],
        "sign_test_min_wins": {n: sign_min_wins(n) for n in (12, 20, 30, 40, 62, 93)},
    }


def sizing_example(lists: dict[str, list[int]], L_h: float, calib_h: float = 4.2,
                   start_utc: str = "2026-12-10T18:00:00+00:00") -> dict:
    """Section 7: each host starts calibrating at start_utc (the latest start) and runs blocks after calib_h hours."""
    end = datetime.fromisoformat(END_UTC).timestamp()
    cap = capacity(datetime.fromisoformat(start_utc).timestamp() + calib_h * 3600, L_h, end)
    both = sum(min(len(v), cap) for v in lists.values())
    return {"L_h": L_h, "calib_h": calib_h, "calib_start_utc": start_utc, "end_utc": END_UTC,
            "blocks_per_host": cap, "N_both_hosts": both,
            "N_one_host_adopting": min(sum(map(len, lists.values())), cap)}


def sign_min_wins(n: int, alpha: float = 0.05) -> int | None:
    """Smallest W with P(Bin(n, 1/2) >= W) < alpha (one-sided exact sign test)."""
    from scipy.stats import binom
    for w in range(n + 1):
        if binom.sf(w - 1, n, 0.5) < alpha:
            return w
    return None


SETTINGS = ("compress", "demote_rate", "decode_step_s", "ewma_init_bps", "r_opt_bps")  # per host, from calibration


def utc_ts(text: str) -> float:
    """A START_UTC with an explicit offset; a naive time would be read in the laptop's zone (review M5)."""
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise ValueError(f"START_UTC {text!r} has no UTC offset (write it as ...+00:00)")
    return t.timestamp()


def armed_list(host: str, t_start: float, L_h: float, adopt: str | None = None, order=None, prior=(),
               settings: dict | None = None) -> dict:
    """One host's armed list. prior: the armed lists already logged; any overlap with them, an adoption of a host
    that armed its own list, or a second adoption of one host is refused (review M2)."""
    if host not in ADOPTERS:
        raise ValueError(f"unknown host {host!r}")
    if adopt is not None and (adopt not in HOSTS or adopt == host):
        raise ValueError(f"{host} cannot adopt {adopt!r}")
    if host not in HOSTS and adopt is None:
        raise ValueError(f"{host} has no own list; it may only adopt a dropped host's list")
    for pr in prior:
        if pr["host"] == host:
            raise ValueError(f"{host} already has an armed list")
        if adopt is not None and adopt in (pr["host"], pr.get("adopted")):
            raise ValueError(f"{adopt} already armed or adopted; it cannot be adopted again")
        if host in HOSTS and pr.get("adopted") == host:
            raise ValueError(f"{host}'s list was adopted by {pr['host']}; {host} cannot arm it")
    settings = settings or {}
    if set(settings) - set(SETTINGS):
        raise ValueError(f"unknown settings {sorted(set(settings) - set(SETTINGS))}")
    if settings.get("demote_rate") not in (None, "ewma", "ropt"):
        raise ValueError("demote_rate must be ewma or ropt (the host's cascade tuning winner)")
    lists = host_lists(order if order is not None else windows(WIN_S * NWIN)["design_order"])
    want = lists.get(host, []) + (lists[adopt] if adopt else [])
    taken = {b["window"] for pr in prior for b in pr["blocks"]}
    if taken & set(want):
        raise ValueError(f"windows {sorted(taken & set(want))} are already in another armed list")
    cap = capacity(t_start, L_h, datetime.fromisoformat(END_UTC).timestamp())
    got = want[:cap]
    blocks = [{"window": j, "start_s": WIN_S * j, "host": host, "arm_order": arm_order(j),
               "block_seed": BLOCK_SEED0 + j} for j in got]
    return {"plan": "E14_PLAN v0.3", "end_utc": END_UTC, "host": host, "adopted": adopt, "t_start_unix": t_start,
            "L_h": L_h, "capacity_blocks": cap, "listed": len(want), "N_host": len(got), "settings": settings,
            "unrun_listed": want[cap:], "blocks": blocks}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path)
    ap.add_argument("--arm", nargs=3, metavar=("HOST", "START_UTC", "L_HOURS"))
    ap.add_argument("--adopt", metavar="HOST")
    ap.add_argument("--prior", nargs="*", type=Path, default=[], help="armed lists already logged")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help=f"host settings: {', '.join(SETTINGS)}")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.arm:
        h, st, L = a.arm
        settings = dict(x.split("=", 1) for x in a.set)
        if set(SETTINGS) - set(settings):
            ap.error(f"--set needs every host setting: missing {sorted(set(SETTINGS) - set(settings))}")
        out = armed_list(h, utc_ts(st), float(L), a.adopt, prior=[json.loads(x.read_text()) for x in a.prior],
                         settings=settings)
        text = json.dumps(out, indent=1, sort_keys=True) + "\n"
        if a.out:
            a.out.write_text(text)
        sha = hashlib.sha256(text.encode()).hexdigest()
        print(f"{h}: N_host {out['N_host']} of {out['listed']} listed; sha256 {sha}")
        return
    d = design_numbers()
    text = json.dumps(d, indent=1, sort_keys=True) + "\n"
    if a.json:
        a.json.write_text(text)
    print(json.dumps({k: d[k] for k in ("parquet_sha256", "class_cuts", "class_mix_whole_trace", "held_out",
                                        "held_out_rows", "share_at_least_8192_tokens", "share_over_4096_tokens",
                                        "mass_points",
                                        "scored_per_window_design", "served_tok_per_trace_s", "grid_anchor_c0",
                                        "grid", "wall_s_at_c0", "sizing_placeholder", "sign_test_min_wins")},
                     indent=1))
    print("design_order", d["design_order"])


if __name__ == "__main__":
    main()
