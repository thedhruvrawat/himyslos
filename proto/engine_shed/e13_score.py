#!/usr/bin/env python3
"""E13 scorer (docs/explore/E13_PLAN.md v0.5 FROZEN, sha256 0a9499e7...; sections 3, 6 to 10). Hardware data only.
Proof of concept; lab-engineer review and a hash pin before any use.

Run directories are E9's (run_e5.sh): <root>/<name>/{p0.log, d0.log, replay/requests.jsonl, replay/run.json,
replay_exit.txt, timing_*.json} plus <name>/e13_arm.json from run_e13.sh. The arm and host come from e13_arm.json,
never from the name. The window comes from run.json's slice_meta.start_s: e_k starts at trace second 600 + 60 k,
k = 0 to 47 (section 3); primary e0 to e35, subset L e36 to e41, subset M e42 to e47. Calibration windows (c3 and c4
start at 420 and 540) feed only the demote-tuning report; any other start is refused. Warm-up: arrival_s < 6 / compress
(slice_meta.compress).

Arms are run_e13.sh's: fifo, srpt_cap, hf, demote, cascade, niyama and capdrop in design windows; the tuning arms
demote_arr and demote_ropt only in c3 and c4 (reported). demote, cascade, niyama and capdrop must share one
rate_source (ewma or ropt, the tuning winner; section 5). calib runs are skipped.

Refusals (section 9's infrastructure and configuration causes, decided without any arm's outcome): no or bad
e13_arm.json; its name or slice sha256 disagreeing with the directory or run.json; no requests.jsonl; a missing server
log or more than one PID in one; replay_exit.txt missing or not 0 (client crash); the p0.log config line missing or
disagreeing with e13_arm.json or the arm table; a window nokey count above 0 (a configuration error or a code bug,
section 9: either way not scorable); no send line; an mh_fail line on a never-drop arm; a record whose slo is not its
class budget; an audited arm (hf, srpt_cap, the mh_scav arms) whose verdict from e13_audit.py is not ok or is missing
(fail closed, D498). The audit itself lives in e13_audit.py (independent of the module's author); this scorer only
reads its verdicts: each run's e13_audit.json (the auditor's --json output), or a JSON object {run name: true or
false} given with --audit. A run with no verdict is refused (and listed in audit_missing).
Arm-caused failures (module drops, client closes, client timeouts, engine errors) stay in with V = 0. A client close
(amendment A1, D498 B2) is a request whose decode leg the client closed at last arrival + 4 x max budget
(closed_at_end, no first token, no error): client_close, not engine_error. A run under --rerun replaces a
refused or missing original, once. Repeat runs are never rerun (D501 ruling 3): a refused repeat stays missing, and
drift uses the repeats that exist.

Calibration and parity (D501). The demote form is the c3/c4 tuning winner (section 4 step 6), recomputed from the
tuning runs on host2 and checked against host2's calib_summary.json (--calib-summary, required on the CLI): a
disagreement, or no recomputable winner, is refused (ruling 1). --armed's per-host demote_rate is checked against it.
Design-window demote, cascade, niyama and capdrop runs with another rate_source are refused (SN1). Per host one
decode_step_s, one ewma_init_bps where set and one mh_rate_bps where set; differing runs are refused by name, against
the armed list's host settings when given, else the value most runs carry (SN2). The confirmatory score needs the
armed K row (--config or the armed list's row); family sizes come from it (SN3). A run's role comes from its name:
..._fifo_rep<k> is a repeat, _r<k> a rerun under --rerun; any other second run of a (window, arm), and any
..._rep<k>_r<n>, is an error (SN4, ruling 3). A request whose prefill leg failed (prefill_status other than 200,
"closed" or None) is an engine_error, checked before closed_at_end (SN5). None is no failure: a prefill leg cancelled
at the close before it first ran keeps replay_direct's initial None, so it goes by the close flag (ruling 2).

Wording for the report (SN6): token-weighted V weights by served_tokens, the clipped prompt, not the original
prompt length. TOST is read from the 90% sign-flip CI by grid inversion; because the sign-flip null is symmetric this
equals both one-sided 5% tests up to one grid step, (max x - min x) / 4000, negligible against a 1% margin. The 2.3
bound check uses the prefill end in place of chunk readiness, which is not logged.

Statistics (section 6). x_w = ln(V_A,w / V_B,w) at k = 1, with E5's M1 rule (a baseline V of 0 is floored at
1 / scored; a candidate V of 0 gives ratio 0, p = 1, no CI). Sign-flip p exact for n <= 26 (meet in the middle over
two halves of the windows), else B = 10^6 vectors from numpy.random.default_rng(130) with p = (b + 1) / (B + 1) and its
Monte Carlo SE. The CI inverts the two-sided test on E5's grid (4,001 shifts over [min x, max x]) with the same
enumeration or the same 10^6 vectors.

usage: python e13_score.py ROOT... --calib-summary calib_host2/calib_summary.json [--rerun ROOT ...]
           [--config K1..K8] [--audit VERDICTS.json] [--armed ARMED.json] [--power-draws N]
           [--alone RUN ...] [--json OUT]

Section 8 (v0.5): windows already run stay in even beyond the K row's N (realized n reported); an arm outside the
--config row is reported descriptively and leaves family S. Drift: ln M of matched TTFT ratios per repeat FIFO run,
flagged when |ln M| > 2.5 s_h; the headline uses all blocks, a trimmed sensitivity drops a flagged host's later
blocks, and each P, S and N contrast says whether it is robust to drift. Checks: run order against --armed, one
module_sha256, and section 7's power table recomputed at the armed and the realized n.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis" / "exploratory"))
import e5_pilot as P  # noqa: E402  (met)
import e5_score as S  # noqa: E402  (holm, window_checks, CLASSES)
import e9s_score as E9  # noqa: E402  (config_of, pct, served, replay_start, check_e5_score)
from e9_decay_rescore import late_tier  # noqa: E402  (the late-tier inversion analysis)

# ---- frozen settings (plan sections 3, 5, 6 and 8)
ARMS = ("fifo", "demote", "cascade", "niyama", "capdrop", "srpt_cap", "hf", "demote_arr", "demote_ropt")
DEMOTES = ("demote_arr", "demote_ropt")  # the c3/c4 tuning arms (section 4 step 6); never in a design window
FAMILY_RATE = ("demote", "cascade", "niyama", "capdrop")  # rate_source ewma or ropt, one for all four (section 5)
HOSTS = ("host1", "host2")
# arm -> (order, scav_order, scav_g, rate) as run_e13.sh's table: EWMA (ewma_init only), MH_RATE (mh_rate, with or
# without an ewma_init), TUNED (rate_source ewma with ewma_init only, or ropt with mh_rate, with or without an
# ewma_init) or LOGGED (no mh_rate; an ewma_init is logged only). D514: run_e13.sh's rate_of ropt passes both fields;
# with mh_rate set the module's mh_rate() returns the fixed rate and the EWMA is only logged (transfer_order_e13.py).
WANT = {"fifo": ("fifo", "", "", "LOGGED"), "srpt_cap": ("srpt_cap", "", "", "LOGGED"),
        "hf": ("hot_first", "", "", "EWMA"), "demote": ("mh_scav", "arrival", "inf", "TUNED"),
        "cascade": ("mh_scav", "least_late", "inf", "TUNED"), "niyama": ("mh_scav", "edf", "inf", "TUNED"),
        "capdrop": ("mh_scav", "arrival", "2", "TUNED"), "demote_arr": ("mh_scav", "arrival", "inf", "EWMA"),
        "demote_ropt": ("mh_scav", "arrival", "inf", "MH_RATE")}
ARM_KEYS = ("arm", "host", "name", "slice", "slice_sha256", "order", "scav_order", "scav_g", "ewma_init_bps",
            "mh_rate_bps", "decode_step_s", "rate_source")
SCAV = ("demote", "cascade", "niyama", "capdrop", "demote_arr", "demote_ropt")
AUDITED = SCAV + ("srpt_cap", "hf")
DROPS = ("capdrop",)
BUDGET = {"short": 2.0, "long": 6.0, "very_long": 10.0}
CAP_K = 2.0
KS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
WIN0, WSTEP, NWIN = 600.0, 60.0, 48
TUNING_STARTS = {420.0: "c3", 540.0: "c4"}
PRIMARY, SUB_L, SUB_M = range(0, 36), range(36, 42), range(42, 48)
TIER_A = ("fifo", "demote", "cascade", "srpt_cap", "hf")
CONFIGS = {  # section 8: primary blocks N and the arm set ("demote" is the tuned form)
    "K1": (36, TIER_A + ("niyama", "capdrop")), "K2": (36, TIER_A + ("niyama",)),
    "K3": (30, TIER_A + ("niyama", "capdrop")), "K4": (24, TIER_A + ("niyama", "capdrop")),
    "K5": (24, TIER_A + ("niyama",)), "K6": (20, TIER_A), "K7": (16, TIER_A), "K8": (12, TIER_A)}
P_FAM = (("P1", "srpt_cap", "demote"), ("P2", "hf", "demote"), ("P3", "srpt_cap", "fifo"), ("P4", "hf", "fifo"))
S_FAM = (("S1", "hf", "srpt_cap"), ("S2", "srpt_cap", "cascade"), ("S3", "hf", "cascade"),
         ("S4", "srpt_cap", "niyama"), ("S5", "hf", "niyama"))
N_FAM = (("N1", "srpt_cap", "demote"), ("N2", "hf", "demote"))
REPORTED = (("capdrop", "demote"), ("hf", "capdrop"), ("cascade", "demote"), ("niyama", "demote"))
ALPHA, NO_GAIN_CAP, NI_MARGIN, TOST_M, TAIL_DIFF = 0.05, 1.01, 0.97, (0.01, 0.02), 0.10
MIN_N, FAIL_SLACK, BOUND_SHARE = 12, 0.005, 0.99
DRIFT_K, LOAD_BAND = 2.5, (0.35, 0.80)
EXACT_MAX, MC, SEED, GRID, PERM_MAX = 26, 10**6, 130, 4001, 10**5
POWER_DRAWS, POWER_VECTORS, POWER_SEED = 2000, 10_000, 0  # section 7's recompute: draws per cell; MC vectors (n > 26)
CONFIG = re.compile(r"TRANSFER_ORDER config Config\(")
LINE = re.compile(r"TRANSFER_ORDER (pick|send|mh_fail|window) (.*)$")
KV = re.compile(r"(\w+)=(\S+)")
TIMEOUT = re.compile(r"(TimeoutError|timed out|timeout)", re.I)


# ---- sign-flip statistics

@functools.lru_cache(maxsize=64)
def _patterns(m: int) -> np.ndarray:
    """Every sign pattern of length m (one row of zero length when m = 0)."""
    return np.array(list(itertools.product((1.0, -1.0), repeat=m))) if m else np.ones((1, 0))


def _halves(x: np.ndarray):
    """Both halves of x: (signed sums, sign sums) over every sign pattern of the half."""
    h = len(x) // 2
    return [(_patterns(len(part)) @ part, _patterns(len(part)).sum(axis=1)) for part in (x[:h], x[h:])]


def _count_ge(a: np.ndarray, b_sorted: np.ndarray, t: float) -> int:
    """Pairs (i, j) with a_i + b_j >= t."""
    return int(len(b_sorted) * len(a) - np.searchsorted(b_sorted, t - a, side="left").sum())


def _exact_count(a, b, t_obs: float, alt: str) -> int:
    """Patterns with signed sum >= t_obs (greater), <= t_obs (less) or |sum| >= |t_obs| (two); E5's 1e-12."""
    if alt == "less":
        a, b, t_obs, alt = -a, -b, -t_obs, "greater"
    if alt == "greater":
        return _count_ge(a, np.sort(b), t_obs - 1e-12)
    t = abs(t_obs) - 1e-12
    if t <= 0:
        return len(a) * len(b)
    return _count_ge(a, np.sort(b), t) + _count_ge(-a, np.sort(-b), t)


def _sign_chunks(n: int, m: int, chunk: int = 100_000):
    """m random sign vectors of length n from default_rng(SEED), in chunks (the same stream for every test)."""
    rng = np.random.default_rng(SEED)
    for done in range(0, m, chunk):
        yield rng.integers(0, 2, size=(min(chunk, m - done), n), dtype=np.int8).astype(float) * 2 - 1


def _mc_sums(x: np.ndarray, m: int):
    """(signed sums, sign sums) of m random sign vectors from default_rng(SEED)."""
    sx, ss = [], []
    for s in _sign_chunks(len(x), m):
        sx.append(s @ x)
        ss.append(s.sum(axis=1))
    return np.concatenate(sx), np.concatenate(ss)


def _hits(v: np.ndarray, t: float, alt: str) -> int:
    if alt == "greater":
        return int(np.sum(v >= t - 1e-12))
    if alt == "less":
        return int(np.sum(v <= t + 1e-12))
    return int(np.sum(np.abs(v) >= abs(t) - 1e-12))


def signflip(x, alt: str = "greater", mc: int = MC) -> dict:
    """Sign-flip p for mean(x) > 0 (greater), < 0 (less) or != 0 (two): exact for n <= EXACT_MAX, else Monte Carlo
    with p = (b + 1) / (B + 1) and its SE."""
    x = np.asarray(x, dtype=float)
    n, t = len(x), float(x.sum())
    if n <= EXACT_MAX:
        (a, _), (b, _) = _halves(x)
        return {"p": _exact_count(a, b, t, alt) / 2.0**n, "method": "exact", "vectors": 2**n, "mc_se": 0.0}
    sx, _ = _mc_sums(x, mc)
    p = (_hits(sx, t, alt) + 1) / (mc + 1)
    return {"p": p, "method": "monte carlo", "vectors": mc, "mc_se": math.sqrt(p * (1 - p) / mc)}


def signflip_ci(x, level: float = 0.95, mc: int = MC, grid: int | None = None) -> tuple[float, float]:
    """E5's test inversion: shifts d on a grid (GRID points) over [min x, max x] whose two-sided sign-flip p of
    (x - d) is above 1 - level; returned as (lo, hi) shifts in x's units."""
    grid = grid or GRID
    x = np.asarray(x, dtype=float)
    n = len(x)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return lo, hi
    ds = np.linspace(lo, hi, grid)
    tot = float(x.sum())
    p = np.empty(grid)
    if n <= EXACT_MAX:
        (a0, ca), (b0, cb) = _halves(x)
        for i, d in enumerate(ds):
            p[i] = _exact_count(a0 - d * ca, b0 - d * cb, tot - n * d, "two") / 2.0**n
    else:
        sx, ss = _mc_sums(x, mc)
        step = max(1, 20_000_000 // len(sx))
        for j in range(0, grid, step):
            dd = ds[j:j + step]
            obs = np.abs(tot - n * dd)
            p[j:j + step] = ((np.abs(sx[:, None] - np.outer(ss, dd)) >= obs[None, :] - 1e-12).sum(0) + 1) / (mc + 1)
    keep = ds[p > 1 - level]
    return (math.nan, math.nan) if keep.size == 0 else (float(keep.min()), float(keep.max()))


def perm_two_sample(a, b, mc: int = PERM_MAX) -> float | None:
    """Two-sided permutation p of mean(a) - mean(b): exact over all label assignments when there are at most
    PERM_MAX, else Monte Carlo from default_rng(SEED) with (b + 1) / (B + 1)."""
    a, b = list(a), list(b)
    if not a or not b:
        return None
    z = np.array(a + b, dtype=float)
    n, na, tot = len(z), len(a), float(sum(a) + sum(b))
    obs = abs(statistics.mean(a) - statistics.mean(b))

    def stat(sa):
        return abs(sa / na - (tot - sa) / (n - na))

    if math.comb(n, na) <= PERM_MAX:
        sums = [z[list(c)].sum() for c in itertools.combinations(range(n), na)]
        return sum(stat(s) >= obs - 1e-12 for s in sums) / len(sums)
    rng = np.random.default_rng(SEED)
    hits = sum(stat(z[rng.permutation(n)[:na]].sum()) >= obs - 1e-12 for _ in range(mc))
    return (hits + 1) / (mc + 1)


# ---- per-request value (section 6)

def value(r: dict, k: float) -> float:
    """V at tau = k B: k = 0 is on time (E5's met); else 0 when not served (no first token, abort or error), else
    min(1, exp(-lateness / (k B))) with B the request's budget (slo)."""
    if k == 0:
        return float(P.met(r))
    if not E9.served(r):
        return 0.0
    late = r["first_token_s"] - r["arrival_s"] - r["slo"]
    return 1.0 if late <= 0 else min(1.0, math.exp(-late / (k * r["slo"])))


# ---- logs

def parse(p0: str) -> list[tuple[str, dict]]:
    out = []
    for x in p0.splitlines():
        m = LINE.search(x)
        if m:
            out.append((m.group(1), dict(KV.findall(m.group(2)))))
    return out


def _f(v):
    """A logged float; None for nan, none or a missing field."""
    return None if v is None or v in ("nan", "none") else float(v)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---- the bound check of HOT_FIRST_DESIGN 2.3 (tail criterion (c))

def bound_check(picks: list[dict], sends: list[dict], recs: list[dict], warm: float) -> dict:
    """Per scored request i with d and B on its pick lines, c_i = d + 2B; i is capped when its last send (last=1)
    ends after c_i or never. Bound: c_i + (m_i C + Q_cap + b_i) / r_min + max(0, prefill end - c_i), with m_i i's send
    count, C the largest send of the run, b_i i's bytes not sent by c_i (its size is the largest remaining= on its pick
    lines, or its sent bytes if larger), Q_cap the bytes not sent by c_i of every other room of i's shard with cap
    <= c_i (queued or not yet), r_min the slowest bytes / send_s on i's shard over sends overlapping [c_i, end of i's
    last send] (section 6 (c), W13), and the last term the time i's last chunk was not yet produced (readiness is not
    logged; the forward end stands in). A capped request whose sends never end is a violation."""
    dB, total, shard, by_room, end = {}, {}, {}, {}, {}
    for f in picks:
        room = int(f["room"])
        d, B = _f(f.get("d")), _f(f.get("B"))
        if d is not None and B is not None:
            dB.setdefault(room, (d, B))
        total[room] = max(total.get(room, 0), int(f.get("remaining", 0)))
        shard.setdefault(room, f.get("shard"))
    for s in sends:
        room = int(s["room"])
        by_room.setdefault(room, []).append(s)
        shard[room] = s.get("shard", shard.get(room))
        if s.get("last") == "1":
            end[room] = float(s["t1"])
    for room, ss in by_room.items():
        total[room] = max(total.get(room, 0), sum(int(s["bytes"]) for s in ss))
    big = max((int(s["bytes"]) for s in sends), default=0)

    def unsent(room, t):
        return max(0, total.get(room, 0) - sum(int(s["bytes"]) for s in by_room.get(room, []) if float(s["t1"]) <= t))

    rows = []
    for r in recs:
        if r.get("room") is None or r["arrival_s"] < warm or int(r["room"]) not in dB:
            continue
        room = int(r["room"])
        d, B = dB[room]
        c, t_end = d + CAP_K * B, end.get(room)
        if t_end is not None and t_end <= c:
            continue
        if t_end is None:
            rows.append({"room": room, "cap": c, "end": None, "ok": False, "why": "capped; its sends never ended"})
            continue
        sh = shard.get(room)
        rates = [int(s["bytes"]) / float(s["send_s"]) for s in sends if s.get("shard") == sh and int(s["bytes"]) > 0
                 and float(s["send_s"]) > 0 and float(s["t1"]) >= c and float(s["t0"]) <= t_end]
        if not rates:
            rows.append({"room": room, "cap": c, "end": t_end, "ok": False,
                         "why": "no send on its shard in the interval"})
            continue
        q = sum(unsent(j, c) for j, (dj, Bj) in dB.items() if j != room and shard.get(j) == sh and dj + CAP_K * Bj <= c)
        pf = r.get("prefill_prefill_finished_time")
        nr = max(0.0, pf - c) if pf is not None else 0.0
        bound = c + (len(by_room[room]) * big + q + unsent(room, c)) / min(rates) + nr
        rows.append({"room": room, "cap": c, "end": t_end, "bound": bound, "ok": t_end <= bound + 1e-9,
                     "r_min": min(rates), "q_cap": q, "not_ready_s": nr, "no_prefill_end": pf is None})
    return {"capped": len(rows), "within": sum(x["ok"] for x in rows), "violations": [x for x in rows if not x["ok"]]}


# ---- one run

def _blank(v) -> bool:
    return str(v).strip() == ""


def arm_json(d: Path):
    f = d / "e13_arm.json"
    if not f.exists():
        return None, ["no e13_arm.json"]
    try:
        a = json.loads(f.read_text())
    except ValueError as e:
        return None, [f"e13_arm.json does not parse: {e}"]
    miss = [k for k in ARM_KEYS if k not in a]
    if miss:
        return None, [f"e13_arm.json lacks {miss}"]
    if a["arm"] == "calib":
        return None, ["a calib (alone) run: not scored here; see --alone"]
    if a["arm"] not in ARMS:
        return None, [f"unknown arm {a['arm']!r}"]
    ref = []
    if a["host"] not in HOSTS:
        ref.append(f"unknown host {a['host']!r}")
    if a["name"] != d.name:
        ref.append(f"e13_arm.json name {a['name']!r} is not the directory {d.name!r}")
    order, so, g, rate = WANT[a["arm"]]
    if a["order"] != order or a["scav_order"] != so or (_num(a["scav_g"]) if g else a["scav_g"]) != (
            float(g) if g else ""):
        ref.append(f"e13_arm.json order/scav_order/scav_g {a['order']!r}/{a['scav_order']!r}/{a['scav_g']!r}, "
                   f"the {a['arm']} table says {order!r}/{so!r}/{g!r}")
    src = rate_source(a)
    good = {"EWMA": src == "EWMA", "MH_RATE": src in ("MH_RATE", "both"), "LOGGED": src in ("", "EWMA"),
            "TUNED": (a["rate_source"], src) in (("ewma", "EWMA"), ("ropt", "MH_RATE"), ("ropt", "both"))}[rate]
    if not good:
        ref.append(f"e13_arm.json rate fields ({src or 'none'}, rate_source {a['rate_source']!r}) do not fit the "
                   f"{a['arm']} table ({rate})")
    if a["arm"] in AUDITED and _num(a["decode_step_s"]) is None:
        ref.append("e13_arm.json decode_step_s is not a number")
    return a, ref


def rate_source(a: dict) -> str:
    ew, mh = not _blank(a["ewma_init_bps"]), not _blank(a["mh_rate_bps"])
    return {(True, False): "EWMA", (False, True): "MH_RATE", (False, False): ""}.get((ew, mh), "both")


def config_refusals(cfg: dict | None, a: dict) -> list[str]:
    """The p0.log config line against e13_arm.json: this is what tells cascade and demote_arr apart."""
    if cfg is None:
        return ["no TRANSFER_ORDER config line in p0.log"]

    def opt(k):
        return None if _blank(a[k]) else _num(a[k])

    want = {"order": a["order"], "scav_order": a["scav_order"] or None, "scav_g": opt("scav_g"),
            "ewma_init_bps": opt("ewma_init_bps"), "mh_rate_bps": opt("mh_rate_bps"), "throttle_bps": None}
    out = [f"config {k}={cfg.get(k)!r}, e13_arm.json says {v!r}" for k, v in want.items() if cfg.get(k) != v]
    got = cfg.get("decode_step_s")
    if (got is not None or a["arm"] in AUDITED) and got != opt("decode_step_s"):
        out.append(f"config decode_step_s={got!r}, e13_arm.json says {opt('decode_step_s')!r}")
    return out


def window_of(start_s):
    """('e', k) for a design window, ('c', name) for a tuning window, else None."""
    s = _num(start_s)
    if s is None:
        return None
    if s in TUNING_STARTS:  # c3, c4
        return ("c", TUNING_STARTS[s])
    k = (s - WIN0) / WSTEP
    return ("e", int(k)) if k == int(k) and 0 <= k < NWIN else None


def _stat(xs):
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "median": statistics.median(xs) if xs else None, "p99": E9.pct(xs, 99)}


def metrics(recs: list[dict], warm: float, drops: set) -> dict:
    """Section 6's per-run metrics over scored requests."""
    sc = [r for r in recs if r["arrival_s"] >= warm]
    n = len(sc) or 1
    fail = {"module_drop": 0, "client_close": 0, "client_timeout": 0, "engine_error": 0}
    for r in sc:
        if E9.served(r):
            continue
        if r.get("room") is not None and int(r["room"]) in drops:
            fail["module_drop"] += 1
        elif r.get("prefill_status") not in (200, "closed", None):  # D501 SN5: a failed prefill, before the close;
            # None is no failure: replay_direct starts it at None, and a prefill leg cancelled at the close before it
            # first ran keeps it, so that request goes by the close flag (D501 ruling 2)
            fail["engine_error"] += 1
        elif r.get("closed_at_end") and not r.get("error"):  # D498 B2: closed by the client at the close time
            fail["client_close"] += 1
        elif r.get("error") and TIMEOUT.search(r["error"]):
            fail["client_timeout"] += 1
        else:
            fail["engine_error"] += 1
    late = [r["first_token_s"] - r["arrival_s"] - r["slo"] for r in sc if E9.served(r) and not P.met(r)]
    inf = late + [math.inf] * sum(fail.values())
    V = {k: sum(value(r, k) for r in sc) / n for k in KS}
    tok = sum(r["served_tokens"] for r in sc)
    cn = {c: sum(r["klass"] == c for r in sc) for c in S.CLASSES}
    cv = {c: {k: sum(value(r, k) for r in sc if r["klass"] == c) for k in KS} for c in S.CLASSES}
    return {"scored": len(sc), "V": V, "on_time": V[0.0],
            "v_tok1": sum(r["served_tokens"] * value(r, 1.0) for r in sc) / tok if tok else None,
            "failures": fail, "failed": sum(fail.values()), "fail_share": sum(fail.values()) / n,
            "late_tail": {"n": len(late), "p50": E9.pct(late, 50), "p99": E9.pct(late, 99),
                          "max": max(late) if late else None},
            "p99_with_failures": E9.pct(inf, 99), "lateness_inf": inf,
            "per_class": {c: {k: cv[c][k] / cn[c] if cn[c] else None for k in KS} for c in S.CLASSES},
            "class_n": cn, "class_vsum": cv}


def audit_verdict(d: Path, audit: dict | None):
    """The hook to e13_audit.py (section 9): the --audit mapping {run name: bool} when given, else the run's own
    e13_audit.json (the auditor's --json output; ok when it audited at least one pick and found no mismatch); None
    when neither exists."""
    if audit is not None:
        v = audit.get(d.name)
        return None if v is None else bool(v)
    f = d / "e13_audit.json"
    if not f.exists():
        return None
    try:
        out = json.loads(f.read_text())
        return out["audited"] > 0 and out["mismatches"] == 0
    except (ValueError, KeyError, TypeError):
        return False


def load(d: Path, audit: dict | None = None) -> dict:
    a, refuse = arm_json(d)
    r = {"name": d.name, "dir": str(d), "refuse": refuse, "arm": None if a is None else a["arm"],
         "host": None if a is None else a["host"], "replay_start": E9.replay_start(d), "window": None,
         "module_sha256": None if a is None else a.get("module_sha256")}
    if a is None:
        return r
    rj = d / "replay" / "run.json"
    run = json.loads(rj.read_text()) if rj.exists() else {}
    meta = run.get("slice_meta") or {}
    if run.get("slice_sha256") != a["slice_sha256"]:
        refuse.append(f"run.json slice_sha256 {run.get('slice_sha256')!r} is not e13_arm.json's {a['slice_sha256']!r}")
    w = window_of(meta.get("start_s"))
    r |= {"slice_sha256": run.get("slice_sha256"), "compress": _num(meta.get("compress")), "rate_source":
          a["rate_source"], "settings": {k: a[k] for k in ("ewma_init_bps", "mh_rate_bps", "decode_step_s")}}
    if w is None:
        refuse.append(f"slice start_s {meta.get('start_s')!r} is neither a design window nor c3 or c4")
    elif w[0] == "e":
        r["window"] = w[1]
        if r["arm"] in DEMOTES:
            refuse.append(f"the tuning arm {r['arm']} in a design window")
    else:
        r["tuning_window"] = w[1]
    if not r["compress"]:
        refuse.append("no slice_meta.compress in run.json")
    req = d / "replay" / "requests.jsonl"
    if not req.exists():
        refuse.append("no replay/requests.jsonl")
        return r
    recs = [json.loads(x) for x in req.read_text().splitlines() if x.strip()]
    logs = {f: (d / f).read_text(errors="replace") for f in ("p0.log", "d0.log") if (d / f).exists()}
    if len(logs) < 2:
        refuse.append("a server log is missing")
    elif any(len(set(re.findall(r"PID(\d+)", t))) != 1 for t in logs.values()):
        refuse.append("an engine restarted during the run (more than one PID in a server log)")
    ex = d / "replay_exit.txt"
    if not ex.exists() or ex.read_text().strip() != "0":
        refuse.append("replay_exit.txt missing or not 0 (client crash)")
    p0 = logs.get("p0.log", "")
    refuse += config_refusals(E9.config_of(p0) if CONFIG.search(p0) else None, a)
    ev = parse(p0)
    picks = [f for t, f in ev if t == "pick"]
    sends = [f for t, f in ev if t == "send"]
    drops = {int(f["room"]) for t, f in ev if t == "mh_fail" and f.get("room", "").lstrip("-").isdigit()}
    nokey = sum(int(_num(f.get("nokey")) or 0) for t, f in ev if t == "window")
    if nokey:
        refuse.append(f"module nokey count {nokey}, expected 0 (section 9)")
    if not sends:
        refuse.append("no sends logged")
    if drops and r["arm"] not in DROPS:
        refuse.append(f"{len(drops)} mh_fail rooms on the never-drop arm {r['arm']}")
    bad = [x.get("rid") for x in recs if BUDGET.get(x.get("klass")) != x.get("slo")]
    if bad:
        refuse.append(f"{len(bad)} records whose slo is not their class budget")
    r["audit"] = audit_verdict(d, audit) if r["arm"] in AUDITED else None
    if r["arm"] in AUDITED and r["audit"] is not True:  # fail closed (D498): a mismatch or no verdict
        refuse.append("order audit (e13_audit.py): " + ("no verdict" if r["audit"] is None else "mismatch"))
    warm = 6.0 / r["compress"] if r["compress"] else math.inf
    depth = [int(v) for f in picks if (v := _num(f.get("nready"))) is not None]
    tiers = {}
    for f in picks:
        t = (f.get("tier") if r["arm"] in ("hf", "srpt_cap") else
             ("failed" if f.get("failed") == "1" else "bg" if f.get("bg") == "1" else "kept") if r["arm"] in SCAV
             else None)
        if t is not None:
            tiers[t] = tiers.get(t, 0) + 1
    r["ttft"] = {x["rid"]: x["first_token_s"] - x["arrival_s"] for x in recs  # D496: scored requests only
                 if x.get("first_token_s") is not None and x["arrival_s"] >= warm}
    return r | metrics(recs, warm, drops) | {
        "nokey": nokey, "drop_rooms": len(drops),
        "tier_shares": {k: v / len(picks) for k, v in sorted(tiers.items(), key=str)},
        "ready_depth": {"picks": len(depth), "share_ge2": sum(x >= 2 for x in depth) / len(depth) if depth else None,
                        "mean": statistics.mean(depth) if depth else None},
        "pick_s": _stat([_num(f.get("pick_s")) for f in picks]),
        "bound": bound_check(picks, sends, recs, warm) if r["arm"] in ("hf", "srpt_cap") else None}


REPEAT = re.compile(r"_fifo_rep(\d+)$")  # D501 SN4: repeats are ..._fifo_rep<k>; _r<k> is a rerun
REPEAT_RERUN = re.compile(r"_rep\d+_r\d+$")  # D501 ruling 3: a repeat is never rerun


def repeat_tag(r: dict) -> int | None:
    """The repeat number k of a ..._fifo_rep<k> run (its role comes from its name), else None."""
    m = REPEAT.search(r["name"])
    return int(m.group(1)) if m and r["arm"] == "fifo" else None


def collect(roots, rerun_roots=(), audit: dict | None = None):
    """runs[(window, arm)], repeats[window] (fifo runs named ..._fifo_rep<k>, by k), reruns, and the other runs
    (tuning windows and refusals without a window). Any other second run of a (window, arm) in the main roots is an
    error (D501 SN4): reruns go under --rerun."""
    runs, repeats, replaced, other = {}, {}, [], []

    def dirs(root):
        return sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / "e13_arm.json").exists())

    def add_repeat(r):
        tags = repeats.setdefault(r["window"], {})
        k = repeat_tag(r)
        old = tags.get(k)
        if old is not None:
            raise ValueError(f"two repeat runs rep{k} of e{r['window']}: {old['dir']} and {r['dir']}")
        tags[k] = r

    def no_repeat_rerun(r, rerun):  # D501 ruling 3: a failed repeat stays missing; drift uses the repeats that exist
        if REPEAT_RERUN.search(r["name"]) or (rerun and repeat_tag(r) is not None):
            raise ValueError(f"{r['dir']}: repeat runs are never rerun (D501 ruling 3)")

    for root in roots:
        for d in dirs(root):
            r = load(d, audit)
            no_repeat_rerun(r, False)
            if r["window"] is None:
                other.append(r)
                continue
            if repeat_tag(r) is not None:
                add_repeat(r)
                continue
            key = (r["window"], r["arm"])
            if key in runs:
                raise ValueError(f"duplicate run of e{key[0]} {key[1]}: {d} (a FIFO extra must be an armed repeat "
                                 f"..._fifo_rep<k>; a rerun goes under --rerun)")
            runs[key] = r
    seen = set()
    for root in rerun_roots:
        for d in dirs(root):
            r = load(d, audit) | {"from_rerun": True}
            no_repeat_rerun(r, True)
            if r["window"] is None:
                other.append(r)
                continue
            key = (r["window"], r["arm"])
            if key in seen:
                raise ValueError(f"second rerun of e{key[0]} {key[1]}: a run is rerun once")
            seen.add(key)
            old = runs.get(key)
            if old is not None and not old["refuse"]:
                raise ValueError(f"rerun {d} replaces a scorable run {old['dir']}")
            runs[key] = r
            replaced.append({"key": f"e{key[0]}_{key[1]}", "old": None if old is None else old["dir"],
                             "old_refused_for": None if old is None else old["refuse"], "new": str(d)})
    return runs, {w: [t[k] for k in sorted(t)] for w, t in repeats.items()}, replaced, other


# ---- contrasts

def log_ratios(cells, a, b, wins, k=1.0, field="V"):
    """E5's M1 rule on V (or a scalar field such as v_tok1)."""
    x, notes = [], []
    for w in wins:
        ra, rb = cells[(w, a)], cells[(w, b)]
        va, vb = (ra["V"][k], rb["V"][k]) if field == "V" else (ra[field], rb[field])
        if not va:
            x.append(-math.inf)
            notes.append(f"e{w}: {a} has V 0 (ratio 0)")
            continue
        if not vb:
            vb = 1.0 / max(rb["scored"], 1)
            notes.append(f"e{w}: {b} has V 0, floored at 1 / scored (a lower bound)")
        x.append(math.log(va / vb))
    return x, notes


def stats_of(x, mc=MC, levels=(0.95,)) -> dict:
    if not x:
        return {"n": 0, "gm": None, "p_greater": 1.0, "p_two": 1.0, "ci": {lv: [None, None] for lv in levels}}
    if any(math.isinf(v) for v in x):
        return {"n": len(x), "gm": 0.0, "p_greater": 1.0, "p_two": 1.0, "ci": {lv: [None, None] for lv in levels}}
    g, tw = signflip(x, "greater", mc), signflip(x, "two", mc)
    ci = {}
    for lv in levels:
        lo, hi = signflip_ci(x, lv, mc) if len(x) > 1 else (x[0], x[0])
        ci[lv] = [math.exp(lo), math.exp(hi)]
    return {"n": len(x), "gm": math.exp(statistics.mean(x)), "p_greater": g["p"], "p_two": tw["p"],
            "method": g["method"], "vectors": g["vectors"], "mc_se": {"greater": g["mc_se"], "two": tw["mc_se"]},
            "ci": ci}


def contrast(cells, host_of, a, b, wins, k=1.0, field="V", mc=MC, levels=(0.95,), strata=True) -> dict:
    """Complete-case pairs over wins. T = sum_h (n_h / n) mean_h(x) is the plain mean, so GM = exp(mean x). With
    strata: per-host GM, n_h and 95% CI (W9); the host-demeaned sensitivity; the host difference with its two-sample
    permutation p; the worst-case sensitivity when cells are missing (section 9)."""
    use = [w for w in wins if (w, a) in cells and (w, b) in cells]
    x, notes = log_ratios(cells, a, b, use, k, field)
    out = {"contrast": f"{a}/{b}", "k": k, "field": field, "windows": use, "x": x, "notes": notes,
           "missing_windows": [w for w in wins if w not in use]} | stats_of(x, mc, levels)
    if not strata or not x:
        return out
    fin = all(math.isfinite(v) for v in x)
    per = {}
    for h in sorted({host_of[w] for w in use}):
        xh = [v for w, v in zip(use, x, strict=True) if host_of[w] == h]
        st = stats_of(xh, mc)
        per[h] = {"n": len(xh), "gm": st["gm"], "ci95": st["ci"][0.95]}
    out["per_host"] = per
    if fin and len(per) == 2:
        xa = [v for w, v in zip(use, x, strict=True) if host_of[w] == "host2"]
        xb = [v for w, v in zip(use, x, strict=True) if host_of[w] == "host1"]
        out["host_difference"] = {"host2_minus_host1": statistics.mean(xa) - statistics.mean(xb),
                                  "perm_p": perm_two_sample(xa, xb), "label": "descriptive"}
        out["host_demeaned"] = host_demeaned(x, [host_of[w] for w in use], mc)
    if out["missing_windows"] and field == "V":
        out["worst_case"] = worst_case(cells, a, b, wins, k, mc)
    return out


def host_demeaned(x, hosts, mc=MC) -> dict:
    """Section 6's sensitivity (PI ruling): the equal-weight mean of the per-host mean log ratios, sum_w x_w / (H n_h),
    with its own sign-flip (each window's sign flips; the weights stay with their windows, so it is the sign-flip of
    y_w = x_w / (H n_h))."""
    nh = {h: hosts.count(h) for h in set(hosts)}
    y = [v / (len(nh) * nh[h]) for v, h in zip(x, hosts, strict=True)]
    g, tw = signflip(y, "greater", mc), signflip(y, "two", mc)
    return {"gm": math.exp(sum(y)), "p_greater": g["p"], "p_two": tw["p"], "method": g["method"],
            "note": "equal-weight mean of per-host means; sensitivity, not a test of the family"}


def worst_case(cells, a, b, wins, k, mc) -> dict:
    """A missing candidate cell takes its arm's lowest per-window V, a missing baseline cell its arm's highest."""
    va = [cells[(w, a)]["V"][k] for w in wins if (w, a) in cells]
    vb = [cells[(w, b)]["V"][k] for w in wins if (w, b) in cells]
    if not va or not vb:
        return {"computed": False, "why": "an arm has no cell"}
    x = []
    for w in wins:
        u = cells[(w, a)]["V"][k] if (w, a) in cells else min(va)
        v = cells[(w, b)]["V"][k] if (w, b) in cells else max(vb)
        x.append(-math.inf if not u else math.log(u / (v or 1.0 / max(cells.get((w, b), {}).get("scored", 1), 1))))
    st = stats_of(x, mc)
    return {"computed": True, "n": len(x), "gm": st["gm"], "p_greater": st["p_greater"], "ci95": st["ci"][0.95]}


def gm_at(cells, a, b, wins, k):
    use = [w for w in wins if (w, a) in cells and (w, b) in cells]
    x, _ = log_ratios(cells, a, b, use, k)
    return None if not x else 0.0 if any(math.isinf(v) for v in x) else math.exp(statistics.mean(x))


# ---- families (section 6)

def family_p(cells, host_of, wins, mc) -> dict:
    cs = {name: contrast(cells, host_of, a, b, wins, mc=mc) for name, a, b in P_FAM}
    adj = S.holm([c["p_greater"] for c in cs.values()])
    small = any(c["n"] < MIN_N for c in cs.values())
    for (name, a, b), h in zip(P_FAM, adj, strict=True):
        c = cs[name]
        c["holm_p"] = h
        hi = c["ci"][0.95][1]
        if small:
            c["reading"] = f"inconclusive (paired n below {MIN_N} in family P)"
        elif h < ALPHA:
            per = c.get("per_host", {})
            c["reading"] = "gain"
            c["robust"] = ("robust gain" if len(per) == 2 and all((v["gm"] or 0) > 1 for v in per.values())
                           else "a gain on one host" if len(per) == 2 else "one host stratum only")
        elif hi is not None and hi < 1:
            c["reading"] = "loss"
        elif hi is not None and hi < NO_GAIN_CAP:
            c["reading"] = "no gain above 1%"
        else:
            c["reading"] = "inconclusive"
        tau = {k: gm_at(cells, a, b, wins, k) for k in (0.5, 1.0, 2.0)}
        c["tau_consistency"] = {"gm": tau, "consistent": all(v is not None and v > 1 for v in tau.values())}
        if c["reading"] == "gain":
            c["claim"] = "value gain" if c["tau_consistency"]["consistent"] else "a gain at k = 1 only"
    return {"contrasts": cs, "note": "four one-sided gain tests, Holm; losses read from the two-sided 95% CI",
            "beats_prior_order": [a for name, a, _ in P_FAM[:2] if cs[name]["reading"] == "gain"]}


def family_s(cells, host_of, wins, with_niyama, mc) -> dict:
    fam = S_FAM if with_niyama else S_FAM[:3]
    cs = {name: contrast(cells, host_of, a, b, wins, mc=mc) for name, a, b in fam}
    small = any(c["n"] < MIN_N for c in cs.values())
    for (name, _, _), h in zip(fam, S.holm([c["p_two"] for c in cs.values()]), strict=True):
        c = cs[name]
        c["holm_p"] = h
        c["reading"] = (f"inconclusive (paired n below {MIN_N} in family S)" if small else
                        ("better" if c["gm"] > 1 else "worse") if h < ALPHA else "inconclusive")
    return {"size": len(fam), "contrasts": cs}


def family_e(cells, host_of, wins, s1: dict, mc) -> dict:
    c = contrast(cells, host_of, "hf", "srpt_cap", wins, mc=mc, levels=(0.90,), strata=False)
    lo, hi = c["ci"][0.90]
    eq = {m: lo is not None and lo >= 1 / (1 + m) and hi <= 1 + m for m in TOST_M}
    if c["n"] < MIN_N:
        reading = f"inconclusive (paired n below {MIN_N})"
    elif s1.get("reading") == "better":
        reading = "hf better (S1): hot-first's value term matters; hot-first is the result"
    elif eq[0.01]:
        reading = "equivalent at 1%: the value term adds at most 1%; srpt_cap is the result"
    elif eq[0.02]:
        reading = "equivalent at 2% only: at most 2%; srpt_cap is the result"
    else:
        reading = "inconclusive: srpt_cap is named as the simpler rule; hot-first's advantage is not shown"
    # W7: beside E, on time, the pooled p99 with failures and the failure share
    on = contrast(cells, host_of, "hf", "srpt_cap", wins, k=0.0, mc=mc, strata=False)
    use = on["windows"]
    tc = tail_compare(cells, "hf", "srpt_cap", use) if use else {"used": None}
    f_h, f_s = pool_fail(cells, "hf", use), pool_fail(cells, "srpt_cap", use)
    rel = tc.get("relative_difference")
    on_lo, on_hi = on["ci"][0.95]
    differ_on = on_lo is not None and (on_lo > 1 or on_hi < 1)
    differ_tail = rel is not None and rel > TAIL_DIFF
    if c["n"] >= MIN_N and (eq[0.01] or eq[0.02]) and (differ_on or differ_tail):
        reading += "; equivalent in value, not in " + " or ".join(
            x for x, y in (("on-time share", differ_on), ("tail", differ_tail)) if y)
    return {"gm": c["gm"], "ci90": [lo, hi], "n": c["n"], "reading": reading,
            "equivalent": {f"{int(m * 100)}%": v for m, v in eq.items()},
            "beside": {"on_time": {"gm": on["gm"], "ci95": on["ci"][0.95], "n": on["n"]},
                       "tail": tc,
                       "failure_share": {"hf": f_h, "srpt_cap": f_s}}}


def family_n(cells, wins, mc) -> dict:
    out, ps = {}, []
    for name, a, b in N_FAM:
        use = [w for w in wins if (w, a) in cells and (w, b) in cells]
        x, notes = log_ratios(cells, a, b, use, 0.0)
        fin = bool(x) and all(math.isfinite(v) for v in x)
        p = signflip([v - math.log(NI_MARGIN) for v in x], "greater", mc)["p"] if fin else 1.0
        diff = [cells[(w, a)]["on_time"] - cells[(w, b)]["on_time"] for w in use]
        dci = signflip_ci(diff, 0.95, mc) if len(diff) > 1 else (None, None)
        out[name] = {"contrast": f"{a}/{b} on time", "n": len(x), "windows": use, "notes": notes, "p": p,
                     "gm": math.exp(statistics.mean(x)) if fin else None, "margin": NI_MARGIN,
                     "on_time_points": {"mean": 100 * statistics.mean(diff) if diff else None,
                                        "ci95": [None if v is None else 100 * v for v in dci]}}
        ps.append(p)
    small = any(v["n"] < MIN_N for v in out.values())
    for (name, _, _), h in zip(N_FAM, S.holm(ps), strict=True):
        v = out[name]
        v["holm_p"], v["non_inferior"] = h, (not small) and h < ALPHA
        pts = v["on_time_points"]
        v["reading"] = (f"inconclusive (paired n below {MIN_N})" if small else "non-inferior" if v["non_inferior"]
                        else f"not shown: value claims carry 'at a cost of X points of on-time share', X = "
                             f"{pts['mean']} (CI {pts['ci95']})")
    return out


def pool_p99(cells, arm, wins):
    xs = [x for w in wins for x in cells[(w, arm)]["lateness_inf"]]
    return E9.pct(xs, 99)


def pool_fail(cells, arm, wins):
    n = sum(cells[(w, arm)]["scored"] for w in wins)
    return sum(cells[(w, arm)]["failed"] for w in wins) / n if n else None


def tail_compare(cells, a, b, wins) -> dict:
    """Section 6 N4: the pooled p99 with failures as +inf; when it is infinite in either arm, p95 instead and the
    failure counts compared directly; when p95 is infinite too, the failure counts alone. `le` is a <= b."""
    xs = {z: [x for w in wins for x in cells[(w, z)]["lateness_inf"]] for z in (a, b)}
    fails = {z: sum(cells[(w, z)]["failed"] for w in wins) for z in (a, b)}
    p99 = {z: E9.pct(v, 99) for z, v in xs.items()}
    p95 = {z: E9.pct(v, 95) for z, v in xs.items()}
    if any(v is None for v in p99.values()):
        return {"used": None, "p99": p99, "le": None}
    if all(math.isfinite(v) for v in p99.values()):
        used, va, vb = "p99", p99[a], p99[b]
        le = va <= vb
    elif all(math.isfinite(v) for v in p95.values()):
        used, va, vb = "p95 and failure counts", p95[a], p95[b]
        le = va <= vb and fails[a] <= fails[b]
    else:
        used, va, vb = "failure counts", fails[a], fails[b]
        le = va <= vb
    rel = 0.0 if va == vb else math.inf if vb == 0 else abs(va - vb) / abs(vb)
    return {"used": used, "p99": p99, "p95": p95, "failures": fails, "a": va, "b": vb, "le": le,
            "relative_difference": rel}


def family_t(cells, wins) -> dict:
    out = {}
    for cand in ("srpt_cap", "hf"):
        wa = [w for w in wins if (w, cand) in cells and (w, "demote") in cells]
        wb = [w for w in wins if (w, cand) in cells and (w, "fifo") in cells]
        wc = [w for w in wins if (w, cand) in cells]
        tc = tail_compare(cells, cand, "demote", wa)
        fa, ff = pool_fail(cells, cand, wb), pool_fail(cells, "fifo", wb)
        capped = sum(cells[(w, cand)]["bound"]["capped"] for w in wc)
        within = sum(cells[(w, cand)]["bound"]["within"] for w in wc)
        viol = [dict(v, window=w) for w in wc for v in cells[(w, cand)]["bound"]["violations"]]
        a = bool(tc["le"])
        b = fa is not None and ff is not None and fa <= ff + FAIL_SLACK
        c = capped == 0 or within / capped >= BOUND_SHARE
        out[cand] = {"a_tail": tc | {"pass": a, "windows": len(wa)},
                     "b_failure_share": {"cand": fa, "fifo": ff, "slack": FAIL_SLACK, "pass": b, "windows": len(wb)},
                     "c_bound": {"capped": capped, "within": within, "share": within / capped if capped else None,
                                 "pass": c, "violations_n": len(viol), "violations": viol[:50]},
                     "pass": a and b and c}
    return out


def families(cells, host_of, wins, with_niyama, mc) -> dict:
    fp, fs = family_p(cells, host_of, wins, mc), family_s(cells, host_of, wins, with_niyama, mc)
    return {"P": fp, "S": fs, "E": family_e(cells, host_of, wins, fs["contrasts"]["S1"], mc),
            "N": family_n(cells, wins, mc), "T": family_t(cells, wins)}


# ---- reported, never tested

def trend(cells, wins, a, b) -> dict:
    use = [w for w in wins if (w, a) in cells and (w, b) in cells]
    x, _ = log_ratios(cells, a, b, use)
    if len(x) < 3 or not all(math.isfinite(v) for v in x) or max(x) - min(x) < 1e-15:
        return {"n": len(x), "rho": None, "p": None, "note": "under 3 windows, a ratio of 0 or constant x"}
    res = sps.spearmanr(use, x)
    return {"n": len(x), "rho": float(res.statistic), "p": float(res.pvalue)}


def inversion(cells, wins) -> dict:
    """e9_decay_rescore.late_tier over the bg=1 picks of the demote, cascade and niyama runs (scored rooms)."""
    out = {}
    for arm in ("demote", "cascade", "niyama"):
        tot = {"picks": 0, "inv_picks": 0, "pairs": 0, "inv_pairs": 0, "tier_rooms": 0, "with_cowaiter": 0}
        for w in wins:
            r = cells.get((w, arm))
            if r is None:
                continue
            d = Path(r["dir"])
            recs = [json.loads(x) for x in (d / "replay" / "requests.jsonl").read_text().splitlines() if x.strip()]
            rooms = {int(x["room"]) for x in recs if x.get("room") is not None and x["arrival_s"] >= 6 / r["compress"]}
            lt = late_tier(d, rooms)
            for k in tot:
                tot[k] += lt[k]
        tot["inv_pick_share"] = tot["inv_picks"] / tot["picks"] if tot["picks"] else None
        tot["inv_pair_share"] = tot["inv_pairs"] / tot["pairs"] if tot["pairs"] else None
        out[arm] = tot
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def per_arm(cells, wins, arms) -> dict:
    out = {}
    for a in arms:
        ws = [w for w in wins if (w, a) in cells]
        rs = [cells[(w, a)] for w in ws]
        if not rs:
            continue
        n = sum(r["scored"] for r in rs)
        fails = {k: sum(r["failures"][k] for r in rs)
                 for k in ("module_drop", "client_close", "client_timeout", "engine_error")}
        late = [x for r in rs for x in r["lateness_inf"] if math.isfinite(x)]
        keys = sorted({k for r in rs for k in r["tier_shares"]}, key=str)
        out[a] = {"windows": len(rs), "scored": n, "mean_V": {k: statistics.mean(r["V"][k] for r in rs) for k in KS},
                  "failures": fails, "fail_share": sum(fails.values()) / n if n else None,
                  "late_tail": {"p50": E9.pct(late, 50), "p99": E9.pct(late, 99), "max": max(late) if late else None},
                  "p99_with_failures": pool_p99(cells, a, ws),
                  "per_class_V": {c: {k: (sum(r["class_vsum"][c][k] for r in rs) / m
                                          if (m := sum(r["class_n"][c] for r in rs)) else None) for k in KS}
                                  for c in S.CLASSES},
                  "pick_s": {"median_of_run_medians": _stat([r["pick_s"]["median"] for r in rs])["median"],
                             "p99_of_run_p99s": _stat([r["pick_s"]["p99"] for r in rs])["p99"]},
                  "ready_depth": {"share_ge2": _mean([r["ready_depth"]["share_ge2"] for r in rs]),
                                  "mean": _mean([r["ready_depth"]["mean"] for r in rs])},
                  "tier_shares": {k: statistics.mean(r["tier_shares"].get(k, 0.0) for r in rs) for k in keys}}
    return out


def ln_m(orig: dict, rep: dict) -> tuple[float | None, int]:
    """Section 8 (B2): ln of the median, over scored requests (warm-up excluded, D496) matched by rid with a first
    token in both runs, of TTFT_repeat / TTFT_original; and the matched count."""
    ratios = [rep["ttft"][i] / t for i, t in orig["ttft"].items() if i in rep["ttft"] and t > 0 and rep["ttft"][i] > 0]
    return (math.log(statistics.median(ratios)) if ratios else None), len(ratios)


def _rms(xs):
    return math.sqrt(statistics.mean(v * v for v in xs)) if xs else None


def c3_pairs(other: list[dict]) -> dict:
    """Each host's c3 FIFO pair (section 4 step 5): its first two unrefused FIFO runs on c3, by replay_start."""
    out = {}
    for h in HOSTS:
        rs = sorted((r for r in other if r.get("tuning_window") == "c3" and r["arm"] == "fifo" and r["host"] == h
                     and not r["refuse"] and "ttft" in r), key=lambda r: r["replay_start"] or 0)
        if len(rs) >= 2:
            v, n = ln_m(rs[0], rs[1])
            if v is not None:
                out[h] = {"ln_m": v, "matched": n, "runs": [rs[0]["dir"], rs[1]["dir"]]}
    return out


def drift(runs, repeats, host_of, other) -> dict:
    """Section 8 (B2). Per host, each repeat FIFO run of its first primary window against the original: ln M. Noise
    s_h = max(own, floor): own = RMS of ln M over the host's pairs before this repeat (its c3 pair, then its earlier
    repeats); floor = RMS of ln M over both hosts' c3 pairs (the host's own when the other has none). Flag when
    |ln M| > 2.5 s_h. cut_after: the replay_start after which the host's blocks leave the trimmed sensitivity (its last
    unflagged repeat's; the original FIFO run's when no repeat is unflagged). A flag never halts anything."""
    c3 = c3_pairs(other)
    floor = _rms([v["ln_m"] for v in c3.values()])
    out = {"c3_pairs": c3, "floor": floor, "hosts": {}}
    for w, reps in repeats.items():
        o, h = runs.get((w, "fifo")), host_of.get(w)
        if o is None or o["refuse"]:
            out["hosts"][h] = {"window": w, "checked": False, "why": "original FIFO run refused or missing"}
            continue
        own = [c3[h]["ln_m"]] if h in c3 else []
        rows, last_ok = [], o["replay_start"]
        for r in sorted(reps, key=lambda x: x["replay_start"] or 0):
            v, n = (None, 0) if r["refuse"] else ln_m(o, r)
            s_h = max(x for x in (_rms(own), floor) if x is not None) if (own or floor is not None) else None
            flag = v is not None and s_h is not None and abs(v) > DRIFT_K * s_h
            rows.append({"dir": r["dir"], "ln_m": v, "matched": n, "s_h": s_h, "own": _rms(own), "floor": floor,
                         "threshold": None if s_h is None else DRIFT_K * s_h, "flag": flag,
                         "replay_start": r["replay_start"], "refused": r["refuse"],
                         "checked": v is not None and s_h is not None})
            if v is not None:
                own.append(v)
                if not flag:
                    last_ok = r["replay_start"]
        flagged = any(x["flag"] for x in rows)
        used = [x for x in rows if not x["refused"]]  # D501 ruling 3: a refused repeat stays missing, never rerun
        out["hosts"][h] = {"window": w, "checked": bool(used) and all(x["checked"] for x in used), "repeats": rows,
                           "missing_repeats": [x["dir"] for x in rows if x["refused"]],
                           "flagged": flagged, "cut_after": last_ok if flagged else None}
    return out


def order_check(canon: dict, repeats: dict, armed: dict | None) -> dict:
    """Run order against the armed list (section 3; section 10's armed list per host): {blocks: [{window, host, seed,
    arms, kind}]} with repeat entries {kind: repeat, host, window, after_block} in `blocks` or in `repeats`.
    after_block is read as the window of the host's block the repeat follows. Per host, the originals by replay_start
    must follow the armed order (a run not armed, or armed on the other host, is a problem; an armed run not done is
    listed as missing, not a problem: cuts and slips happen); reruns start after every original of their host; each
    block's seed is 13 + window and its kind fits the window."""
    if armed is None:
        return {"checked": False, "ok": None, "problems": ["not checked: no --armed list"]}
    entries = list(armed.get("blocks", [])) + list(armed.get("repeats", []))
    blocks = [e for e in entries if e.get("kind") != "repeat"]
    reps = [e for e in entries if e.get("kind") == "repeat"]
    probs, expected, placed = [], {}, set()
    for b in blocks:
        w, h, kind = b["window"], b["host"], b.get("kind")
        if w not in {"primary": PRIMARY, "L": SUB_L, "M": SUB_M}.get(kind, ()):
            probs.append(f"armed block e{w}: kind {kind!r} does not fit the window")
        if b.get("seed") != 13 + w:
            probs.append(f"armed block e{w}: seed {b.get('seed')!r}, section 3 says {13 + w}")
        seq = expected.setdefault(h, [])
        seq += [(w, a, 0) for a in b["arms"]]
        for i, r in enumerate(reps):
            if r["host"] == h and r["after_block"] == w:
                tag = str(r.get("tag", ""))
                k = int(tag[3:]) if tag.startswith("rep") else sum(x[2] > 0 for x in seq) + 1
                seq.append((r["window"], "fifo", k))
                placed.add(i)
    probs += [f"armed repeat {r} follows no block of its host" for i, r in enumerate(reps) if i not in placed]
    real = {}
    for (w, a), r in canon.items():
        real.setdefault(r["host"], []).append((r["replay_start"], (w, a, 0), bool(r.get("from_rerun")), r["dir"]))
    for w, rs in repeats.items():
        for r in rs:
            real.setdefault(r["host"], []).append((r["replay_start"], (w, "fifo", repeat_tag(r)),
                                                   bool(r.get("from_rerun")), r["dir"]))
    missing = []
    for h, rows in real.items():
        seq = expected.get(h, [])
        if any(t is None for t, *_ in rows):
            probs.append(f"{h}: runs without timing_replay.json replay_start: {[d for t, *_, d in rows if t is None]}")
        orig = sorted((x for x in rows if not x[2] and x[0] is not None), key=lambda x: x[0])
        last = -1
        for _t, lab, _, d in orig:
            if lab not in seq:
                where = [g for g, sq in expected.items() if lab in sq]
                probs.append(f"{d}: e{lab[0]} {lab[1]}{' repeat' if lab[2] else ''} is "
                             + (f"armed on {where[0]}, ran on {h}" if where else "not in the armed list"))
                continue
            i = seq.index(lab)
            if i < last:
                probs.append(f"{d}: e{lab[0]} {lab[1]} ran out of the armed order on {h}")
            last = max(last, i)
        t_end = max((x[0] for x in orig), default=None)
        for t, lab, _, d in (x for x in rows if x[2]):
            if lab not in seq:
                probs.append(f"{d}: rerun of e{lab[0]} {lab[1]} is not in the armed list for {h}")
            if t_end is not None and t is not None and t <= t_end:
                probs.append(f"{d}: rerun started before the last original run on {h} (section 9: end of its queue)")
        done = {x[1] for x in rows}
        missing += [f"{h}: e{w} {a}{' repeat ' + str(k) if k else ''}" for w, a, k in seq if (w, a, k) not in done]
    for h, seq in expected.items():
        if h not in real:
            missing += [f"{h}: e{w} {a}" for w, a, _ in seq]
    return {"checked": True, "ok": not probs, "problems": probs, "missing": missing}


def module_check(rows: list[dict]) -> dict:
    """One module_sha256 (e13_arm.json) across every run read."""
    by = {}
    for r in rows:
        if r.get("arm") is not None:
            by.setdefault(r.get("module_sha256"), []).append(r["dir"])
    return {"ok": len(by) == 1 and None not in by and "" not in by,
            "values": {str(k): len(v) for k, v in by.items()},
            "runs_by_value": {str(k): v[:5] for k, v in by.items()} if len(by) > 1 else {}}


def _power_p(X: np.ndarray, alt: str, vectors: int) -> np.ndarray:
    """Sign-flip p of each row of X: exact for n <= EXACT_MAX, else one fixed set of `vectors` random sign vectors
    from default_rng(SEED) with (b + 1) / (B + 1)."""
    n = X.shape[1]
    if n <= EXACT_MAX:
        return np.array([signflip(x, alt)["p"] for x in X])
    s = np.concatenate(list(_sign_chunks(n, vectors)))
    out = []
    for j in range(0, len(X), 200):
        sums, obs = X[j:j + 200] @ s.T, X[j:j + 200].sum(axis=1, keepdims=True)
        hits = ((sums >= obs - 1e-12) if alt == "greater" else (sums <= obs + 1e-12) if alt == "less"
                else (np.abs(sums) >= np.abs(obs) - 1e-12)).sum(axis=1)
        out.append((hits + 1) / (vectors + 1))
    return np.concatenate(out)


def power_table(n: int, s_size: int = 5, draws: int = POWER_DRAWS, vectors: int = POWER_VECTORS) -> dict:
    """Section 7 recomputed at n with the sign-flip itself: per cell, `draws` normal log ratios (mean ln(1 + gain),
    the planning SD) from default_rng(POWER_SEED), power = the share whose p is below alpha. P1 and P2 one-sided at
    alpha/4 and alpha/2; P3 and P4 at alpha/4; S two-sided at alpha / size (Holm's first step); E (TOST) at a true
    tie, equivalent when both one-sided tests at 0.05 reject at +-ln(1 + m) (the 90% CI inside the margin)."""
    rng = np.random.default_rng(POWER_SEED)
    rows = []

    def cell(family, sd, gains, alt, alphas):
        for g in gains:
            p = _power_p(rng.normal(math.log1p(g), sd, size=(draws, n)), alt, vectors)
            for al in alphas:
                rows.append({"family": family, "sd": sd, "gain": g, "alpha": al, "power": float(np.mean(p < al))})

    for sd in (0.024, 0.038):
        cell("P1/P2", sd, (0.005, 0.01, 0.015, 0.02), "greater", (ALPHA / 4, ALPHA / 2))
    cell("P3/P4", 0.064, (0.03, 0.05), "greater", (ALPHA / 4,))
    cell(f"S ({s_size})", 0.024, (0.01, 0.015, 0.02), "two", (ALPHA / s_size,))
    X = rng.normal(0.0, 0.024, size=(draws, n))
    for m in TOST_M:
        d = math.log1p(m)
        ok = (_power_p(X + d, "greater", vectors) < 0.05) & (_power_p(X - d, "less", vectors) < 0.05)
        rows.append({"family": "E (TOST, true tie)", "sd": 0.024, "margin": m, "alpha": 0.05,
                     "power": float(np.mean(ok))})
    return {"n": n, "draws": draws, "method": "exact" if n <= EXACT_MAX else f"monte carlo, {vectors} vectors",
            "rows": rows}


TUNING_HOST = "host2"  # section 4 step 6: the demote tuning runs on host2 only
TUNING_TIE = 0.005
RATE_OF_FORM = {"demote_arr": "ewma", "demote_ropt": "ropt"}
CALIB_FORM = {v: k for k, v in RATE_OF_FORM.items()}  # calib_summary.json demote_rate, the runner's vocabulary


def demote_winner(other: list[dict], armed: dict | None, calib: dict | None = None) -> dict:
    """Section 4 step 6 (D501 SN1): from the c3/c4 tuning runs on host2, the form with the higher pooled mean V at
    k = 1 (sum of V x scored over sum of scored) wins; within 0.005 the tie goes to demote_ropt. The calibration
    driver's choice (calib_summary.json, demote_rate "ewma" or "ropt") is compared with this recomputation (D501
    ruling 1; score() refuses on a disagreement); with --armed the choice is also checked against each host's
    demote_rate there."""
    tun = [r for r in other if r.get("tuning_window") in ("c3", "c4") and r["arm"] in RATE_OF_FORM
           and r["host"] == TUNING_HOST and not r["refuse"]]
    pooled = {}
    for a in RATE_OF_FORM:
        rs = [r for r in tun if r["arm"] == a]
        n = sum(r["scored"] for r in rs)
        pooled[a] = {"runs": [r["dir"] for r in rs], "windows": sorted(r["tuning_window"] for r in rs),
                     "V1_pooled": sum(r["V"][1.0] * r["scored"] for r in rs) / n if n else None}
    va, vr = pooled["demote_arr"]["V1_pooled"], pooled["demote_ropt"]["V1_pooled"]
    winner = None if va is None or vr is None else "demote_arr" if va > vr + TUNING_TIE else "demote_ropt"
    out = {"forms": pooled, "winner": winner, "rate": RATE_OF_FORM.get(winner), "source": "recomputed from the c3/c4 "
           "tuning runs" + (", checked against calib_summary.json" if calib is not None else ""),
           "complete": all(v["windows"] == ["c3", "c4"] for v in pooled.values())}
    if calib is not None:
        if calib.get("demote_rate") not in CALIB_FORM:
            raise ValueError(f"calib_summary.json demote_rate {calib.get('demote_rate')!r} is not 'ewma' or 'ropt'")
        out["calib_host"], out["calib_choice"] = calib.get("host"), calib.get("demote_rate")
        out["tuning_runs_complete"] = all(  # SD1: all four c3/c4 tuning runs present, unrefused and scored
            v["windows"] == ["c3", "c4"] for v in pooled.values()) and all(r["scored"] > 0 for r in tun)
        out["calib_agrees"] = (calib.get("host") == TUNING_HOST and winner is not None
                               and CALIB_FORM.get(calib.get("demote_rate")) == winner)
    if armed is not None:
        arm_rates = {h: v.get("demote_rate") for h, v in (armed.get("hosts") or {}).items()}
        out["armed_demote_rate"] = arm_rates
        out["armed_agrees"] = None if winner is None else all(v == out["rate"] for v in arm_rates.values())
    return out


def parity_refusals(rows: list[dict], armed: dict | None) -> dict:
    """D501 SN2: per host, one decode_step_s, one ewma_init_bps where set and one mh_rate_bps where set, across the
    design-window runs. The reference is the armed list's host setting (decode_step, ewma_init, r_opt) when given,
    else the value most runs carry (ties: the earliest run's). Runs that differ are refused, by name."""
    keys = {"decode_step_s": "decode_step", "ewma_init_bps": "ewma_init", "mh_rate_bps": "r_opt"}
    ref, out = {}, []
    for h in HOSTS:
        hr = sorted((r for r in rows if r["host"] == h and "settings" in r), key=lambda r: r["replay_start"] or 0)
        for k, ak in keys.items():
            vals = [(r, _num(r["settings"][k])) for r in hr if not _blank(r["settings"][k])]
            if not vals:
                continue
            armed_v = _num(((armed or {}).get("hosts") or {}).get(h, {}).get(ak))
            if armed_v is not None:
                want = armed_v
            else:
                counts = {}
                for _, v in vals:
                    counts[v] = counts.get(v, 0) + 1
                want = max(counts, key=lambda v: (counts[v], -[x for _, x in vals].index(v)))
            ref[f"{h} {k}"] = want
            for r, v in vals:
                if v != want:
                    why = f"{k} {v!r} differs from {h}'s {want!r} (D501 SN2: one value per host)"
                    r["refuse"].append(why)
                    out.append(f"{r['name']}: {why}")
    return {"reference": ref, "refused": out}


def drift_robust(head: dict, trim: dict) -> None:
    """Section 8: a claim is robust to drift when the all-blocks headline and the trimmed sensitivity agree in sign
    and in the Holm decision. Marks each P, S and N contrast of head in place."""
    for fam in ("P", "S"):
        for name, c in head[fam]["contrasts"].items():
            t = trim[fam]["contrasts"][name]
            same = ((c["gm"] or 0) > 1) == ((t["gm"] or 0) > 1) and (c["holm_p"] < ALPHA) == (t["holm_p"] < ALPHA)
            c["drift"] = {"robust": same, "trimmed_gm": t["gm"], "trimmed_holm_p": t["holm_p"], "trimmed_n": t["n"]}
    for name, c in head["N"].items():
        t = trim["N"][name]
        same = ((c["gm"] or 0) > NI_MARGIN) == ((t["gm"] or 0) > NI_MARGIN) and c["non_inferior"] == t["non_inferior"]
        c["drift"] = {"robust": same, "trimmed_gm": t["gm"], "trimmed_holm_p": t["holm_p"], "trimmed_n": t["n"]}


def alone_ttft(d: Path) -> dict:
    """D493 W2: per-class alone TTFT from an alone (calib) run's served records; very_long's median against 0.7 B."""
    recs = [json.loads(x) for x in (Path(d) / "replay" / "requests.jsonl").read_text().splitlines() if x.strip()]
    out = {}
    for c in S.CLASSES:
        t = [r["first_token_s"] - r["arrival_s"] for r in recs if r["klass"] == c and E9.served(r)]
        out[c] = {"n": len(t), "median": statistics.median(t) if t else None, "budget": BUDGET[c],
                  "at_most_0.7B": None if not t else statistics.median(t) <= 0.7 * BUDGET[c]}
    out["very_long_check"] = out["very_long"]["at_most_0.7B"]
    return out


# ---- the whole score

def score(roots, rerun_roots=(), config=None, audit=None, armed=None, mc=MC, power_draws=POWER_DRAWS,
          power_vectors=POWER_VECTORS, calib=None) -> dict:
    E9.check_e5_score()
    armed_row = (armed or {}).get("row")
    if config and armed_row and config != armed_row:
        raise ValueError(f"--config {config} differs from the armed list's row {armed_row}")
    config = config or armed_row  # D501 SN3: the K row comes from --config or the armed list
    canon, repeats, replaced, other = collect(roots, rerun_roots, audit)
    tuning = demote_winner(other, armed, calib)
    if calib is not None and not tuning["tuning_runs_complete"]:
        raise ValueError("--calib-summary needs all four c3/c4 tuning runs on host2 present, unrefused and scored "
                         f"(found { {a: v['windows'] for a, v in tuning['forms'].items()} }; SD1)")
    if calib is not None and not tuning["calib_agrees"]:
        raise ValueError(f"calib_summary.json's demote choice {tuning['calib_choice']!r} (host "
                         f"{tuning['calib_host']}) disagrees with the c3/c4 recomputation {tuning['winner']!r} "
                         f"(V1 pooled: { {a: v['V1_pooled'] for a, v in tuning['forms'].items()} }; D501 ruling 1)")
    srcs = {r["rate_source"] for (_, a), r in canon.items() if a == "demote"}
    if tuning["rate"] is not None:
        demote_rate = tuning["rate"]  # D501 SN1: the c3/c4 tuning winner
    elif len(srcs) > 1:
        raise ValueError(f"demote runs used several rate sources {sorted(srcs)} and no tuning winner is derivable")
    else:
        demote_rate = next(iter(srcs), None)
    for (_, a), r in canon.items():  # demote, cascade, niyama and capdrop use the winner's rate source (section 5)
        if a in FAMILY_RATE and demote_rate is not None and r["rate_source"] != demote_rate:
            r["refuse"].append(f"rate_source {r['rate_source']!r}, the tuned demote rate is {demote_rate!r}")
    parity = parity_refusals(list(canon.values()) + [r for rs in repeats.values() for r in rs], armed)
    ran = tuple(a for a in TIER_A + ("niyama", "capdrop") if any(k[1] == a for k in canon))
    n_armed, arms = CONFIGS[config] if config else (None, ran)
    cut_arms = [a for a in ran if a not in arms]  # cut at the K update: reported descriptively, out of family S
    host_of, wprob = {}, {}
    for w in sorted({k[0] for k in canon}):
        rows = [r for (ww, _), r in canon.items() if ww == w]
        hosts = sorted({r["host"] for r in rows}, key=str)
        probs = [] if len(hosts) == 1 else [f"runs on several hosts {hosts}"]
        probs += S.window_checks([r for r in rows if not r["refuse"]])
        host_of[w] = hosts[0]
        if probs:
            wprob[w] = probs
    ok = {k: r for k, r in canon.items() if not r["refuse"] and k[0] not in wprob}
    # section 8 update rule: windows already run stay in, even beyond the row's N; the realized n is reported
    prim = [w for w in PRIMARY if any((w, a) in ok for a in arms)]
    complete = {h: [w for w in prim if host_of[w] == h and all((w, a) in ok for a in arms)] for h in HOSTS}
    dropped = [h for h in HOSTS if any(host_of[w] == h for w in prim) and len(complete[h]) < 2]
    wins = [w for w in prim if host_of[w] not in dropped]
    cells = {k: r for k, r in ok.items() if k[1] in arms}
    with_niyama = "niyama" in arms
    res = {"plan": "E13 v0.5", "label": "hardware", "config": config, "armed_n": n_armed, "demote_rate": demote_rate,
           "confirmatory": config is not None, "demote_tuning_choice": tuning, "parity": parity,
           "realized_n": len(wins), "beyond_armed_n": [w for w in wins if n_armed is not None and w >= n_armed],
           "cut_arms": cut_arms,
           "arms": list(arms), "windows": wins, "host_of": {f"e{w}": h for w, h in host_of.items()},
           "complete_blocks": {h: len(v) for h, v in complete.items()}, "dropped_hosts": dropped,
           "audit": "verdicts from --audit" if audit is not None else "verdicts from each run's e13_audit.json",
           "audit_missing": [r["name"] for r in canon.values() if r["arm"] in AUDITED and r.get("audit") is None],
           "window_problems": {f"e{w}": p for w, p in wprob.items()}, "reruns": replaced,
           "refused": {f"e{k[0]}_{k[1]}": r["refuse"] for k, r in canon.items() if r["refuse"]},
           "missing_cells": [f"e{w}_{a}" for w in wins for a in arms if (w, a) not in cells]}
    res |= families(cells, host_of, wins, with_niyama, mc)
    dr = drift(canon, repeats, host_of, other)
    cut = [w for w in wins if (h := dr["hosts"].get(host_of[w], {})).get("cut_after") is not None
           and min((r["replay_start"] or 0) for (ww, _), r in cells.items() if ww == w) > h["cut_after"]]
    if cut:
        trim = families(cells, host_of, [w for w in wins if w not in cut], with_niyama, mc)
        drift_robust(res, trim)
        res["drift_trimmed"] = {"left_out": cut, "label": "sensitivity; the headline uses all blocks"} | trim
    res["drift_note"] = ("flagged drift: see each contrast's drift.robust" if cut else "no flagged drift")
    res["order_check"] = order_check(canon, repeats, armed)
    res["module_check"] = module_check(list(canon.values()) + [r for rs in repeats.values() for r in rs] + other)
    ns = sorted({n for n in (n_armed, res["P"]["contrasts"]["P1"]["n"]) if n})
    res["power"] = [power_table(n, 5 if with_niyama else 3, power_draws, power_vectors) for n in ns]
    every = [(a, b) for _, a, b in P_FAM + S_FAM] + list(REPORTED)
    every = [(a, b) for a, b in every if a in arms and b in arms]
    rep = {"label": "reported, never tested; generalizes to windows of this hour of this trace only"}
    rep["tau_sweep"] = {f"{a}/{b}": {k: gm_at(cells, a, b, wins, k) for k in KS} for a, b in every}
    rep["token_weighted"] = {f"{a}/{b}": contrast(cells, host_of, a, b, wins, field="v_tok1", mc=mc, strata=False)
                             for a, b in every}
    rep["contrasts"] = {f"{a}/{b}": contrast(cells, host_of, a, b, wins, mc=mc) for a, b in REPORTED
                        if a in arms and b in arms}
    rep["trend"] = {name: trend(cells, wins, a, b) for name, a, b in P_FAM}
    rep["per_arm"] = per_arm(cells, wins, arms)
    rep["cut_arms_descriptive"] = per_arm(ok, wins, cut_arms) if cut_arms else {}
    rep["inversion"] = inversion(cells, wins)
    rep["drift"] = dr
    rep["load_check"] = {}
    for h in HOSTS:
        first = [w for w in prim if host_of[w] == h and (w, "fifo") in ok][:4]
        if first:
            n = sum(ok[(w, "fifo")]["scored"] for w in first)
            on = sum(ok[(w, "fifo")]["on_time"] * ok[(w, "fifo")]["scored"] for w in first) / n
            rep["load_check"][h] = {"windows": first, "fifo_on_time": on, "inside": LOAD_BAND[0] <= on <= LOAD_BAND[1]}
    rep["host_settings"] = {h: {a: sorted({json.dumps(r["settings"] | {"compress": r["compress"]}, sort_keys=True)
                                           for (w, aa), r in ok.items() if aa == a and host_of[w] == h and w in prim})
                                for a in arms} for h in HOSTS}
    tun = [r for r in other if r.get("tuning_window") and r["arm"] in DEMOTES and not r["refuse"]]
    rep["demote_tuning"] = {a: {"runs": [r["dir"] for r in tun if r["arm"] == a],
                                "V_pooled": ({k: sum(r["V"][k] * r["scored"] for r in tun if r["arm"] == a)
                                              / sum(r["scored"] for r in tun if r["arm"] == a) for k in KS}
                                             if any(r["arm"] == a for r in tun) else None)} for a in DEMOTES}
    for name, sub in (("L", SUB_L), ("M", SUB_M)):
        sw = [w for w in sub if any((w, a) in ok for a in TIER_A)]
        rep[f"subset_{name}"] = {"label": "exploratory", "windows": sw, "contrasts": {
            f"{a}/{b}": contrast(ok, host_of, a, b, sw, mc=mc, strata=False) for _, a, b in P_FAM + S_FAM[:3]}
            if sw else {}}
    res["reported"] = rep
    res["not_design_runs"] = [{"dir": r["dir"], "arm": r["arm"], "tuning_window": r.get("tuning_window"),
                               "refuse": r["refuse"]} for r in other]
    res["runs"] = {f"e{k[0]}_{k[1]}": {x: v for x, v in r.items() if x not in ("lateness_inf", "class_vsum", "ttft")}
                   for k, r in sorted(canon.items())}
    return _slim(res)


def _slim(v):
    if isinstance(v, float) and math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if isinstance(v, dict):
        return {str(k): _slim(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_slim(x) for x in v]
    return v


def summary(res: dict) -> str:
    t = res["demote_tuning_choice"]
    head = [] if res["confirmatory"] else [
        "NOT CONFIRMATORY: no armed K row (--config or --armed); family sizes follow whatever ran (D501 SN3)"]
    head.append(f"demote tuning: winner {t['winner']} (rate {t['rate']}; {t['source']}"
                + (f"; armed agrees: {t['armed_agrees']}" if "armed_agrees" in t else "") + ")"
                + f"; parity refusals: {len(res['parity']['refused'])}")
    lines = head + [
        f"E13 v0.5 (hardware): config {res['config']}, demote rate {res['demote_rate']}, arms {res['arms']}, "
        f"{len(res['windows'])} windows, dropped hosts {res['dropped_hosts']}, "
        f"{len(res['refused'])} refused runs, audit {res['audit']}"]
    for name, c in res["P"]["contrasts"].items():
        lines.append(f"{name} {c['contrast']}: gm {c['gm']} CI {c['ci']['0.95']} n {c['n']} Holm p {c.get('holm_p')} "
                     f"-> {c['reading']} {c.get('robust', '')} {c.get('claim', '')}".rstrip())
    for name, c in res["S"]["contrasts"].items():
        lines.append(f"{name} {c['contrast']}: gm {c['gm']} Holm p {c['holm_p']} -> {c['reading']}")
    lines.append(f"E: {res['E']['reading']} (90% CI {res['E']['ci90']})")
    for name, v in res["N"].items():
        lines.append(f"{name} {v['contrast']}: Holm p {v['holm_p']} -> {v['reading']}")
    for cand, t in res["T"].items():
        lines.append(f"T {cand}: {'pass' if t['pass'] else 'fail'} (tail by {t['a_tail'].get('used')})")
    lines.append(f"drift: {res['drift_note']}; run order: "
                 + ("not checked" if not res["order_check"]["checked"] else "ok" if res["order_check"]["ok"]
                    else f"{len(res['order_check']['problems'])} problems")
                 + f"; module_sha256: {'one' if res['module_check']['ok'] else res['module_check']['values']}")
    for pt in res["power"]:
        lines.append(f"power at n = {pt['n']} ({pt['method']}, {pt['draws']} draws):")
        lines += [f"  {r['family']} sd {r['sd']} " + (f"gain {r['gain']}" if "gain" in r else f"margin {r['margin']}")
                  + f" alpha {r['alpha']:.4g}: {r['power']:.2f}" for r in pt["rows"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--rerun", type=Path, nargs="*", default=[])
    ap.add_argument("--config", choices=sorted(CONFIGS), help="the armed K config (section 8)")
    ap.add_argument("--audit", type=Path, help="e13_audit.py's verdicts: JSON {run name: true or false}")
    ap.add_argument("--armed", type=Path, help="the armed list (e13_arm_list.py's JSON), for the run-order check")
    ap.add_argument("--calib-summary", type=Path, required=True,
                    help="host2's calib_summary.json (e13_calib.py): its demote choice is checked (D501 ruling 1)")
    ap.add_argument("--power-draws", type=int, default=POWER_DRAWS)
    ap.add_argument("--alone", type=Path, nargs="*", default=[], help="alone (calib) run dirs: per-class TTFT (W2)")
    ap.add_argument("--json", type=Path, default=ROOT / "results/engine_e13/score/e13.json")
    a = ap.parse_args()
    audit = json.loads(a.audit.read_text()) if a.audit else None
    armed = json.loads(a.armed.read_text()) if a.armed else None
    if a.config is None and not (armed or {}).get("row"):
        ap.error("the confirmatory score needs the armed K row: --config, or --armed with its row (D501 SN3)")
    calib = json.loads(a.calib_summary.read_text())
    res = score(a.roots, a.rerun, a.config, audit, armed, power_draws=a.power_draws, calib=calib)
    res["alone_ttft"] = {str(d): alone_ttft(d) for d in a.alone}
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(res, indent=1, default=str) + "\n")
    txt = summary(res)
    Path(str(a.json.with_suffix("")) + ".txt").write_text(txt)
    print(txt, end="")


if __name__ == "__main__":
    main()
