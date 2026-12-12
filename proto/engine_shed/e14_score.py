#!/usr/bin/env python3
"""E14 scorer (docs/explore/E14_PLAN.md v0.4, sections 6 and 9). Hardware data only.

Run directories are run_e14.sh's: <root>/<name>/{p0.log, d0.log, replay/requests.jsonl, replay/run.json,
replay_exit.txt, e14_arm.json, e14_audit.json}; <root>/excluded.txt lists items not launched (GPU not free). Names are
e14_<host>_w<j>_<arm>[_r<k>]. The arm and host come from e14_arm.json. The window comes from run.json's
slice_meta.start_s (w_j starts at trace second 36 j); only for a client crash without run.json does it come from the
name's w<j>. Warm-up: arrival_s < 6 / compress. The cascade tuning arms (cascade_ewma, cascade_ropt) are listed and
never scored.

Exit codes of the client (replay_exit.txt; section 9): 0 normal. 1 an uncaught client exception after launch: it may
be caused by the server, so it is an arm failure, never an exclusion: every scored request without a first token
counts as failed (cause client_crash), and a crash with no requests.jsonl scores q = worst = inf and V = on-time = 0.
Anything else (2, argument or configuration error; missing) is refused (configuration), and rerun.

Refusals (configuration, decided without any arm's outcome): no or bad e14_arm.json; an arm, host or E13 table
setting that does not fit (cascade: rate source ewma or ropt); a name or slice sha256 that disagrees; a slice that is
not E14's (slice_meta trace azure2023_conv, class_cuts [1314, 4090], max_prompt 30000, seed 0; review B2); no
requests.jsonl on exit 0; a missing server log or an engine restart; the p0.log config line disagreeing with
e14_arm.json; nokey above 0; an mh_fail line; a record whose slo is not its class budget; an audited arm without a
clean e14_audit.json; and, with --armed, a run not in its host's armed list or not at the armed compress and cascade
rate source. A window whose cells differ in slice sha256 or compress enters no contrast (listed). A refused cell is
replaced by its rerun (..._r<k>, lowest good k), else missing.

Failures by cause (E13's taxonomy plus client_crash): module_drop, client_close, client_timeout, engine_error,
client_crash. A failure window has at least one failed scored request.

Primary (section 6), srpt_cap (S) against cascade (C), over every window where both completed (FIFO missing does not
drop a window). q = e13_score's p99_with_failures (0 when nothing missed or failed).
- T1 sign test: S wins when q_S < q_C (inf above every finite value; equal values are ties, dropped); one-sided exact
  binomial p and its mirror.
- T2 ratio test: x = ln(q_S / q_C) over windows with both finite and above 0; one-sided sign-flip p and its mirror.
- F failure-window test: b = windows where only S fails, c = where only C fails; p_more = P(Bin(b + c, 1/2) >= b),
  the one-sided test that S fails more windows.
Reading in order: inconclusive when fewer than 12 untied windows in T1; mixed when one test favours S and the other's
mirror favours C; reversed when either mirror p < 0.05 (T2 only with 12 finite pairs); confirmed when T1 p < 0.05,
T2 p < 0.05 with 12 finite pairs (with fewer, T2 is descriptive and T1 plus F decide), and F does not reject
(p_more >= 0.05): an intersection-union rule, so no multiplicity correction; "not confirmed: more failure windows"
when those pass and F rejects; partial; else inconclusive. A worst-case sensitivity re-reads the primary with every
missing S cell as q = inf and a failure window and every missing C cell as q = 0 and no failure, over the armed
windows (or all windows with any cell).
Reference contrasts srpt_cap/fifo and cascade/fifo: T1 and T2 two-sided, worded better, worse or not distinguished.

usage: python e14_score.py ROOT... --armed ARMED.json... [--rerun ROOT ...] [--json OUT] [--mc N]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e9s_score as E9  # noqa: E402  (config_of, pct, served)
import e13_score as E13  # noqa: E402  (WANT, rate_source, config_refusals, parse, metrics, signflip, signflip_ci)

ARMS = ("fifo", "srpt_cap", "cascade")
TUNING = ("cascade_ewma", "cascade_ropt")
AUDITED = ("srpt_cap", "cascade")
HOSTS = ("host1", "host2", "host3")
WIN_S, NWIN, WARM_TRACE_S = 36.0, 97, 6.0
HELD_OUT = {6, 30, 54, 78}  # c1 to c4 (e14_plan.py)
SLICE = {"trace": "azure2023_conv", "class_cuts": [1314, 4090], "max_prompt": 30000, "seed": 0}
BUDGET = {"short": 2.0, "long": 6.0, "very_long": 10.0}
CAUSES = ("module_drop", "client_close", "client_timeout", "engine_error", "client_crash")
ALPHA, MIN_N = 0.05, 12
RERUN = re.compile(r"_r(\d+)$")
WIN_NAME = re.compile(r"_w(\d+)_")
TCP_FAIL = "batchTransferSync: transfer FAILED"  # Mooncake TCP batch failure (E13 diagnosis 1.3, q1_tefail.py)


def window_of(start_s) -> int | None:
    s = E13._num(start_s)
    if s is None:
        return None
    j = s / WIN_S
    return int(j) if j == int(j) and 0 <= j < NWIN and int(j) not in HELD_OUT else None


def arm_json(d: Path):
    f = d / "e14_arm.json"
    if not f.exists():
        return None, ["no e14_arm.json"]
    try:
        a = json.loads(f.read_text())
    except ValueError as e:
        return None, [f"e14_arm.json does not parse: {e}"]
    miss = [k for k in E13.ARM_KEYS if k not in a]
    if miss:
        return None, [f"e14_arm.json lacks {miss}"]
    if a["arm"] not in ARMS:
        return None, [f"not an E14 design arm: {a['arm']!r}"]
    ref = []
    if a["host"] not in HOSTS:
        ref.append(f"unknown host {a['host']!r}")
    if a["name"] != d.name:
        ref.append(f"e14_arm.json name {a['name']!r} is not the directory {d.name!r}")
    order, so, g, rate = E13.WANT[a["arm"]]
    if a["order"] != order or a["scav_order"] != so or (E13._num(a["scav_g"]) if g else a["scav_g"]) != (
            float(g) if g else ""):
        ref.append(f"order/scav_order/scav_g {a['order']!r}/{a['scav_order']!r}/{a['scav_g']!r} do not fit {a['arm']}")
    src = E13.rate_source(a)
    ok = {"LOGGED": src in ("", "EWMA"),
          "TUNED": (a["rate_source"], src) in (("ewma", "EWMA"), ("ropt", "MH_RATE"), ("ropt", "both"))}
    if not ok[rate]:
        ref.append(f"rate fields ({src or 'none'}, rate_source {a['rate_source']!r}) do not fit {a['arm']}")
    return a, ref


def audit_ok(d: Path) -> bool:
    try:
        out = json.loads((d / "e14_audit.json").read_text())
        return out["audited"] > 0 and out["mismatches"] == 0
    except (OSError, ValueError, KeyError, TypeError):
        return False


def q_of(lateness_inf: list[float]) -> float:
    """The primary statistic: e13_score's p99_with_failures, 0 when nothing missed or failed."""
    q = E9.pct(lateness_inf, 99)
    return 0.0 if q is None else float(q)


def armed_refusals(r: dict, a: dict, compress, armed: dict | None) -> list[str]:
    if armed is None:
        return []
    al = armed.get(r["host"])
    if al is None:
        return [f"no armed list for host {r['host']}"]
    if r["window"] not in {b["window"] for b in al["blocks"]}:
        return [f"window {r['window']} is not in {r['host']}'s armed list"]
    st = al.get("settings", {})
    out = []
    if compress is not None and st.get("compress") is not None and float(st["compress"]) != compress:
        out.append(f"compress {compress} is not the armed {st['compress']}")
    if a["arm"] == "cascade" and st.get("demote_rate") and a["rate_source"] != st["demote_rate"]:
        out.append(f"cascade rate source {a['rate_source']!r} is not the armed {st['demote_rate']!r}")
    return out


def load(d: Path, armed: dict | None = None) -> dict:
    a, refuse = arm_json(d)
    r = {"name": d.name, "refuse": refuse, "arm": None if a is None else a["arm"],
         "host": None if a is None else a["host"], "window": None}
    if a is None:
        return r
    ex = (d / "replay_exit.txt").read_text().strip() if (d / "replay_exit.txt").exists() else "missing"
    if ex not in ("0", "1"):
        refuse.append(f"client exit {ex} (configuration or infrastructure; rerun)")
    crash = ex == "1"
    rj = d / "replay" / "run.json"
    run = json.loads(rj.read_text()) if rj.exists() else None
    meta = (run or {}).get("slice_meta") or {}
    c = E13._num(meta.get("compress"))
    if run is not None:
        if run.get("slice_sha256") != a["slice_sha256"]:
            refuse.append("run.json slice_sha256 is not e14_arm.json's")
        r["window"] = window_of(meta.get("start_s"))
        bad = {k: meta.get(k) for k, v in SLICE.items() if meta.get(k) != v}
        if bad:
            refuse.append(f"not an E14 slice: {bad}")
        if not c:
            refuse.append("no slice_meta.compress in run.json")
    elif crash and (m := WIN_NAME.search(d.name)):
        j = int(m.group(1))
        r["window"] = j if 0 <= j < NWIN and j not in HELD_OUT else None
    else:
        refuse.append("no replay/run.json")
    if r["window"] is None:
        refuse.append("not a design window")
    r |= {"slice_sha256": a["slice_sha256"], "compress": c, "exit": ex}
    logs = {f: (d / f).read_text(errors="replace") for f in ("p0.log", "d0.log") if (d / f).exists()}
    if len(logs) < 2:
        refuse.append("a server log is missing")
    elif any(len(set(re.findall(r"PID(\d+)", t))) != 1 for t in logs.values()):
        refuse.append("an engine restarted during the run")
    p0 = logs.get("p0.log", "")
    refuse += E13.config_refusals(E9.config_of(p0) if E13.CONFIG.search(p0) else None, a)
    ev = E13.parse(p0)
    if sum(int(E13._num(f.get("nokey")) or 0) for t, f in ev if t == "window"):
        refuse.append("module nokey count above 0")
    if any(t == "mh_fail" for t, _ in ev):
        refuse.append("an mh_fail line on a never-drop arm")
    if r["arm"] in AUDITED and not audit_ok(d):
        refuse.append("order audit (e14_audit.json) missing, a mismatch, or no picks")
    if r["window"] is not None and r["host"] in HOSTS:
        refuse += armed_refusals(r, a, c, armed)
    req = d / "replay" / "requests.jsonl"
    recs = [json.loads(x) for x in req.read_text().splitlines() if x.strip()] if req.exists() else None
    if recs is None and not crash:
        refuse.append("no replay/requests.jsonl")
    if recs and any(BUDGET.get(x.get("klass")) != x.get("slo") for x in recs):
        refuse.append("a record whose slo is not its class budget")
    if refuse:
        return r
    tcp = (logs.get("p0.log", "") + logs.get("d0.log", "")).count(TCP_FAIL)
    if recs is None or not c:  # a client crash before anything was written: the whole run failed
        return r | {"scored": None, "q": math.inf, "worst": math.inf, "V1": 0.0, "on_time": 0.0,
                    "failures": dict.fromkeys(CAUSES, 0) | {"client_crash": None}, "fail_window": True,
                    "crash_unscored": True, "tcp_fail": tcp}
    m = E13.metrics(recs, WARM_TRACE_S / c, set())
    fail = {k: m["failures"].get(k, 0) for k in CAUSES}
    if crash:  # every unanswered request of a crashed client is a client_crash failure, not a close or an error
        fail = dict.fromkeys(CAUSES, 0) | {"client_crash": m["failed"]}
    return r | {"scored": m["scored"], "q": q_of(m["lateness_inf"]), "worst": max(m["lateness_inf"], default=0.0),
                "V1": m["V"][1.0], "on_time": m["on_time"], "failures": fail, "fail_window": m["failed"] > 0,
                "crash_unscored": False, "tcp_fail": tcp}


def _arm_of_name(name: str) -> str | None:
    base = RERUN.sub("", name)
    return next((a for a in sorted(ARMS + TUNING, key=len, reverse=True) if base.endswith("_" + a)), None)


def collect(roots, rerun_roots=(), armed: dict | None = None) -> dict:
    """cells {(window, arm): run}; originals first, a refused or missing original replaced by its lowest good rerun."""
    def dirs(rs):
        return [d for root in rs for d in sorted(Path(root).iterdir()) if (d / "e14_arm.json").exists()]

    tuning = [d.name for d in dirs(list(roots) + list(rerun_roots))
              if json.loads((d / "e14_arm.json").read_text()).get("arm") in TUNING]
    runs = [load(d, armed) for d in dirs(roots) if d.name not in tuning]
    reruns = [load(d, armed) for d in dirs(rerun_roots) if d.name not in tuning]
    cells, refused = {}, []
    for r in runs:
        if RERUN.search(r["name"]):
            reruns.append(r)
            continue
        if r["refuse"]:
            refused.append(r)
            continue
        key = (r["window"], r["arm"])
        if key in cells:
            raise ValueError(f"two original runs of window {key[0]} arm {key[1]}: {cells[key]['name']}, {r['name']}")
        cells[key] = r
    for r in sorted(reruns, key=lambda x: int(m.group(1)) if (m := RERUN.search(x["name"])) else 0):
        if r["refuse"]:
            refused.append(r)
        elif (r["window"], r["arm"]) not in cells:
            cells[(r["window"], r["arm"])] = r | {"rerun": True}
    problems = {}
    for w in sorted({k[0] for k in cells}):
        cs = [cells[(w, a)] for a in ARMS if (w, a) in cells and not cells[(w, a)].get("crash_unscored")]
        if len({x["slice_sha256"] for x in cs}) > 1 or len({x["compress"] for x in cs}) > 1:
            problems[w] = "cells differ in slice sha256 or compress"
    for w in problems:
        for a in ARMS:
            cells.pop((w, a), None)
    excluded = [x.split()[1] for root in roots if (Path(root) / "excluded.txt").exists()
                for x in (Path(root) / "excluded.txt").read_text().splitlines() if len(x.split()) > 1]
    return {"cells": cells, "refused": refused, "window_problems": problems, "excluded": excluded, "tuning": tuning}


def sign_test(qa: list[float], qb: list[float]) -> dict:
    wins = sum(a < b for a, b in zip(qa, qb, strict=True))
    losses = sum(a > b for a, b in zip(qa, qb, strict=True))
    n = wins + losses
    p_less = float(binom.sf(wins - 1, n, 0.5)) if n else 1.0
    p_rev = float(binom.sf(losses - 1, n, 0.5)) if n else 1.0
    return {"n_windows": len(qa), "n_untied": n, "wins": wins, "losses": losses, "ties": len(qa) - n,
            "p_less": p_less, "p_reverse": p_rev, "p_two": min(1.0, 2 * min(p_less, p_rev))}


def ratio_test(qa: list[float], qb: list[float], mc: int) -> dict:
    x = [math.log(a / b) for a, b in zip(qa, qb, strict=True)
         if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0]
    if not x:
        return {"n": 0, "p_less": 1.0, "p_reverse": 1.0, "p_two": 1.0, "gm": None, "ci95": None}
    lo, hi = E13.signflip_ci(x, 0.95, mc)
    return {"n": len(x), "gm": math.exp(statistics.fmean(x)), "ci95": [math.exp(lo), math.exp(hi)],
            "p_less": E13.signflip(x, "less", mc)["p"], "p_reverse": E13.signflip(x, "greater", mc)["p"],
            "p_two": E13.signflip(x, "two", mc)["p"]}


def fail_test(fa: list[bool], fb: list[bool]) -> dict:
    b = sum(x and not y for x, y in zip(fa, fb, strict=True))
    c = sum(y and not x for x, y in zip(fa, fb, strict=True))
    return {"windows": len(fa), "only_a": b, "only_b": c, "both": sum(x and y for x, y in zip(fa, fb, strict=True)),
            "p_more": float(binom.sf(b - 1, b + c, 0.5)) if b + c else 1.0}


def reading(t1: dict, t2: dict, f: dict) -> str:
    """Section 6's reading of the primary. T2 counts either way only with 12 finite pairs."""
    if t1["n_untied"] < MIN_N:
        return "inconclusive (fewer than 12 untied windows)"
    s1, r1 = t1["p_less"] < ALPHA, t1["p_reverse"] < ALPHA
    s2, r2 = (t2["n"] >= MIN_N and t2["p_less"] < ALPHA), (t2["n"] >= MIN_N and t2["p_reverse"] < ALPHA)
    if (s1 and r2) or (s2 and r1):
        return "mixed: the two tests point opposite ways"
    if r1 or r2:
        return "reversed"
    if s1 and (s2 or t2["n"] < MIN_N):  # N2: with fewer than 12 finite pairs T2 is descriptive only
        return "confirmed" if f["p_more"] >= ALPHA else "not confirmed: srpt_cap has significantly more failure windows"
    if s1:
        return "partial: wins more windows, magnitude not shown"
    if s2:
        return "partial: lower where both finite, not on win counts"
    return "inconclusive"


def ref_label(t1: dict, t2: dict) -> str:
    """Reference contrasts, two-sided at 0.05: better (lower tail), worse, mixed or not distinguished."""
    dirs = set()
    if t1["p_two"] < ALPHA:
        dirs.add("better" if t1["wins"] > t1["losses"] else "worse")
    if t2["n"] >= MIN_N and t2["p_two"] < ALPHA:
        dirs.add("better" if t2["gm"] < 1 else "worse")
    return "not distinguished" if not dirs else dirs.pop() if len(dirs) == 1 else "mixed"


def _v_ratio(cells, ws, a, b, mc) -> dict:
    v = [math.log(cells[(w, a)]["V1"] / cells[(w, b)]["V1"]) for w in ws
         if cells[(w, a)]["V1"] > 0 and cells[(w, b)]["V1"] > 0]
    if not v:
        return {"n": 0, "gm": None, "ci95": None}
    lo, hi = E13.signflip_ci(v, 0.95, mc)
    return {"n": len(v), "gm": math.exp(statistics.fmean(v)), "ci95": [math.exp(lo), math.exp(hi)],
            "windows_left_out_V0": len(ws) - len(v)}


def fail_counts(cells, ws, arm) -> dict:
    """Failed scored requests and failure windows of one arm over windows ws; a crashed run with no record counts
    as a failure window and as an unknown number of requests (crash_runs_unrecorded)."""
    rs = [cells[(w, arm)] for w in ws]
    return {"requests": sum(v or 0 for r in rs for v in r["failures"].values()),
            "windows": sum(r["fail_window"] for r in rs),
            "crash_runs_unrecorded": sum(bool(r.get("crash_unscored")) for r in rs)}


def contrast(cells, a: str, b: str, mc: int, primary: bool) -> dict:
    ws = sorted(w for w in {k[0] for k in cells} if (w, a) in cells and (w, b) in cells)
    qa, qb = [cells[(w, a)]["q"] for w in ws], [cells[(w, b)]["q"] for w in ws]
    t1, t2 = sign_test(qa, qb), ratio_test(qa, qb, mc)
    f = fail_test([cells[(w, a)]["fail_window"] for w in ws], [cells[(w, b)]["fail_window"] for w in ws])
    hosts = sorted({cells[(w, a)]["host"] for w in ws})
    out = {"pair": f"{a}/{b}", "windows": ws, "T1_sign": t1, "T2_ratio": t2, "F_fail_windows": f,
           "per_host_sign": {h: sign_test([cells[(w, a)]["q"] for w in ws if cells[(w, a)]["host"] == h],
                                          [cells[(w, b)]["q"] for w in ws if cells[(w, a)]["host"] == h])
                             for h in hosts},
           "V1_ratio": _v_ratio(cells, ws, a, b, mc),
           "failed": {a: fail_counts(cells, ws, a), b: fail_counts(cells, ws, b)},
           "worst": sign_test([cells[(w, a)]["worst"] for w in ws], [cells[(w, b)]["worst"] for w in ws])}
    out["reading"] = reading(t1, t2, f) if primary else ref_label(t1, t2)
    return out


def worst_case(cells, windows, mc: int) -> dict:
    """Missing S: q = inf and a failure window; missing C: q = 0 and none (section 9)."""
    qa, qb, fa, fb, n_miss = [], [], [], [], 0
    for w in windows:
        s, c = cells.get((w, "srpt_cap")), cells.get((w, "cascade"))
        if s is None and c is None:
            continue
        n_miss += s is None or c is None
        qa.append(math.inf if s is None else s["q"])
        qb.append(0.0 if c is None else c["q"])
        fa.append(True if s is None else s["fail_window"])
        fb.append(False if c is None else c["fail_window"])
    t1, t2, f = sign_test(qa, qb), ratio_test(qa, qb, mc), fail_test(fa, fb)
    return {"windows": len(qa), "windows_with_a_missing_cell": n_miss, "T1_sign": t1, "T2_ratio": t2,
            "F_fail_windows": f, "reading": reading(t1, t2, f)}


def per_arm(col: dict, armed_windows: list[int] | None) -> dict:
    cells, out = col["cells"], {}
    wins = armed_windows if armed_windows is not None else sorted({k[0] for k in cells})
    for arm in ARMS:
        rs = [r for (w, a), r in sorted(cells.items(), key=lambda kv: kv[0][0]) if a == arm]
        fin = [r["worst"] for r in rs if math.isfinite(r["worst"])]
        out[arm] = {
            "runs": len(rs), "reruns_used": sum(bool(r.get("rerun")) for r in rs),
            "mean_V1": statistics.fmean(r["V1"] for r in rs) if rs else None,
            "mean_on_time": statistics.fmean(r["on_time"] for r in rs) if rs else None,
            "windows_q_inf": sum(not math.isfinite(r["q"]) for r in rs),
            "worst_finite_s": max(fin, default=None), "windows_worst_inf": len(rs) - len(fin),
            "failures_by_cause": {k: sum(r["failures"][k] or 0 for r in rs) for k in CAUSES},
            "failure_windows_by_cause": {k: sum(r["failures"][k] is None or r["failures"][k] > 0 for r in rs)
                                         for k in CAUSES},
            "failure_windows": sum(r["fail_window"] for r in rs),
            "client_crash_runs": sum(r["exit"] == "1" for r in rs),
            "tcp_fail": sum(r["tcp_fail"] for r in rs),
            "refused": sum(r["arm"] == arm for r in col["refused"]),
            "excluded_gpu_not_free": sum(_arm_of_name(n) == arm for n in col["excluded"]),
            "missing": [w for w in wins if (w, arm) not in cells]}
    return out


def _fails(name: str, f: dict) -> str:
    extra = f" (plus {f['crash_runs_unrecorded']} crashed runs with no record)" if f["crash_runs_unrecorded"] else ""
    return f"{name} failed {f['requests']} requests in {f['windows']} windows{extra}"


def headline(p: dict, refs: dict) -> str:
    """Section 6's fixed wording, filled from the numbers (no claim beyond the reading)."""
    v = p["V1_ratio"]
    if v["gm"] is None:
        cost = "utility not compared"
    else:
        word = "cost" if v["gm"] < 1 else "gain"
        cost = (f"at a utility {word} of {abs(1 - v['gm']) * 100:.1f}% (V ratio {v['gm']:.3f}, 95% CI "
                f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}])")
    fails = (f"{_fails('srpt_cap', p['failed']['srpt_cap'])} and {_fails('cascade', p['failed']['cascade'])} "
             f"of {len(p['windows'])}")
    sf = refs["srpt_cap/fifo"]["reading"]
    fifo = {"not distinguished": "not distinguished from FIFO; mechanism untested",
            "better": "srpt_cap's tail is lower than FIFO's", "worse": "FIFO's tail is lower than srpt_cap's",
            "mixed": "srpt_cap against FIFO is mixed"}[sf]
    t2 = "" if p["T2_ratio"]["n"] >= MIN_N else (
        f"; with {p['T2_ratio']['n']} finite pairs the size of the gap is descriptive only (GM "
        f"{'n/a' if p['T2_ratio']['gm'] is None else format(p['T2_ratio']['gm'], '.3f')})")
    if p["reading"] == "confirmed":
        return (f"srpt_cap has a lower within-run tail lateness, censored at the client close, than Cascade's "
                f"least-late order in our low-priority tier, {cost}; {fails}; {fifo}{t2}.")
    return f"Primary reading: {p['reading']}; {cost}; {fails}; {fifo}{t2}."


def score(roots, rerun_roots=(), armed_lists=(), mc: int = E13.MC) -> dict:
    armed = {al["host"]: al for al in armed_lists} or None
    col = collect(roots, rerun_roots, armed)
    cells = col["cells"]
    armed_windows = sorted(b["window"] for al in armed_lists for b in al["blocks"]) if armed_lists else None
    prim = contrast(cells, "srpt_cap", "cascade", mc, primary=True)
    refs = {"srpt_cap/fifo": contrast(cells, "srpt_cap", "fifo", mc, primary=False),
            "cascade/fifo": contrast(cells, "cascade", "fifo", mc, primary=False)}
    wc_windows = armed_windows if armed_windows is not None else sorted({k[0] for k in cells})
    incomplete = [w for w in sorted({k[0] for k in cells}) if any((w, a) not in cells for a in ARMS)]
    return {"plan": "E14_PLAN v0.4", "label": "hardware", "primary": prim,
            "worst_case": worst_case(cells, wc_windows, mc), "reference": refs,
            "headline": headline(prim, refs), "per_arm": per_arm(col, armed_windows),
            "incomplete_blocks": incomplete, "window_problems": col["window_problems"],
            "refused": [{"name": r["name"], "why": r["refuse"]} for r in col["refused"]],
            "excluded": col["excluded"], "tuning_runs": col["tuning"],
            "reruns_used": sorted(r["name"] for r in cells.values() if r.get("rerun"))}


def _json_safe(o):
    if isinstance(o, float) and not math.isfinite(o):
        return "inf" if o > 0 else ("-inf" if o < 0 else "nan")
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_json_safe(v) for v in o]
    return o


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--armed", nargs="+", type=Path, required=True, help="every host's armed list (e14_plan.py)")
    ap.add_argument("--rerun", nargs="*", type=Path, default=[])
    ap.add_argument("--json", type=Path)
    ap.add_argument("--mc", type=int, default=E13.MC)
    a = ap.parse_args(argv)
    res = _json_safe(score(a.roots, a.rerun, [json.loads(p.read_text()) for p in a.armed], a.mc))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(res["headline"])
    print(json.dumps({"primary": res["primary"]["reading"], "worst_case": res["worst_case"]["reading"],
                      "per_arm": res["per_arm"]}, indent=1))


if __name__ == "__main__":
    main()
