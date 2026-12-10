#!/usr/bin/env python3
"""E9 alternative S scorer, v1.0 (DESIGN_ENGINE_SHED "E9 alternative S", S.3, S.4 and S.8; D334, D336, D337, D339).
Laptop only. Proof of concept; lab-engineer review before any use.

e5_score.py is imported, not edited; its sha256 must equal E6's pin (874ea643...; one pin with commit 900ce90, D337
N6), else the scorer exits. From it: load_run, window_checks, expected_scored, contrast, signflip_p, signflip_ci, holm,
collect (E5's runs, for the drift check only), ALPHA, MIN_RATIO, CONFOUND, AA_BAR_MIN and CLASSES. e5_pilot.met
decides on time.

v1.0's settings (S.10, D339): V1_ORDER = arrival, V1_G = 2. mh_reorder runs at G = inf with REORDER_ORDER, which is
V1_ORDER when that is arrival or srpt and arrival when it is cap or mh (D336 ruling 3). Every mh_scav and mh_reorder
run must show these in its config line, else it is refused.

Runs: NAME = ^e9s_c0\\.1_([wd])(\\d+)_(fifo|mh_opt|mh_scav|mh_reorder)$ under v3_e9s; k is 0 to 9 for w and 0 to 3 for
d. A key appears once across ROOTs; a run under --rerun replaces only a refused original, once.
Per run: S.load_run's refusals; the config refusals; the plumbing refusals of S.8 from the p0.log lines (scav, pick
with bg= and kept_ready=, mh_fail with or without kind=cap, bgwait, window nokey=); a shared p0 or d0 PID between two
runs refuses both. A run of mh_scav or mh_reorder with no scav line is flagged, not refused (D337 N5).
Run order (I6): checked against e9_plan.py's run_order.json (--plan): per window the runs' replay_start follow the
stored arm order, windows follow the stored window order, reruns come after every original, and each run's slice
sha256 is the stored one. Without --plan the order reads "not checked" and the family is not scorable.
Family S: w0 to w9 (fifo, mh_opt and mh_scav required) plus every d window whose three runs exist unrefused and whose
window check passes (n = 10 to 14; D337 N8). H9a = mh_scav / fifo (superiority), H9n = mh_scav / mh_opt
(non-inferiority at 0.95), Holm over two, class guards, confound labels, the minimum-victim rule, the victims' served
share, outcomes 1, 1b, 2 and 3 (B3), the FIFO band and the window label; w-only and d-only sensitivities; the power
figures recomputed. Reported, never tested: mh_opt / fifo, mh_reorder / fifo, mh_opt / mh_reorder, S.3's metrics
per arm, window and pooled (served share, victims, both late tails, cap excess, FIFO beyond the cap, failed shares,
bgwait with D337 N3's reading, TPOT), and the drift check of E9's fifo against E5's fifo on w0 to w9.

Amendment A1 (D343, D344; before any run): arms fifo_late (late shedding) and fifo_mh (FIFO send order with mh_opt's
walk; predictive shedding), with their config and plumbing refusals. H9s = mh_opt / fifo_late is its own one-test
family outside Holm: exact one-sided sign-flip p < 0.05, gm >= 1.05 and the class guard, with D344's two readings.
Reported with CIs, never tested: fifo_late / fifo, mh_reorder / fifo, mh_opt / mh_reorder, mh_opt / fifo_mh and
fifo_mh / fifo_late, over the family's windows where both runs exist (cut d runs are left out); an arm whose w runs
were cut (D344 steps 5 and 6) makes its readings void. Every arm also reports the prompt-token-weighted on-time share
and, as a diagnostic not comparable across arms, the on-time share among requests not failed by the module. The
cells are labeled; no interaction is estimated.

Missing runs (the re-check's R2): every run of run_order.json that is missing must be explained by the declared cut
step (--cut N, D344 item 6); one that is not is an order problem, and the explained ones are listed as cut_runs.

usage: python e9s_score.py ROOT... [--rerun ROOT ...] [--slices DIR] [--plan RUN_ORDER.json] [--cut N]
           [--e5-roots ROOT ... [--e5-rerun ROOT ...]] [--json OUT]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
E5_SCORE_PIN = "874ea643b4e57c80a1d70fba2b4377d2a08d5496b13c9f37cc7176fb7e5d4679"  # E6's pin (D219, D337 N6)
import e5_pilot as P  # noqa: E402
import e5_score as S  # noqa: E402
import e9_plan as PL  # noqa: E402  (slice names and the stored run order)

C = 0.1
WARM = 6.0 / C
R_OPT = 2160000000.0  # S.1, D270
STEP = 0.01
V1_ORDER = "arrival"  # S.10's result (D339)
V1_G = 2.0  # S.10's result (D339)
REORDER_ORDER = "arrival" if V1_ORDER in ("cap", "mh") else V1_ORDER  # D336 ruling 3
NI_MARGIN = 0.95  # H9n
MIN_VICTIM_SHARE = 0.01  # S.4, as E5c's minimum drops
VICTIM_BAR = 0.5  # S.4 rule 1
BGWAIT_HI_S = 0.5  # D337 N3
INVERSION_SHARE = 0.05  # D337 N3
BUDGET = {"short": 2.0, "long": 6.0, "very_long": 10.0}  # make_slice.CLASSES (a test pins it)
RANKS = (0, 1, 2)  # the class ranks with a budget (the module's RANK_BUDGET)
ARMS = PL.ARMS  # fifo, mh_opt, mh_scav, mh_reorder, fifo_late (D343), fifo_mh (D344)
FAMILY_ARMS = ("fifo", "mh_opt", "mh_scav")
SCAV_ARMS = ("mh_scav", "mh_reorder")
K_RANGE = {"w": range(10), "d": range(4)}
NAME = re.compile(r"^e9s_c0\.1_([wd])(\d+)_(fifo|mh_opt|mh_scav|mh_reorder|fifo_late|fifo_mh)$")
CUT_STEP = {"fifo_mh": 5, "mh_reorder": 6}  # D344 item 6: those w runs cut, readings needing the arm are void
CONFIG = re.compile(r"TRANSFER_ORDER config Config\((.*)\)")
LINE = re.compile(r"TRANSFER_ORDER (scav|pick|mh_fail|bgwait|window) (.*)$")
KV = re.compile(r"(\w+)=(\S+)")
PID = re.compile(r"PID(\d+)")
WANT = {
    "fifo": {"order": "fifo", "mh_rate_bps": None, "throttle_bps": None},
    "mh_opt": {"order": "mh", "mh_rate_bps": R_OPT, "throttle_bps": None, "decode_step_s": STEP},
    "mh_scav": {"order": "mh_scav", "mh_rate_bps": R_OPT, "throttle_bps": None, "decode_step_s": STEP,
                "scav_order": V1_ORDER, "scav_g": V1_G},
    "mh_reorder": {"order": "mh_scav", "mh_rate_bps": R_OPT, "throttle_bps": None, "decode_step_s": STEP,
                   "scav_order": REORDER_ORDER, "scav_g": math.inf},
    "fifo_late": {"order": "fifo_late", "mh_rate_bps": None, "throttle_bps": None, "decode_step_s": STEP},  # D343
    "fifo_mh": {"order": "fifo_mh", "mh_rate_bps": R_OPT, "throttle_bps": None, "decode_step_s": STEP},  # D344
}
POWER_CASES = [(sd, name, ratio) for sd in (0.090, 0.061)
               for name, ratio in (("H9a", 1.10), ("H9a", 1.05), ("H9n", 1.00), ("H9n", 0.98))]
SLIM = ("lateness", "lateness_by_class", "lateness_inf", "tpot", "bgwait_waits", "victim_rooms", "send_order_rids")


def check_e5_score() -> None:
    got = hashlib.sha256(Path(S.__file__).read_bytes()).hexdigest()
    if got != E5_SCORE_PIN:
        sys.exit(f"e5_score.py sha256 {got} differs from E6's pin {E5_SCORE_PIN}: refusing to score")


def key_of(name: str):
    m = NAME.match(name)
    if not m:
        return None
    kind, k, arm = m.group(1), int(m.group(2)), m.group(3)
    if k not in K_RANGE[kind]:
        raise ValueError(f"{name}: window {kind}{k} is outside {kind}0 to {kind}{K_RANGE[kind][-1]}")
    return kind, k, arm


def wname(kind: str, k: int) -> str:
    return f"{kind}{k}"


# ---- config

def _value(v: str):
    v = v.strip()
    if v == "None":
        return None
    if v[:1] in "'\"":
        return v.strip("'\"")
    try:
        return float(v)
    except ValueError:
        return v


def config_of(p0: str) -> dict | None:
    m = CONFIG.search(p0)
    if m is None:
        return None
    return {k: _value(v) for k, v in re.findall(r"(\w+)=([^,]+)", m.group(1))}


def config_refusals(cfg: dict | None, arm: str) -> list[str]:
    if cfg is None:
        return ["no TRANSFER_ORDER config line in p0.log"]
    out = [f"config {k}={cfg.get(k)!r}, expected {v!r}" for k, v in WANT[arm].items() if cfg.get(k) != v]
    if arm not in SCAV_ARMS and (cfg.get("scav_order") is not None or cfg.get("scav_g") is not None):
        out.append(f"scav_order or scav_g set on a {arm} run")
    return out


# ---- log lines

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_lines(p0: str) -> list[tuple[str, dict]]:
    out = []
    for x in p0.splitlines():
        m = LINE.search(x)
        if m:
            out.append((m.group(1), dict(KV.findall(m.group(2)))))
    return out


def analyze(arm: str, p0: str, recs: list[dict]) -> tuple[dict, list[str]]:
    """S.8's per-run log counts, victims, bgwait and plumbing refusals."""
    ev = parse_lines(p0)
    arrival = {int(r["room"]): r["arrival_s"] for r in recs if r.get("room") is not None}
    met = {int(r["room"]) for r in recs if r.get("room") is not None and P.met(r)}

    def scored(room):
        return arrival.get(room, -1.0) >= WARM

    errored = {int(r["room"]) for r in recs if r.get("room") is not None and r.get("error") is not None}
    scav_at, fail_at, caps, walks, bgw, nokey, picks = {}, {}, [], [], [], 0, []
    for i, (t, f) in enumerate(ev):
        room = int(f["room"]) if f.get("room", "").lstrip("-").isdigit() else None
        if t == "scav":
            scav_at.setdefault(room, i)
        elif t == "mh_fail":
            fail_at.setdefault(room, i)
            (caps if f.get("kind") == "cap" else walks).append((room, f.get("kind"), i))
        elif t == "bgwait":
            bgw.append((room, _num(f.get("wait_ub_s"))))
        elif t == "window":
            nokey += int(_num(f.get("nokey")) or 0)
        elif t == "pick":
            picks.append((i, room, f))

    def split(rooms):
        rooms = list(rooms)
        sc = sum(scored(r) for r in rooms)
        return {"scored": sc, "warmup": len(rooms) - sc}

    cap_bg = [r for r, _, i in caps if r in scav_at and scav_at[r] < i]
    cap_kept = [r for r, _, i in caps if not (r in scav_at and scav_at[r] < i)]
    other_kind = [r for r, k, _ in walks if k is not None]
    lates = [(r, k, i) for r, k, i in walks if k == "late"]
    plain = [r for r, k, _ in walks if k is None]
    n = {"scav": split(scav_at), "cap": split(r for r, _, _ in caps), "cap_bg": split(cap_bg),
         "cap_kept": split(cap_kept), "walk": split(r for r, k, _ in walks if k is None),
         "other_kind": len(other_kind), "late": split(r for r, _, _ in lates), "bgwait": split(r for r, _ in bgw),
         "picks": len(picks),
         "nokey_window_sum": nokey}
    ref = []

    def total(k):
        return n[k]["scored"] + n[k]["warmup"]
    if arm == "fifo" and (total("scav") or caps or walks or bgw):
        ref.append("fifo with a scav, mh_fail or bgwait line")
    if arm == "mh_opt" and (total("scav") or caps or other_kind or bgw):
        ref.append("mh_opt with a scav, kind= or bgwait line")
    if arm == "mh_scav" and (total("walk") or other_kind):
        ref.append("mh_scav with a walk failure (an mh_fail line without kind=cap)")
    if arm == "mh_reorder" and (caps or walks):
        ref.append("mh_reorder with an mh_fail line")
    if arm == "fifo_late" and (total("scav") or bgw or caps or plain or len(lates) != len(walks)):
        ref.append("fifo_late with a scav or bgwait line, or an mh_fail line other than kind=late")
    if arm == "fifo_mh" and (total("scav") or bgw or caps or other_kind):
        ref.append("fifo_mh with a scav, kind= or bgwait line")
    if arm in SCAV_ARMS:
        bad_tags = bg_ready = back = 0
        for i, room, f in picks:
            if "bg" not in f or "kept_ready" not in f:
                bad_tags += 1
                continue
            if (room in fail_at and i > fail_at[room]) or room in errored:
                continue  # a Failed room's drain, or an engine-failed room's (D342 I1): exempt
            if f["bg"] == "1" and int(f["kept_ready"]) > 0:
                bg_ready += 1
            if f["bg"] == "0" and room in scav_at and i > scav_at[room]:
                back += 1
        if bg_ready:
            ref.append(f"{bg_ready} background picks while a kept head was ready (bg=1, kept_ready > 0)")
        if back:
            ref.append(f"{back} picks with bg=0 of a room after its scav line (a room returning to kept)")
        if bad_tags:
            ref.append(f"{bad_tags} pick lines without bg= or kept_ready=")
    aborted_met = sorted(r for r, _, _ in caps + lates if r in met)
    if aborted_met:
        ref.append(f"a cap or late abort of a met room: {aborted_met[:5]}")
    nokey_rooms = set()
    for _, room, f in picks:
        if not scored(room):
            continue
        dl, cl = _num(f.get("deadline")), _num(f.get("class"))
        if dl is None or not math.isfinite(dl) or cl is None or not math.isfinite(cl) or cl not in RANKS:
            nokey_rooms.add(room)
    if nokey_rooms:
        ref.append(f"{len(nokey_rooms)} scored rooms with no deadline, no class rank or a rank without a budget")
    if arm != "fifo" and nokey:
        ref.append(f"module nokey count {nokey} (window lines), expected 0")
    if arm in SCAV_ARMS:
        victims = {r for r in scav_at if scored(r)} | {r for r, _, _ in caps if scored(r)}
    else:
        victims = ({r for r in plain if scored(r)} if arm in ("mh_opt", "fifo_mh")
                   else {r for r, _, _ in lates if scored(r)} if arm == "fifo_late" else set())
    n["victim_rooms"] = sorted(victims)
    n["module_failed_scored"] = len({r for r in fail_at if scored(r)})
    n["bgwait_waits"] = [(r, w) for r, w in bgw if scored(r) and w is not None]
    n["handled_rooms"] = {r for r in set(scav_at) | set(fail_at)}
    n["no_scav_lines"] = arm in SCAV_ARMS and not scav_at
    return n, ref


# ---- per-run metrics

def pct(xs, q: float):
    """numpy's linear percentile, extended to +inf: inf whenever the interpolation gives an inf value any weight.
    numpy itself returns nan there (inf - inf), so this helper replaces it; on finite lists it equals numpy's."""
    a = sorted(xs)
    if not a:
        return None
    h = (len(a) - 1) * q / 100.0
    lo, hi = math.floor(h), math.ceil(h)
    w = h - lo
    if math.isinf(a[lo]) or (w > 0 and math.isinf(a[hi])):
        return math.inf
    return a[lo] + (a[hi] - a[lo]) * w


def tail(xs) -> dict:
    xs = list(xs)
    return {"n": len(xs), "p50": pct(xs, 50), "p90": pct(xs, 90), "p99": pct(xs, 99),
            "max": max(xs) if xs else None}


def served(r: dict) -> bool:
    return r["first_token_s"] is not None and r.get("finish") != "abort" and r["error"] is None


def metrics(recs: list[dict], n: dict, errors: dict) -> dict:
    sc = [r for r in recs if r["arrival_s"] >= WARM]
    k = len(sc) or 1
    sv = [r for r in sc if served(r)]
    late = [r for r in sv if not P.met(r)]
    lat = [r["first_token_s"] - r["arrival_s"] - r["slo"] for r in late]
    misses = lat + [math.inf for r in sc if not served(r)]
    excess = [r["first_token_s"] - r["arrival_s"] - (1 + V1_G) * BUDGET[r["klass"]] for r in sv]
    excess = [x for x in excess if x > 0]
    vic = set(n["victim_rooms"])
    vrec = [r for r in sc if r.get("room") is not None and int(r["room"]) in vic]
    tpot = [(r["end_s"] - r["first_token_s"]) / (r["completion_tokens"] - 1) for r in sv
            if (r.get("completion_tokens") or 0) >= 2 and r.get("end_s") is not None]
    waits = n["bgwait_waits"]
    by_room = {}
    for room, w in waits:
        by_room[room] = max(by_room.get(room, 0.0), w)
    kept = [r for r in sc if r.get("room") is not None and int(r["room"]) not in n["handled_rooms"]]
    hi = [r for r in kept if by_room.get(int(r["room"]), 0.0) > BGWAIT_HI_S]
    ws = [w for _, w in waits]
    tok = sum(r["served_tokens"] for r in sc)
    not_failed = len(sc) - n["module_failed_scored"]
    return {"scored_n": len(sc), "on_time": sum(map(P.met, sc)) / k, "served_n": len(sv), "served": len(sv) / k,
            "tokens_scored": tok, "tokens_met": sum(r["served_tokens"] for r in sc if P.met(r)),
            "on_time_prompt_token_weighted": sum(r["served_tokens"] for r in sc if P.met(r)) / tok if tok else None,
            "not_module_failed_n": not_failed,
            "on_time_among_not_module_failed_diagnostic": sum(map(P.met, sc)) / not_failed if not_failed else None,
            "served_late_n": len(late), "lateness": lat,
            "lateness_by_class": {cl: [r["first_token_s"] - r["arrival_s"] - r["slo"] for r in late
                                       if r["klass"] == cl] for cl in S.CLASSES},
            "lateness_inf": misses, "late_tail": tail(lat), "late_tail_with_failures": tail(misses),
            "cap_excess": {"n": len(excess), "max": max(excess) if excess else None},
            "beyond_cap_n": sum(r["first_token_s"] - r["arrival_s"] > (1 + V1_G) * BUDGET[r["klass"]] for r in sv),
            "victims_n": len(vrec), "victims_served_n": sum(map(served, vrec)),
            "failed_module": n["module_failed_scored"] / k, "failed_engine": errors["engine_abort"] / k,
            "cap_kept_share": n["cap_kept"]["scored"] / k, "cap_bg_share": n["cap_bg"]["scored"] / k,
            "tpot": tpot, "tpot_median": statistics.median(tpot) if tpot else None, "tpot_p99": pct(tpot, 99),
            "bgwait_waits": ws, "bgwait": {"n": len(ws), "sum": sum(ws), "p50": pct(ws, 50), "p99": pct(ws, 99),
                                           "max": max(ws) if ws else None},
            "kept_n": len(kept), "kept_hi_n": len(hi), "kept_hi_on_time_n": sum(map(P.met, hi))}


def load(d: Path, arm: str) -> dict:
    r = S.load_run(d, C)
    r |= {"arm": arm, "pids": run_pids(d), "replay_start": replay_start(d)}
    if "scored" not in r:
        return r
    p0 = (d / "p0.log").read_text(errors="replace") if (d / "p0.log").exists() else ""
    recs = [json.loads(x) for x in (d / "replay" / "requests.jsonl").read_text().splitlines() if x.strip()]
    cfg = config_of(p0)
    n, plumbing = analyze(arm, p0, recs)
    r["refuse"] = r["refuse"] + config_refusals(cfg, arm) + plumbing
    m = metrics(recs, n, r["errors"])
    n = {k: v for k, v in n.items() if k not in ("handled_rooms", "bgwait_waits", "victim_rooms")}
    return r | {"config": cfg, "lines": n, "no_scav_lines": n["no_scav_lines"]} | m


def run_pids(d: Path) -> set:
    out = set()
    f = d / "pids.txt"
    if f.exists():
        out |= {x.split()[1] for x in f.read_text().splitlines() if len(x.split()) >= 2}
    for name in ("p0.log", "d0.log"):
        if (d / name).exists():
            out |= set(PID.findall((d / name).read_text(errors="replace")))
    return out


def replay_start(d: Path):
    f = d / "timing_replay.json"
    try:
        return float(json.loads(f.read_text())["replay_start"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def shared_pid_refusals(runs: dict) -> None:
    owner = {}
    for key, r in runs.items():
        for p in r["pids"]:
            owner.setdefault(p, []).append(key)
    for p, keys in owner.items():
        if len(keys) > 1:
            for key in keys:
                why = f"shares server PID {p} with another run (fresh servers, I6)"
                if why not in runs[key]["refuse"]:
                    runs[key]["refuse"].append(why)


def collect(roots: list[Path], rerun_roots: list[Path] = ()) -> tuple[dict, list]:
    runs, replaced = {}, []
    for root in roots:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            key = key_of(d.name)
            if key is None:
                continue
            if key in runs:
                raise ValueError(f"duplicate run {d.name}: {runs[key]['dir']} and {d}; pass reruns with --rerun")
            runs[key] = load(d, key[2])
    shared_pid_refusals(runs)
    seen = set()
    for root in rerun_roots:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            key = key_of(d.name)
            if key is None:
                continue
            if key in seen:
                raise ValueError(f"second rerun of {d.name}: a run is rerun once")
            seen.add(key)
            old = runs.get(key)
            if old is not None and not old["refuse"]:
                raise ValueError(f"rerun {d} replaces a scorable run {old['dir']}")
            runs[key] = load(d, key[2]) | {"from_rerun": True}
            replaced.append({"key": d.name, "old": None if old is None else old["dir"],
                             "old_refused_for": None if old is None else old["refuse"], "new": str(d)})
    shared_pid_refusals(runs)
    return runs, replaced


# ---- run order (I6)

def cut_explains(kind: str, k: int, arm: str, cut: int, runs: dict) -> bool:
    """D344 item 6, steps 1 to N (e9_plan.CUT_DESC and CUT_PRIMARY): is a missing run one of the declared cuts?
    Step 4 drops whole d windows from d3 down, so with N = 4 a d window may lack its family arms only when every higher
    d window lacks them too; from N = 5 every d run may be missing."""
    if kind == "d":
        if any(n <= cut and a == arm for n, a in PL.CUT_DESC.items()) or cut >= 5:
            return True
        return cut == 4 and all(("d", j, a) not in runs for j in range(k, len(K_RANGE["d"])) for a in PL.FAMILY_ARMS)
    return any(n <= cut and a == arm for n, a in PL.CUT_PRIMARY.items())


def order_check(runs: dict, plan: dict | None, cut: int = 0) -> dict:
    if plan is None:
        return {"checked": False, "ok": False, "cut": cut, "problems": ["not checked: no --plan"]}
    probs, prev_last, cut_runs = [], None, []
    originals = [r["replay_start"] for r in runs.values() if not r.get("from_rerun") and r["replay_start"]]
    for wk, entry in plan.items():
        kind, k = wk[0], int(wk[1:])
        if entry["arms"] != PL.rotated(k):
            probs.append(f"{wk}: stored arms {entry['arms']} are not the k mod 6 rotation {PL.rotated(k)}")
        for a in entry["arms"]:
            if (kind, k, a) not in runs:
                if cut_explains(kind, k, a, cut, runs):
                    cut_runs.append(f"{wk}_{a}")
                else:
                    probs.append(f"{wk}_{a}: missing, and no declared cut explains it (--cut {cut}; D344 item 6)")
        rows = [(a, runs[(kind, k, a)]) for a in entry["arms"] if (kind, k, a) in runs
                and not runs[(kind, k, a)].get("from_rerun")]
        for a, r in rows:
            if r.get("slice_sha256") is None:
                probs.append(f"{wk}_{a}: no slice sha256 in run.json, so its slice is not checked (D342 M4)")
            elif r["slice_sha256"] != entry["sha256"]:
                probs.append(f"{wk}_{a}: slice sha256 {r['slice_sha256']} is not the stored {entry['sha256']}")
        ts = [(a, r["replay_start"]) for a, r in rows]
        if any(t is None for _, t in ts):
            probs.append(f"{wk}: a run without timing_replay.json replay_start: {[a for a, t in ts if t is None]}")
            continue
        if any(t2 <= t1 for (_, t1), (_, t2) in itertools.pairwise(ts)):
            probs.append(f"{wk}: runs started out of the stored order {[a for a, _ in sorted(ts, key=lambda x: x[1])]}")
        if ts:
            if prev_last is not None and min(t for _, t in ts) <= prev_last[1]:
                probs.append(f"{wk} started before {prev_last[0]} ended its runs (windows out of the stored order)")
            prev_last = (wk, max(t for _, t in ts))
    for key, r in runs.items():
        if r.get("from_rerun") and originals and (r["replay_start"] is None or r["replay_start"] <= max(originals)):
            probs.append(f"rerun {wname(key[0], key[1])}_{key[2]} did not start after every original run")
    return {"checked": True, "ok": not probs, "cut": cut, "cut_runs": cut_runs, "problems": probs}


# ---- statistics over windows

def non_inferiority(num: list[dict], den: list[dict]) -> dict:
    h = S.contrast(num, den, den)
    x = h["log_ratios"]
    out = {"log_ratios": x, "clipped": h["clipped"], "gm": h["gm"], "class_vs_mh_opt": h["class_vs_fifo"],
           "guard_ok": h["guard_ok"], "margin": NI_MARGIN}
    if any(math.isinf(v) for v in x):
        return out | {"p": 1.0, "ci": [None, None]}
    return out | {"p": S.signflip_p([v - math.log(NI_MARGIN) for v in x]), "ci": list(S.signflip_ci(x))}


def victims_share(rows: list[dict]) -> dict:
    v = sum(r["victims_n"] for r in rows)
    s = sum(r["scored_n"] for r in rows)
    return {"victims": v, "scored": s, "victim_share": v / s if s else math.nan,
            "served_share": sum(r["victims_served_n"] for r in rows) / v if v else None}


def tests(by: dict, wins: list) -> dict:
    """H9a, H9n, Holm over two, guards, confound, the minimum-victim rule and the victims' served share over wins."""
    rows = {a: [by[(kind, k, a)] for kind, k in wins] for a in FAMILY_ARMS}
    rates = {a: statistics.median(r["busy_rate"] for r in rows[a]) for a in FAMILY_ARMS}
    vs = victims_share(rows["mh_scav"])
    h9a = S.contrast(rows["mh_scav"], rows["fifo"], rows["fifo"])
    h9n = non_inferiority(rows["mh_scav"], rows["mh_opt"])
    h9n["tested"] = vs["victims"] >= MIN_VICTIM_SHARE * vs["scored"]
    if not h9n["tested"]:
        h9n["p"] = 1.0
    for h, den in ((h9a, "fifo"), (h9n, "mh_opt")):
        h["rate_ratio"] = rates["mh_scav"] / rates[den]
        h["confounded"] = abs(h["rate_ratio"] - 1) > S.CONFOUND
    h9a["holm_p"], h9n["holm_p"] = S.holm([h9a["p"], h9n["p"]])
    a_ok = h9a["holm_p"] < S.ALPHA and h9a["gm"] >= S.MIN_RATIO
    n_ok = h9n["tested"] and h9n["holm_p"] < S.ALPHA and h9n["ci"][0] is not None and h9n["ci"][0] > NI_MARGIN
    h9a["pass"], h9n["pass"] = bool(a_ok and h9a["guard_ok"]), bool(n_ok and h9n["guard_ok"])
    for h, ok, guard in ((h9a, a_ok, "class_vs_fifo"), (h9n, n_ok, "class_vs_mh_opt")):
        h["label"] = "pass" if h["pass"] else (
            f"no pass, with the class loss stated: {h[guard]}" if ok else "no pass")
        if h["confounded"]:
            h["label"] += " (end-to-end effect on the testbed: rate-confounded)"
    if not h9n["tested"]:
        h9n["label"] = "not tested (minimum-victim rule: victims below 1% of mh_scav's scored requests)"
    ref = S.contrast(rows["mh_opt"], rows["fifo"], rows["fifo"])
    return {"n": len(wins), "windows": [wname(*w) for w in wins], "H9a mh_scav/fifo": h9a,
            "H9n mh_scav/mh_opt": h9n, "mh_opt/fifo": ref, "victims": vs, "rates_median": rates}


def pair(runs: dict, wins: list, num: str, den: str) -> dict | str:
    """S.contrast(num, den, den) over the family's windows where both runs exist unrefused. Every w window is needed:
    an arm whose w runs were all cut (D344 steps 5 and 6) makes the reading void; a missing or refused w run says so.
    A d window missing either run is left out (the d runs are cut first)."""
    for a in (num, den):
        w = [runs.get(("w", k, a)) for k in K_RANGE["w"]]
        if all(r is None for r in w):
            step = CUT_STEP.get(a)
            return (f"void: {a}'s w runs cut (D344 step {step})" if step else f"not run: no {a} w runs")
        if any(r is None for r in w):
            return f"partial: {a} lacks w runs {[f'w{k}' for k, r in zip(K_RANGE['w'], w, strict=True) if r is None]}"
        if any(r["refuse"] for r in w):
            return f"refused: {a} has refused w runs"
    use = [(kd, k) for kd, k in wins if all(runs.get((kd, k, a)) is not None and not runs[(kd, k, a)]["refuse"]
                                            for a in (num, den))]
    if not use:
        return "no windows with both runs"
    c = S.contrast([runs[(kd, k, num)] for kd, k in use], [runs[(kd, k, den)] for kd, k in use],
                   [runs[(kd, k, den)] for kd, k in use])
    return c | {"windows": [wname(*w) for w in use], "n": len(use)}


def h9s(runs: dict, wins: list) -> dict:
    """D343 and D344 item 3: mh_opt / fifo_late, its own one-test family (outside the Holm family): exact one-sided
    sign-flip p < 0.05, gm >= 1.05 and the class guard against fifo_late."""
    c = pair(runs, wins, "mh_opt", "fifo_late")
    if isinstance(c, str):
        return {"computed": False, "status": c, "pass": False, "reading": f"not computed ({c})"}
    ok = c["p"] < S.ALPHA and c["gm"] >= S.MIN_RATIO
    c["pass"] = bool(ok and c["guard_ok"])
    c["label"] = "pass" if c["pass"] else (
        f"no pass, with the class loss stated: {c['class_vs_fifo']}" if ok else "no pass")
    c["reading"] = ("order and predictive drop add beyond late shedding" if c["pass"]
                    else "mh_opt's gain over late shedding is not shown")
    c["power_note"] = "planning power as S.4: H9a's cases at p < 0.05 (power_p05)"
    return c | {"computed": True}


def window_label(wins: list) -> str:
    nw = sum(kind == "w" for kind, _ in wins)
    nd = len(wins) - nw
    return f"w0 to w9 same windows as E5, not fresh ({nw} windows); d0 to d3 fresh ({nd} windows)"


def _ci(h):
    return "[" + ", ".join("None" if v is None else f"{v:.3f}" for v in h["ci"]) + "]"


def outcome(t: dict, label: str) -> str:
    a, n, vs = t["H9a mh_scav/fifo"], t["H9n mh_scav/mh_opt"], t["victims"]["served_share"]
    ref = t["mh_opt/fifo"]
    s_a = f"mh_scav/fifo {a['gm']:.3f} {_ci(a)} ({a['label']})"
    s_n = f"mh_scav/mh_opt {n['gm']:.3f} {_ci(n)} ({n['label']})"
    if a["pass"] and n["pass"]:
        if vs is not None and vs >= VICTIM_BAR:
            out = f"1: serving late keeps the gain; victims' served share {vs:.3f}; {s_a}; {s_n}"
        else:
            out = (f"1b: the gain holds, but the cap failed most victims at G = {V1_G:g}; victims' served share "
                   f"{'none' if vs is None else f'{vs:.3f}'}; {s_a}; {s_n}")
    elif a["pass"]:
        cost = n["ci"][1] is not None and n["ci"][1] < 1
        out = (f"2: non-inferiority to mh_opt not shown; {s_n}; "
               + ("its CI's upper end is below 1, so it is read as a cost" if cost else "not read as a cost")
               + f"; {s_a}")
    else:
        branch = ("E5c's gain not replicated on these windows" if ref["gm"] < S.MIN_RATIO
                  else "E5c's gain does not survive serving late on these windows")
        out = f"3: {branch} (mh_opt/fifo {ref['gm']:.3f} {_ci(ref)}); {s_a}; {s_n}"
        if a.get("no_gain_above_3pct"):
            out += "; no gain above 3% (H9a's CI upper end below 1.03)"
    s9 = t.get("H9s mh_opt/fifo_late") or {"computed": False, "reading": "not computed"}
    s9_txt = (f"mh_opt/fifo_late {s9['gm']:.3f} {_ci(s9)} ({s9['label']}): {s9['reading']}" if s9["computed"]
              else s9["reading"])
    return (f"{out}. E9 runs three tests: H9a and H9n under Holm, and H9s on its own; H9s: {s9_txt}. "
            f"Windows: {label}")


def pooled(rows: list[dict]) -> dict:
    s = sum(r["scored_n"] for r in rows) or 1
    lat = [x for r in rows for x in r["lateness"]]
    inf = [x for r in rows for x in r["lateness_inf"]]
    tp = [x for r in rows for x in r["tpot"]]
    ws = [x for r in rows for x in r["bgwait_waits"]]
    kept = sum(r["kept_n"] for r in rows)
    hi = sum(r["kept_hi_n"] for r in rows)
    ex = [r["cap_excess"]["max"] for r in rows if r["cap_excess"]["max"] is not None]
    tok, nf = sum(r["tokens_scored"] for r in rows), sum(r["not_module_failed_n"] for r in rows)
    return {"on_time": sum(r["met"] for r in rows) / s, "served": sum(r["served_n"] for r in rows) / s,
            "on_time_prompt_token_weighted": sum(r["tokens_met"] for r in rows) / tok if tok else None,
            "on_time_among_not_module_failed_diagnostic": sum(r["met"] for r in rows) / nf if nf else None,
            "diagnostic_note": "on-time among requests not failed by the module: diagnostic only, not comparable "
                               "across arms (D344 item 4)",
            "failed_module": sum(r["failed_module"] * r["scored_n"] for r in rows) / s,
            "failed_engine": sum(r["failed_engine"] * r["scored_n"] for r in rows) / s,
            "cap_kept_share": sum(r["cap_kept_share"] * r["scored_n"] for r in rows) / s,
            "cap_bg_share": sum(r["cap_bg_share"] * r["scored_n"] for r in rows) / s,
            "late_tail": tail(lat), "late_tail_by_class": {cl: tail(x for r in rows for x in r["lateness_by_class"][cl])
                                                           for cl in S.CLASSES},
            "late_tail_with_failures": tail(inf),
            "cap_excess": {"n": sum(r["cap_excess"]["n"] for r in rows), "max": max(ex) if ex else None},
            "beyond_cap_share": sum(r["beyond_cap_n"] for r in rows) / s, "victims": victims_share(rows),
            "tpot_median": statistics.median(tp) if tp else None, "tpot_p99": pct(tp, 99),
            "bgwait": {"n": len(ws), "sum": sum(ws), "p50": pct(ws, 50), "p99": pct(ws, 99),
                       "max": max(ws) if ws else None},
            "kept_hi_share": hi / kept if kept else None,
            "kept_hi_on_time": sum(r["kept_hi_on_time_n"] for r in rows) / hi if hi else None,
            "no_scav_line_runs": [r["dir"] for r in rows if r.get("no_scav_lines")]}


def _diff(a: dict, b: dict) -> dict:
    out = {k: a[k] - b[k] for k in ("served", "failed_module", "on_time")}
    for t in ("late_tail", "late_tail_with_failures"):
        for q in ("p50", "p90", "p99", "max"):
            x, y = a[t][q], b[t][q]
            out[f"{t}_{q}"] = None if x is None or y is None else (
                math.nan if math.isinf(x) and math.isinf(y) else x - y)
    return out


def power_figures(n: int, draws: int = 2000) -> list[dict]:
    """S.4's planning figures, S.8's exact procedure."""
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    out = []
    for sd, name, ratio in POWER_CASES:
        shift = 0.0 if name == "H9a" else math.log(NI_MARGIN)
        rng = np.random.default_rng(0)
        x = np.array([rng.normal(math.log(ratio), sd, n) for _ in range(draws)]) - shift
        p = np.concatenate([(np.abs(c) @ signs.T >= c.sum(axis=1, keepdims=True) - 1e-12).mean(axis=1)
                            for c in np.array_split(x, max(1, draws // 250))])
        out.append({"n": n, "sd": sd, "test": name, "true_ratio": ratio, "power_p025": float(np.mean(p < 0.025)),
                    "power_p05": float(np.mean(p < 0.05))})
    return out


def window_problems(runs: dict, kind: str, k: int, slices: Path | None) -> list[str]:
    rows = [runs[(kind, k, a)] for a in ARMS if (kind, k, a) in runs and "scored" in runs[(kind, k, a)]]
    exp = None
    if slices is not None:
        f = slices / PL.slice_name(kind, k)
        if not f.exists():  # D342 M4: never a silent skip
            return S.window_checks(rows) + [f"no slice file {PL.slice_name(kind, k)}: scored count not checked"]
        exp = sum(json.loads(x)["arrival_s"] >= WARM for x in f.read_text().splitlines() if x.strip())
    return S.window_checks(rows, exp)


def family(runs: dict, slices: Path | None = None, order: dict | None = None) -> dict:
    order = order or {"ok": False, "problems": ["not checked: no --plan"]}
    expected = {a: {"scav_order": WANT[a]["scav_order"], "scav_g": WANT[a]["scav_g"]} for a in SCAV_ARMS}
    missing = [f"w{k}_{a}" for a in FAMILY_ARMS for k in K_RANGE["w"] if ("w", k, a) not in runs]
    if missing:
        return {"complete": False, "missing": missing, "expected_config": expected}
    refused = [f"{runs[('w', k, a)]['dir']}: {x}" for a in FAMILY_ARMS for k in K_RANGE["w"]
               for x in runs[("w", k, a)]["refuse"]]
    refused += [f"w{k}: {x}" for k in K_RANGE["w"] for x in window_problems(runs, "w", k, slices)]
    refused += [f"run order: {x}" for x in order["problems"]] if not order.get("ok") else []
    wins, left_out = [("w", k) for k in K_RANGE["w"]], {}
    for k in K_RANGE["d"]:
        why = [f"no {a} run" for a in FAMILY_ARMS if ("d", k, a) not in runs]
        why += [f"{a} refused: {x}" for a in FAMILY_ARMS if ("d", k, a) in runs for x in runs[("d", k, a)]["refuse"]]
        why += window_problems(runs, "d", k, slices) if not why else []
        if why:
            left_out[f"d{k}"] = why
        else:
            wins.append(("d", k))
    settings = sorted({(runs[(kd, k, "mh_scav")]["config"]["scav_order"], runs[(kd, k, "mh_scav")]["config"]["scav_g"])
                       for kd, k in wins if (runs[(kd, k, "mh_scav")].get("config") or {}).get("scav_order")},
                      key=str)
    if len(settings) > 1:
        refused.append(f"mh_scav runs show different scav_order or scav_g: {settings}")
    base = {"complete": True, "expected_config": expected, "windows": [wname(*w) for w in wins],
            "scored_count_check": "checked against --slices" if slices is not None else "not checked (no --slices)",
            "d_left_out": left_out, "window_label": window_label(wins)}
    if refused:
        return base | {"scorable": False, "refused": refused}
    t = tests(runs, wins)
    t["H9s mh_opt/fifo_late"] = h9s(runs, wins)
    band = statistics.mean(runs[(kd, k, "fifo")]["attainment"] for kd, k in wins)
    inside = S.BAND[0] <= band <= S.BAND[1]
    if not inside:
        for h in ("H9a mh_scav/fifo", "H9n mh_scav/mh_opt"):
            t[h]["label"] += " (outside band)"
    rows = {a: [runs.get((kd, k, a)) for kd, k in wins] for a in ARMS}
    pool = {a: pooled([r for r in rows[a] if r is not None and "scored" in r]) for a in ARMS}
    ks = pool["mh_scav"]["kept_hi_share"]
    inversion = (None if ks is None else
                 "priority inversion is a likely contributor (descriptive, not tested)"
                 if not t["H9n mh_scav/mh_opt"]["pass"] and ks > INVERSION_SHARE else "not named")
    return base | {"scorable": True, "tests": t, "outcome": outcome(t, base["window_label"]),
                   "fifo_band": {"mean": band, "inside": inside, "band": list(S.BAND)},
                   "victims_served_share": t["victims"]["served_share"],
                   "bgwait_reading": {"kept_hi_share_mh_scav": ks, "kept_hi_on_time_mh_scav":
                                      pool["mh_scav"]["kept_hi_on_time"], "threshold_s": BGWAIT_HI_S,
                                      "inversion_share": INVERSION_SHARE, "sentence": inversion},
                   "pooled": pool}


def sensitivities(runs: dict, fam: dict) -> dict:
    if not fam.get("scorable"):
        return {"computed": False}
    wins = [(w[0], int(w[1:])) for w in fam["windows"]]
    out = {"label": "sensitivity, not tested"}
    for name, kind in (("w only (not fresh)", "w"), ("d only (fresh)", "d")):
        sub = [w for w in wins if w[0] == kind]
        if not sub:
            out[name] = "no qualifying windows"
            continue
        t = tests(runs, sub)
        out[name] = {"n": t["n"], "windows": t["windows"], "victims": t["victims"]} | {
            h: {x: t[h].get(x) for x in ("gm", "ci", "p", "holm_p", "guard_ok", "tested") if x in t[h]}
            for h in ("H9a mh_scav/fifo", "H9n mh_scav/mh_opt")}
        s9 = h9s(runs, sub)  # the re-check's R1: H9s's sensitivities as well
        keep = ("gm", "ci", "p", "guard_ok", "pass", "n", "windows")
        out[name]["H9s mh_opt/fifo_late"] = {x: s9.get(x) for x in keep} if s9["computed"] else s9["status"]
    return out


def drift(runs: dict, e5_runs: dict | None) -> dict:
    if e5_runs is None:
        return {"label": "drift check, not a gate", "checked": False}
    rows, outside = [], []
    for k in K_RANGE["w"]:
        a, b = runs.get(("w", k, "fifo")), e5_runs.get(("main", 0.1, k, "fifo"))
        if not a or not b or "scored" not in a or "scored" not in b:
            rows.append({"window": f"w{k}", "missing_or_refused": True})
            continue
        bar = max(0.02 * a["scored"], S.AA_BAR_MIN)
        diff = a["met"] - b["met"]
        rows.append({"window": f"w{k}", "e9_fifo_met": a["met"], "e5_fifo_met": b["met"], "diff": diff, "bar": bar,
                     "inside": abs(diff) <= bar, "e9_refused": bool(a["refuse"]), "e5_refused": bool(b["refuse"])})
        if abs(diff) > bar:
            outside.append(f"w{k}")
    return {"label": "drift check, not a gate", "checked": True, "windows": rows, "outside": outside}


def reported(runs: dict, fam: dict, e5_runs: dict | None) -> dict:
    out = {"drift_check": drift(runs, e5_runs), "per_window": {}}
    for kind in ("w", "d"):
        for k in K_RANGE[kind]:
            rows = {a: runs.get((kind, k, a)) for a in ARMS}
            row = {"refused": {a: r["refuse"] for a, r in rows.items() if r and r["refuse"]},
                   "left_out": fam.get("d_left_out", {}).get(f"d{k}")}
            for num, den in (("mh_scav", "fifo"), ("mh_scav", "mh_opt"), ("mh_opt", "fifo")):
                a, b = rows[num], rows[den]
                ok = a and b and not a["refuse"] and not b["refuse"] and b.get("attainment", 0) > 0
                ratio = a["attainment"] / b["attainment"] if ok else None
                row[f"{num}/{den}"] = None if ratio is None else {"ratio": ratio, "sign": (ratio > 1) - (ratio < 1)}
            out["per_window"][f"{kind}{k}"] = row
    if not fam.get("scorable"):
        return out
    wins = [(w[0], int(w[1:])) for w in fam["windows"]]
    rows = {a: [runs.get((kd, k, a)) for kd, k in wins] for a in ARMS}
    out["mh_opt/fifo"] = fam["tests"]["mh_opt/fifo"]
    out["label_cells"] = {"fifo": "no order, no shedding", "fifo_late": "late shedding",
                          "mh_reorder": "order plus demotion, no failure", "mh_opt": "order plus predictive shedding",
                          "fifo_mh": "no order, predictive shedding", "note": "no interaction is estimated (D344)"}
    for num, den in (("fifo_late", "fifo"), ("mh_reorder", "fifo"), ("mh_opt", "mh_reorder"), ("mh_opt", "fifo_mh"),
                     ("fifo_mh", "fifo_late")):
        out[f"{num}/{den}"] = pair(runs, wins, num, den)  # reported with CIs, never tested
    p = fam["pooled"]
    out["mh_scav - mh_opt"] = _diff(p["mh_scav"], p["mh_opt"])
    out["mh_scav - fifo"] = _diff(p["mh_scav"], p["fifo"])
    out["fifo_beyond_cap_share"] = p["fifo"]["beyond_cap_share"]
    return out


def _slim(v):
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    if isinstance(v, dict):
        return {k: _slim(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_slim(x) for x in v]
    if isinstance(v, set):
        return sorted(_slim(x) for x in v)
    return v


def score(roots: list[Path], rerun_roots: list[Path] = (), slices: Path | None = None, plan: dict | None = None,
          e5_roots: list[Path] = (), e5_rerun: list[Path] = (), cut: int = 0) -> dict:
    check_e5_score()
    runs, replaced = collect(roots, rerun_roots)
    order = order_check(runs, plan, cut)
    fam = family(runs, slices, order)
    if fam.get("scorable"):
        fam["power"] = power_figures(10) + power_figures(14)  # S.4's planning figures; no rule reads them
    e5_runs = S.collect(list(e5_roots), list(e5_rerun))[0] if e5_roots else None
    slim = {f"{kd}{k}_{a}": {x: v for x, v in r.items() if x not in SLIM} for (kd, k, a), r in sorted(runs.items())}
    return _slim({"amendment": "E9 S v1.0", "label": "hardware", "reruns": replaced, "order_check": order,
                  "family": fam, "sensitivities": sensitivities(runs, fam), "reported": reported(runs, fam, e5_runs),
                  "runs": slim})


def summary(res: dict) -> str:
    fam = res["family"]
    lines = [f"E9 S v1.0 family: {'scorable' if fam.get('scorable') else 'not scorable'}; "
             f"expected {fam.get('expected_config')}; windows {fam.get('windows')}; d left out {fam.get('d_left_out')}"]
    for name in ("H9a mh_scav/fifo", "H9n mh_scav/mh_opt"):
        h = (fam.get("tests") or {}).get(name)
        if h:
            lines.append(f"{name}: gm {h['gm']} CI {h['ci']} p {h['p']} Holm p {h['holm_p']} {h['label']}")
    lines.append(f"outcome: {fam.get('outcome')}")
    oc = res["order_check"]
    lines.append("run order: " + ("not checked (no --plan)" if not oc["checked"] else "ok" if oc["ok"]
                                  else f"{len(oc['problems'])} problems")
                 + (f"; declared cut {oc['cut']}, cut runs {len(oc.get('cut_runs', []))}" if oc["checked"] else ""))
    lines.append(f"scored counts: {fam.get('scored_count_check', 'not checked')}")
    for x in fam.get("refused", []):
        lines.append(f"refused: {x}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--rerun", type=Path, nargs="*", default=[])
    ap.add_argument("--slices", type=Path, help="run_e5.sh's $S/e5 copy: v3/c0.1_w<k>.jsonl and e9s/c0.1_d<k>.jsonl")
    ap.add_argument("--plan", type=Path, help="e9_plan.py's e9s/run_order.json, stored before the runs")
    ap.add_argument("--cut", type=int, default=0, choices=range(7),
                    help="the D344 cut step declared for the runs (e9_plan.py items --cut); 0 = none")
    ap.add_argument("--e5-roots", type=Path, nargs="*", default=[])
    ap.add_argument("--e5-rerun", type=Path, nargs="*", default=[])
    ap.add_argument("--json", type=Path, default=HERE.parents[1] / "results/engine_e5/v3/score/e9s.json")
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text()) if a.plan else None
    res = score(a.roots, a.rerun, a.slices, plan, a.e5_roots, a.e5_rerun, a.cut)
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(res, indent=1, default=str) + "\n")
    txt = summary(res)
    Path(str(a.json.with_suffix("")) + ".txt").write_text(txt)
    print(txt, end="")


if __name__ == "__main__":
    main()
