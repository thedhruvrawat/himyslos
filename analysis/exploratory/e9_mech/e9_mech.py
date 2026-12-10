#!/usr/bin/env python3
"""E9 mechanism, exploratory and post hoc (2026-11-30, grad-student). Laptop only, seconds. Proof of concept.

Reads the raw E9 runs (hardware, SGLang 1b38828, one shared A100, Mooncake TCP loopback) under
results/engine_e5/v3/runs/v3_e9s and writes results/exploratory/e9_mech/e9_mech.json. Nothing here is a test; every
number is "exploratory, post hoc". Arm = directory name (run.json says fifo everywhere). Scored = arrival_s >= 60 s.
Met = e5_pilot.met. Windows w0..w9, d0..d3; d2_mh_reorder was refused by the scorer (D376 F2) and is left out of
every mh_reorder comparison here too (it is reported separately as a sensitivity).

Q1. Per run and per request (served, scored), the TTFT split into five segments on the unix clock:
  pq   = prefill_forward_entry_time - (t0_unix + arrival_s)        prefill queue
  pf   = prefill_prefill_finished_time - prefill_forward_entry_time  prefill duration
  xq   = t0(last chunk's send) - prefill_finished                  transfer-queue wait of the last chunk ("ready" =
                                                                    forward end, as e5_score.ready_order)
  xs   = t1 - t0 of the last chunk's send                          last send time
  dec  = (t0_unix + first_token_s) - t1(last)                      decode side, incl. admit and first step
plus decode-admit wait = alloc_wait_duration + queue_duration of d0's ReqTimeStats (bootstrap_room != 0).
Common set: per window, the rids that are scored, served with all stamps in every compared arm, and a victim in no
arm (no scav or mh_fail line in any of the six runs). Per-arm, per-window medians of each segment on that set; the
contrast is the paired per-window difference against fifo.
Send rates: per send (bytes > 0) rate = bytes / send_s. Stalled = rate < 0.52 GB/s. Reported over sends >= 100 MB
(small sends' rates are noise) of never-victim rooms (common rid set), and the arm's total bytes sent.
Dead work: worker seconds of sends whose room was already past its deadline at t0 (dead_send_s), and the gap from
pick to t0 of such chunks (dead_wait_s: the worker blocked on a dead room's unready chunk; FIFO-style picks only).
Compute: prefill tokens forwarded (p0 ReqTimeStats type=prefill, input_len, with forward_duration > 0) and decode
tokens (completion_tokens of served records).
Q2 (fifo vs mh_reorder): demoted rooms (scav lines) served and lateness; for FIFO, each scored request R's ready time
T = prefill_finished; "a dead request in the queue at T" = another room X with forward_entry_X <= T < t1_last_X
(FIFO enqueues a chunk at schedule time, so X is queued from its forward entry) and deadline_X < T. Strict variant:
prefill_finished_X <= T instead of forward_entry_X. Sufficiency: dead-room worker seconds (send time plus blocked
pick-to-t0 time) inside [T, t0_last_R] >= R's lateness in FIFO.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "proto" / "engine_shed"))
import e5_pilot as P  # noqa: E402

RUNS = ROOT / "results/engine_e5/v3/runs/v3_e9s"
OUT = ROOT / "results/exploratory/e9_mech/e9_mech.json"
ARMS = ("fifo", "fifo_late", "fifo_mh", "mh_opt", "mh_scav", "mh_reorder")
WINS = [f"w{k}" for k in range(10)] + [f"d{k}" for k in range(4)]
REFUSED = {("d2", "mh_reorder")}
WARM = 60.0
STALL = 0.52e9
BIG = 1e8
LINE = re.compile(r"TRANSFER_ORDER (\w+) (.*)$")
KV = re.compile(r"(\w+)=(\S+)")
RTS = re.compile(r"ReqTimeStats\(rid=\w+, bootstrap_room=(\d+), input_len=(\d+).*?type=(\w+)\): (.*)$")
SEGS = ("pq", "pf", "xq", "xs", "dec", "ttft", "admit")


def med(xs):
    return statistics.median(xs) if xs else None


def pctl(xs, q):
    if not xs:
        return None
    a = sorted(xs)
    h = (len(a) - 1) * q
    lo = int(h)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (a[hi] - a[lo]) * (h - lo)


def load(win: str, arm: str) -> dict:
    d = RUNS / f"e9s_c0.1_{win}_{arm}"
    recs = [json.loads(x) for x in (d / "replay/requests.jsonl").read_text().splitlines() if x.strip()]
    t0u = json.loads((d / "replay/run.json").read_text())["t0_unix"]
    p0 = (d / "p0.log").read_text(errors="replace").splitlines()
    d0 = (d / "d0.log").read_text(errors="replace").splitlines()
    sends, picks, victims = defaultdict(list), defaultdict(list), set()
    seq = []  # worker timeline: (kind, room, fields)
    for x in p0:
        m = LINE.search(x)
        if not m:
            continue
        t, f = m.group(1), dict(KV.findall(m.group(2)))
        if "room" not in f:
            continue
        room = int(f["room"])
        if t == "send" and float(f["bytes"]) > 0:
            s = {"bytes": float(f["bytes"]), "t0": float(f["t0"]), "t1": float(f["t1"]), "last": f["last"] == "1"}
            sends[room].append(s)
            seq.append(("send", room, s))
        elif t == "pick":
            p = {"now": float(f["now"]), "deadline": float(f["deadline"]), "bytes": float(f["bytes"])}
            picks[room].append(p)
            seq.append(("pick", room, p))
        elif t in ("scav", "mh_fail"):
            victims.add(room)
    prefill_tok = 0  # ReqTimeStats input_len: the full prompt even for a cut-short prefill, so it cannot move
    new_tok = sum(int(x) for x in re.findall(r"Prefill batch, #new-seq: \d+, #new-token: (\d+)", "\n".join(p0)))
    for x in p0:
        m = RTS.search(x)
        if m and m.group(3) == "prefill" and m.group(1) != "0":
            fd = re.search(r"forward_duration=([\d.]+)ms", m.group(4))
            if fd and float(fd.group(1)) > 0:
                prefill_tok += int(m.group(2))
    admit = {}
    for x in d0:
        m = RTS.search(x)
        if m and m.group(3) == "decode" and m.group(1) != "0":
            f = dict(re.findall(r"(\w+)=([\d.]+)ms", m.group(4)))
            admit[int(m.group(1))] = (float(f.get("alloc_wait_duration", 0)) + float(f.get("queue_duration", 0))) / 1e3
    scav = set()
    for x in p0:
        if "TRANSFER_ORDER scav " in x:
            scav.add(int(re.search(r"room=(\d+)", x).group(1)))
    # pick -> t0 gaps: pair each send with the latest preceding pick of the same room
    gaps = []  # (room, pick_now, t0, deadline)
    last_pick = {}
    for kind, room, f in seq:
        if kind == "pick":
            last_pick[room] = f
        elif room in last_pick:
            p = last_pick.pop(room)
            gaps.append((room, p["now"], f["t0"], p["deadline"], f["t1"]))
    return {"recs": recs, "t0u": t0u, "sends": sends, "picks": picks, "victims": victims, "scav": scav,
            "admit": admit, "prefill_tok": prefill_tok, "new_tok": new_tok, "gaps": gaps}


def per_request(run: dict) -> dict:
    out = {}
    for r in run["recs"]:
        if r["arrival_s"] < WARM or r.get("room") is None:
            continue
        room = int(r["room"])
        arr = run["t0u"] + r["arrival_s"]
        row = {"room": room, "klass": r["klass"], "met": P.met(r), "served": P.met(r) or (
            r["first_token_s"] is not None and r["error"] is None and r.get("finish") != "abort"),
            "deadline": arr + r["slo"], "arr": arr, "victim": room in run["victims"]}
        fe, pfin = r.get("prefill_forward_entry_time"), r.get("prefill_prefill_finished_time")
        lasts = [s for s in run["sends"].get(room, []) if s["last"]]
        row["fe"], row["pfin"] = fe, pfin
        row["t1_last"] = max((s["t1"] for s in run["sends"].get(room, [])), default=None)
        if fe and pfin and lasts and row["served"]:
            ls = lasts[-1]
            ft = run["t0u"] + r["first_token_s"]
            row |= {"pq": fe - arr, "pf": pfin - fe, "xq": ls["t0"] - pfin, "xs": ls["t1"] - ls["t0"],
                    "dec": ft - ls["t1"], "ttft": ft - arr, "t0_last": ls["t0"]}
            if room in run["admit"]:
                row["admit"] = run["admit"][room]
        if row["served"]:
            row["late_s"] = r["first_token_s"] - r["arrival_s"] - r["slo"]
        out[r["rid"]] = row
    return out


def send_stats(run: dict, rooms: set | None) -> dict:
    rates, allb, dead_s, dead_wait, live_s = [], 0.0, 0.0, 0.0, 0.0
    for room, ss in run["sends"].items():
        for s in ss:
            allb += s["bytes"]
            if (rooms is None or room in rooms) and s["bytes"] >= BIG:
                rates.append(s["bytes"] / max(s["t1"] - s["t0"], 1e-9))
    for room, pnow, t0, dl, t1 in run["gaps"]:
        if t0 > dl:
            dead_s += t1 - t0
            dead_wait += max(t0 - pnow, 0.0)
        else:
            live_s += t1 - t0
    return {"n_big": len(rates), "rate_med_GBps": (med(rates) or 0) / 1e9, "rate_p10_GBps": (pctl(rates, 0.1) or 0) / 1e9,
            "stalled_share": sum(x < STALL for x in rates) / len(rates) if rates else None,
            "GB_sent": allb / 1e9, "dead_send_s": dead_s, "dead_wait_s": dead_wait, "live_send_s": live_s,
            "blocked_s": sum(max(t0 - pnow, 0.0) for _, pnow, t0, _, _ in run["gaps"])}


def q2(win: str, f: dict, fr: dict, fifo_run: dict, rr: dict, reo: dict) -> dict:
    """fifo f (per_request), mh_reorder rr (per_request), raw fifo run, raw reorder run."""
    # demoted rooms in mh_reorder
    room2row = {v["room"]: (rid, v) for rid, v in rr.items()}
    dem = [room2row[r] for r in reo["scav"] if r in room2row]
    recs = {r["rid"]: r for r in reo["recs"]}
    demo = {"n": len(dem), "served": sum(v["served"] for _, v in dem), "on_time": sum(v["met"] for _, v in dem),
            "closed_at_end": sum(bool(recs[rid].get("closed_at_end")) for rid, _ in dem),
            "late_s": [v["late_s"] for _, v in dem if "late_s" in v]}
    # stuck behind a dead one, on fifo's timeline
    rows = list(f.values())
    allrooms = []
    for r in fifo_run["recs"]:
        if r.get("room") is None:
            continue
        room = int(r["room"])
        t1 = max((s["t1"] for s in fifo_run["sends"].get(room, [])), default=None)
        allrooms.append((room, r.get("prefill_forward_entry_time"), r.get("prefill_prefill_finished_time"), t1,
                         fifo_run["t0u"] + r["arrival_s"] + r["slo"]))
    dead_iv = []  # worker intervals spent on dead rooms: blocked pick->t0 and t0->t1
    for room, pnow, t0, dl, t1 in fifo_run["gaps"]:
        if t1 > dl:
            dead_iv.append((max(pnow, dl), t1))
    groups = defaultdict(lambda: {"n": 0, "stuck": 0, "stuck_strict": 0, "sufficient": 0})
    for rid, v in f.items():
        if v["pfin"] is None:
            continue
        T = v["pfin"]
        stuck = any(x != v["room"] and fe is not None and t1 is not None and fe <= T < t1 and dl < T
                    for x, fe, pf, t1, dl in allrooms)
        stuck_s = any(x != v["room"] and pf is not None and t1 is not None and pf <= T < t1 and dl < T
                      for x, fe, pf, t1, dl in allrooms)
        o = rr.get(rid)
        if o is None:
            continue
        g = ("fifo_missed_reorder_met" if (not v["met"] and o["met"]) else "missed_both" if not v["met"] and
             not o["met"] else "fifo_met")
        G = groups[g]
        G["n"] += 1
        G["stuck"] += stuck
        G["stuck_strict"] += stuck_s
        if not v["met"] and "t0_last" in v and "late_s" in v:
            lo, hi = T, v["t0_last"]
            dead = sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in dead_iv)
            G["sufficient"] += dead >= v["late_s"]
    return {"demoted": demo, "groups": dict(groups)}


def main() -> None:
    res = {"label": "exploratory, post hoc; hardware runs (E9), analysis on the laptop", "windows": {}}
    q2res = {}
    for w in WINS:
        runs = {a: load(w, a) for a in ARMS}
        pr = {a: per_request(runs[a]) for a in ARMS}
        arms_ok = [a for a in ARMS if (w, a) not in REFUSED]
        victim_any = set()
        for a in ARMS:
            victim_any |= {rid for rid, v in pr[a].items() if v["victim"]}
        common = set.intersection(*(set(rid for rid, v in pr[a].items() if "ttft" in v) for a in arms_ok)) - victim_any
        W = {"common_n": len(common)}
        for a in ARMS:
            rows = [pr[a][rid] for rid in common if rid in pr[a] and "ttft" in pr[a][rid]]
            seg = {s: med([r[s] for r in rows if s in r]) for s in SEGS}
            seg["pf_p90"] = pctl([r["pf"] for r in rows], 0.9)
            segm = {s: statistics.fmean([r[s] for r in rows if s in r]) if rows else None for s in SEGS}
            seg["xq_p90"] = pctl([r["xq"] for r in rows], 0.9)
            allserved = [v for v in pr[a].values() if "ttft" in v]
            seg_all = {s: med([r[s] for r in allserved if s in r]) for s in ("pf", "xq", "admit")}
            seg_all["pf_p90"] = pctl([r["pf"] for r in allserved], 0.9)
            rooms = {pr[a][rid]["room"] for rid in common if rid in pr[a]}
            W[a] = {"common_seg_median": seg, "common_seg_mean": segm, "all_served_seg": seg_all, "sends_common": send_stats(runs[a], rooms),
                    "sends_all": send_stats(runs[a], None), "prefill_tok": runs[a]["prefill_tok"], "new_tok": runs[a]["new_tok"],
                    "decode_tok": sum(r.get("completion_tokens") or 0 for r in runs[a]["recs"] if r["error"] is None),
                    "met": sum(v["met"] for v in pr[a].values()), "victims": sum(v["victim"] for v in pr[a].values()),
                    "common_met": sum(pr[a][rid]["met"] for rid in common), "refused": (w, a) in REFUSED}
        res["windows"][w] = W
        q2res[w] = q2(w, pr["fifo"], None, runs["fifo"], pr["mh_reorder"], runs["mh_reorder"])
        q2res[w]["refused"] = (w, "mh_reorder") in REFUSED
    res["q2"] = q2res
    # pooled summaries: per-window paired differences vs fifo, median over windows and sign counts
    summ = {}
    keys = [("common_seg_median", s) for s in SEGS + ("pf_p90", "xq_p90")] + \
           [("common_seg_mean", s) for s in SEGS] + \
           [("sends_common", k) for k in ("rate_med_GBps", "rate_p10_GBps", "stalled_share")] + \
           [("sends_all", k) for k in ("GB_sent", "stalled_share", "dead_send_s", "dead_wait_s", "blocked_s", "rate_med_GBps")] + \
           [("all_served_seg", k) for k in ("pf", "pf_p90", "xq", "admit")] + [(None, "prefill_tok"), (None, "new_tok"), (None, "decode_tok"),
                                                                              (None, "common_met")]
    for a in ARMS:
        S = {}
        for grp, k in keys:
            vals, diffs = [], []
            for w in WINS:
                if (w, a) in REFUSED:
                    continue
                W = res["windows"][w]
                g = (lambda x: x[a][grp][k]) if grp else (lambda x: x[a][k])
                gf = (lambda x: x["fifo"][grp][k]) if grp else (lambda x: x["fifo"][k])
                v, vf = g(W), gf(W)
                if v is None or vf is None:
                    continue
                vals.append(v)
                diffs.append(v - vf)
            S[f"{grp}.{k}" if grp else k] = {"median_over_windows": med(vals), "median_diff_vs_fifo": med(diffs),
                                             "windows_lower_than_fifo": sum(x < 0 for x in diffs), "n": len(diffs)}
        summ[a] = S
    res["summary"] = summ
    # pooled q2
    pooled = {"demoted": {"n": 0, "served": 0, "on_time": 0, "closed_at_end": 0, "late_s": []},
              "groups": defaultdict(lambda: defaultdict(int))}
    for w, q in q2res.items():
        if q["refused"]:
            continue
        for k in ("n", "served", "on_time", "closed_at_end"):
            pooled["demoted"][k] += q["demoted"][k]
        pooled["demoted"]["late_s"] += q["demoted"]["late_s"]
        for g, G in q["groups"].items():
            for k, v in G.items():
                pooled["groups"][g][k] += v
    L = pooled["demoted"]["late_s"]
    pooled["demoted"]["late_p50"] = med(L)
    pooled["demoted"]["late_p90"] = pctl(L, 0.9)
    pooled["demoted"]["late_max"] = max(L) if L else None
    pooled["groups"] = {g: dict(v) for g, v in pooled["groups"].items()}
    res["q2_pooled"] = pooled
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    # print the headline table
    for a in ARMS:
        S = summ[a]
        print(a, {k: (round(v["median_over_windows"], 3) if v["median_over_windows"] is not None else None,
                      round(v["median_diff_vs_fifo"], 3) if v["median_diff_vs_fifo"] is not None else None,
                      f'{v["windows_lower_than_fifo"]}/{v["n"]}') for k, v in S.items()})
        print()
    print(json.dumps({k: v for k, v in pooled.items()}, default=float)[:2000])


if __name__ == "__main__":
    main()
