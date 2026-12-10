#!/usr/bin/env python3
"""D162: split each missed request's TTFT into four buckets and explain the forward-end-to-landed wait.

TTFT is measured from the planned arrival (proto/deadline/score.py). Buckets, for a missed request:
  b1 wait for prefill start = prefill forward start - planned arrival (send lag, bootstrap, grant, prefill queue);
  b2 own forward(s)          = prefill_finished_time - forward start;
  b3 forward end to landed   = KV landed at the decode (d0: grant + transfer_duration) - prefill_finished_time;
  b4 landed to first token   = first token at the client - KV landed.
Forward start and end come from the prefill leg's meta_info (diag runs, --enable-metrics). For E0's stock runs
(no meta, no worker log) b2 and b3 are reported combined: b23 = landed - forward start, with forward start from p0's
ReqTimeStats (entry + bootstrap + queue).

Worker attribution of b3 (diag runs only, HIMYSLOS_XFER lines: per chunk w0 = taken, t0 = CUDA-event wait done,
t1 = send done; one worker thread in every run): inside each missed request's window [own forward end, own last
chunk's send start], worker time is split into: waiting on another request's chunk event (that chunk's forward not
finished), sending another request's bytes (with the rate), waiting or sending own earlier chunks, and idle.
Priority inversion: a missed request whose forward had finished while the worker waited more than 5 ms on another
request's chunk event inside that window (that chunk was ahead in the FIFO queue and its GPU work was not done; the
event wait itself is the evidence, since prefill_finished_time is a CPU stamp and can precede GPU completion).

usage: python diag_buckets.py diag RUN_DIR [...] | e0 RUN_DIR [...]   (RUN_DIR holds p0.log, d0.log, c<x>/)
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KV_BYTES_PER_TOKEN = 57344  # Qwen2.5-7B BF16, measured in E0 step 3
XF = re.compile(r"HIMYSLOS_XFER room=(\d+) n=(\d+) runs=(\d+) last=(\w+) w0=([\d.]+) t0=([\d.]+) t1=([\d.]+)")
RTS = re.compile(r"bootstrap_room=(\d+),.*type=(prefill|decode)\): (.*)$")


def fields(txt):
    return {k: float(v) / 1e3 if u == "ms" else float(v)
            for k, v, u in re.findall(r"(\w+)=([\d.]+)\s?(ms|GB/s|MB)?", txt)}


def load(d):
    d = Path(d)
    rdir = next(p for p in d.glob("c*") if p.is_dir())
    run = json.loads((rdir / "run.json").read_text())
    recs = [json.loads(x) for x in (rdir / "requests.jsonl").read_text().splitlines() if x.strip()]
    pf, dc, chunks = {}, {}, []
    for line in (d / "p0.log").read_text(errors="replace").splitlines():
        m = RTS.search(line)
        if m and m.group(2) == "prefill":
            pf[int(m.group(1))] = fields(m.group(3))
        m = XF.search(line)
        if m:
            chunks.append({"room": int(m.group(1)), "n": int(m.group(2)), "last": m.group(4) == "True",
                           "w0": float(m.group(5)), "t0": float(m.group(6)), "t1": float(m.group(7))})
    for line in (d / "d0.log").read_text(errors="replace").splitlines():
        m = RTS.search(line)
        if m and m.group(2) == "decode":
            dc[int(m.group(1))] = fields(m.group(3))
    return run, recs, pf, dc, sorted(chunks, key=lambda c: c["w0"])


def met(r):
    return r["error"] is None and r["finish"] != "abort" and r["first_token_s"] is not None and \
        r["first_token_s"] - r["arrival_s"] <= r["slo"]


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def analyze(d, kind):
    run, recs, pf, dc, chunks = load(d)
    t0 = run["t0_unix"]
    by_room = defaultdict(list)
    for c in chunks:
        by_room[c["room"]].append(c)
    rows, skipped = [], 0
    for r in recs:
        if met(r):
            continue
        d_ = dc.get(r["room"], {})
        if r["first_token_s"] is None or "alloc_wait_duration" not in d_:
            skipped += 1
            continue
        arr, ft = t0 + r["arrival_s"], t0 + r["first_token_s"]
        landed = d_["entry_time"] + d_["bootstrap_duration"] + d_["alloc_wait_duration"] + d_["transfer_duration"]
        if kind == "diag":
            fs, fe = r.get("prefill_forward_entry_time"), r.get("prefill_prefill_finished_time")
            if fs is None or fe is None:
                skipped += 1
                continue
        else:
            p_ = pf.get(r["room"], {})
            if "queue_duration" not in p_:
                skipped += 1
                continue
            fs, fe = p_["entry_time"] + p_.get("bootstrap_duration", 0) + p_["queue_duration"], None
        row = {"room": r["room"], "klass": r["klass"], "n": r["served_tokens"], "ttft": ft - arr,
               "b1": fs - arr, "b4": ft - landed}
        if fe is None:
            row["b23"] = landed - fs
        else:
            row["b2"], row["b3"] = fe - fs, landed - fe
            own = by_room.get(r["room"], [])
            if own:
                last_start = max(c["w0"] for c in own)
                row.update(attribute(chunks, r["room"], fe, last_start))
        rows.append(row)
    return run, rows, skipped, offered(recs, run)


def attribute(chunks, room, lo, hi):
    """Worker time inside [lo, hi] (own forward end to own last chunk taken), by what the worker was doing."""
    out = {"w_window": max(0.0, hi - lo), "w_wait_other": 0.0, "w_send_other": 0.0, "w_own": 0.0,
           "w_other_bytes": 0.0, "inversion": False, "w_inversion": 0.0}
    if hi <= lo:
        return out
    for c in chunks:
        if c["t1"] < lo or c["w0"] > hi:
            continue
        wait, send = overlap(c["w0"], c["t0"], lo, hi), overlap(c["t0"], c["t1"], lo, hi)
        if c["room"] == room:
            out["w_own"] += wait + send
            continue
        out["w_wait_other"] += wait
        out["w_send_other"] += send
        if send > 0:
            out["w_other_bytes"] += c["n"] * KV_BYTES_PER_TOKEN * send / max(c["t1"] - c["t0"], 1e-9)
        if c["t0"] - c["w0"] > 0.005 and wait > 0.005:
            out["inversion"] = True  # we were done; the worker waited on another request's unfinished GPU work
            out["w_inversion"] += wait
    out["w_idle"] = max(0.0, out["w_window"] - out["w_wait_other"] - out["w_send_other"] - out["w_own"])
    return out


def offered(recs, run):
    span = max(r["arrival_s"] for r in recs) - min(r["arrival_s"] for r in recs)
    return sum(r["served_tokens"] for r in recs) * KV_BYTES_PER_TOKEN / span


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def report(d, kind):
    run, rows, skipped, off = analyze(d, kind)
    keys = ["b1", "b2", "b3", "b23", "b4"]
    tot = sum(r["ttft"] for r in rows)
    res = {"dir": Path(d).name, "missed": len(rows), "skipped_no_record": skipped,
           "offered_kv_Bps": round(off), "ttft_median": med(r["ttft"] for r in rows),
           "median": {k: med(r.get(k) for r in rows) for k in keys if any(k in r for r in rows)},
           "share_of_missed_ttft": {k: round(sum(r.get(k, 0) for r in rows) / tot, 3)
                                    for k in keys if any(k in r for r in rows)}}
    att = [r for r in rows if "w_window" in r]
    if att:
        w = sum(r["w_window"] for r in att)
        so = sum(r["w_send_other"] for r in att)
        res["b3_worker"] = {"requests": len(att), "window_s_total": round(w, 1),
                            "share_wait_on_other_forward": round(sum(r["w_wait_other"] for r in att) / w, 3),
                            "share_send_other_bytes": round(so / w, 3),
                            "share_own_chunks": round(sum(r["w_own"] for r in att) / w, 3),
                            "share_idle": round(sum(r["w_idle"] for r in att) / w, 3),
                            "other_send_rate_Bps": round(sum(r["w_other_bytes"] for r in att) / so) if so else None,
                            "inversions": sum(r["inversion"] for r in att),
                            "inversion_wait_s": round(sum(r["w_inversion"] for r in att), 2),
                            "inversion_rooms": sorted(r["room"] for r in att if r["inversion"])}
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    kind = sys.argv[1]
    for x in sys.argv[2:]:
        report(x, kind)
