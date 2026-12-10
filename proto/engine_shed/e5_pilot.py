#!/usr/bin/env python3
"""E5 pilot analysis (DESIGN_ENGINE_SHED 12.6, D169): per run, attainment over the scored window, the throttle-binding
flag per window, nokey, poll and CPU cost, the bytes check and the restart and run times; across the fifo repeats,
the power rule's n and the A/A bar.

A run directory (run_e5.sh) holds p0.log, d0.log, timing_*.json and replay/{requests.jsonl, run.json}.
Scored requests: arrival_s >= --warmup-s (60 s of wall warm-up). met = first token within slo of the planned
arrival, not aborted, no error (proto/deadline/score.py's rule).

Send rates (--rates DIR ...): per run, from the patched `TRANSFER_ORDER send` lines or, on the stock engine, from
diag_0001's `HIMYSLOS_XFER` lines (bytes = pages x 57,344 B, send = t1 - t0): bytes over summed send time, the median
rate of sends of at least 100 MB, and the slow sends (below 0.3 GB/s) with their share of send time.

usage: python e5_pilot.py --fifo DIR DIR DIR [--other DIR ...] [--rates DIR ...] [--warmup-s 60] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

KV_BYTES_PER_TOKEN = 57344  # Qwen2.5-7B BF16 (README 0006)
Z = 2.50 + 0.84  # two-sided z at alpha 0.05 / 4 plus z at 80% power (DESIGN 12.6)
KV = re.compile(r"(\w+)=(\S+)")


def kv(line: str, prefix: str) -> dict:
    out = {}
    for k, v in KV.findall(line.split(prefix, 1)[1]):
        if k in ("room", "late_room", "seq", "shard"):  # 62-bit ids: keep exact
            out[k] = int(v) if v.lstrip("-").isdigit() else v
            continue
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def met(r: dict) -> bool:
    return (r["error"] is None and r["finish"] != "abort" and r["first_token_s"] is not None
            and r["first_token_s"] - r["arrival_s"] <= r["slo"])


def run_summary(d: Path, warmup_s: float) -> dict:
    recs = [json.loads(x) for x in (d / "replay" / "requests.jsonl").read_text().splitlines() if x.strip()]
    scored = [r for r in recs if r["arrival_s"] >= warmup_s]
    n_met = sum(met(r) for r in scored)
    by = defaultdict(lambda: [0, 0])
    for r in scored:
        by[r["klass"]][0] += met(r)
        by[r["klass"]][1] += 1
    tok = sum(r["served_tokens"] for r in scored)
    log = (d / "p0.log").read_text(errors="replace").splitlines()
    windows = [kv(x, "TRANSFER_ORDER window") for x in log if "TRANSFER_ORDER window" in x]
    sends = [kv(x, "TRANSFER_ORDER send") for x in log if "TRANSFER_ORDER send" in x]
    traffic = [w for w in windows if w.get("sends", 0) > 0]
    sent_by_room = defaultdict(float)
    for s in sends:
        sent_by_room[int(s["room"])] += s["bytes"]
    expect = {r["room"]: r["served_tokens"] * KV_BYTES_PER_TOKEN for r in recs if r["room"] is not None}
    full = [rm for rm in expect if rm in sent_by_room and r_finished(recs, rm)]
    bytes_ok = sum(sent_by_room[rm] == expect[rm] for rm in full)
    t = {}
    for f in ("timing_up", "timing_replay", "timing_down"):
        p = d / f"{f}.json"
        if p.exists():
            t.update(json.loads(p.read_text()))
    busy = sum(w["busy_s"] for w in traffic)
    rates = [w["rate_busy"] for w in traffic if isinstance(w["rate_busy"], float)]
    return {
        "dir": d.name, "requests": len(recs), "scored": len(scored), "met": n_met,
        "attainment": n_met / len(scored) if scored else None,
        "token_weighted": sum(r["served_tokens"] for r in scored if met(r)) / tok if tok else None,
        "per_class": {k: round(v[0] / v[1], 4) for k, v in sorted(by.items())},
        "errors": sum(r["error"] is not None for r in recs), "aborts": sum(r["finish"] == "abort" for r in recs),
        "windows": len(windows), "windows_traffic": len(traffic),
        "binding_1": sum(w.get("binding") == 1.0 for w in traffic),
        "binding_0": [round(w["now"], 1) for w in traffic if w.get("binding") == 0.0],
        "rate_busy_min_max": [min(rates, default=None), max(rates, default=None)],
        "rate_busy_all": sum(w["bytes"] for w in traffic) / busy if busy else None,
        "ready_wait_share": sum(w["ready_wait_s"] for w in traffic) / (busy + sum(w["ready_wait_s"] for w in traffic))
        if busy else None,
        "nokey": sum(w.get("nokey", 0) for w in windows),
        "mh_fail_lines": sum("TRANSFER_ORDER mh_fail" in x for x in log),
        "no_query_notice": sum("event without query()" in x for x in log),
        "tracebacks": sum("Traceback" in x for x in log),
        "polls": sum(w.get("polls", 0) for w in windows), "poll_s": sum(w.get("poll_s", 0) for w in windows),
        "scan_s": sum(w.get("scan_s", 0) for w in windows), "cpu_s": sum(w.get("cpu_s", 0) for w in windows),
        "wall_s_windows": sum(w.get("wall_s", 0) for w in windows),
        "bytes_check": f"{bytes_ok} of {len(full)} served rooms sent exactly served_tokens x {KV_BYTES_PER_TOKEN} B",
        "restart_s": t["up"] - t["launch_start"] if "up" in t else None,
        "replay_s": t["replay_end"] - t["replay_start"] if "replay_end" in t else None,
        "down_s": t["down_end"] - t["down_start"] if "down_end" in t else None,
        "item_s": t["down_end"] - t["launch_start"] if "down_end" in t and "launch_start" in t else None,
    }


XFER = re.compile(r"HIMYSLOS_XFER room=(\d+) n=(\d+) runs=\d+ last=\w+ w0=([\d.]+) t0=([\d.]+) t1=([\d.]+)")


def send_rates(d: Path) -> dict:
    """Per-send bytes and seconds from either log form; see the module docstring."""
    log = (d / "p0.log").read_text(errors="replace").splitlines()
    pairs = []
    for x in log:
        if "TRANSFER_ORDER send" in x:
            f = kv(x, "TRANSFER_ORDER send")
            pairs.append((f["bytes"], f["send_s"]))
        else:
            m = XFER.search(x)
            if m:
                pairs.append((int(m.group(2)) * KV_BYTES_PER_TOKEN, float(m.group(5)) - float(m.group(4))))
    pairs = [(b, t) for b, t in pairs if b > 0 and t > 0]
    tot_b, tot_t = sum(b for b, _ in pairs), sum(t for _, t in pairs)
    big = [b / t for b, t in pairs if b >= 1e8]
    slow = [(b, t) for b, t in pairs if b / t < 3e8]
    return {"dir": d.name, "sends": len(pairs), "GB": round(tot_b / 1e9, 2), "send_s": round(tot_t, 1),
            "rate_send_GBps": round(tot_b / tot_t / 1e9, 3) if tot_t else None,
            "median_rate_100MB_GBps": round(statistics.median(big) / 1e9, 3) if big else None,
            "slow_sends": len(slow), "slow_share_of_send_time": round(sum(t for _, t in slow) / tot_t, 3) if tot_t
            else None, "max_send_s": round(max((t for _, t in pairs), default=0.0), 2)}


def r_finished(recs: list, room: int) -> bool:
    return any(r["room"] == room and r["error"] is None and r["finish"] != "abort" and r["first_token_s"] is not None
               for r in recs)


def power(fifo: list[dict]) -> dict:
    att = [f["attainment"] for f in fifo]
    s_rep = statistics.stdev([math.log(a) for a in att])
    s = math.sqrt(2) * s_rep
    n = next((k for k in range(10, 15) if Z * s / math.sqrt(k) <= math.log(1.05)), None)
    mets = [f["met"] for f in fifo]
    aa = max(0.02 * fifo[0]["scored"], 2.5 * math.sqrt(2) * statistics.stdev(mets))
    out = {"attainment": att, "met": mets, "s_rep": s_rep, "s": s, "n": n if n is not None else 10,
           "underpowered": n is None, "aa_bar_met": aa,
           "s_rep_max_n10": math.log(1.05) * math.sqrt(10) / Z / math.sqrt(2),
           "s_rep_max_n14": math.log(1.05) * math.sqrt(14) / Z / math.sqrt(2)}
    if n is None:
        out["mde_ratio_n10"] = math.exp(Z * s / math.sqrt(10))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fifo", type=Path, nargs="*", default=[])
    ap.add_argument("--other", type=Path, nargs="*", default=[])
    ap.add_argument("--rates", type=Path, nargs="*", default=[])
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = {"runs": [run_summary(d, a.warmup_s) for d in a.fifo + a.other]}
    res["rates"] = [send_rates(d) for d in a.fifo + a.other + a.rates]
    if len(a.fifo) >= 2:
        res["power"] = power(res["runs"][: len(a.fifo)])
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.json:
        a.json.write_text(txt + "\n")


if __name__ == "__main__":
    main()
