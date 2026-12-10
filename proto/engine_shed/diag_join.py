#!/usr/bin/env python3
"""D161 diagnosis: per-request phases from client records, ReqTimeStats and the HIMYSLOS_XFER log (our engine copy).

Phases (wall clock, seconds after the request's send): decode grant (d0), prefill forward start and end (prefill leg
meta_info), first KV send call start and last send call end (HIMYSLOS_XFER t0 and t1 on p0; w0 is when the transfer
worker took the chunk, before its CUDA event wait), KV landed (d0 grant + transfer_duration), first token (client).
Input: a calib.py pair JSON or a replay_direct.py run directory, plus p0.log and d0.log.

usage: python diag_join.py pair RUN.json P0 D0 | replay RUNDIR P0 D0   [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

XF = re.compile(r"HIMYSLOS_XFER room=(\d+) n=(\d+) runs=(\d+) last=(\w+) w0=([\d.]+) t0=([\d.]+) t1=([\d.]+) ret=(\S+)")
RTS = re.compile(r"bootstrap_room=(\d+),.*type=(prefill|decode)\): (.*)$")


def fields(txt):
    f = {}
    for k, v, unit in re.findall(r"(\w+)=([\d.]+)\s?(ms|GB/s|MB)?", txt):
        f[k] = float(v) / 1e3 if unit == "ms" else float(v)
    return f


def load_logs(p0, d0):
    xf, pf, dc = defaultdict(list), {}, {}
    for line in Path(p0).read_text(errors="replace").splitlines():
        m = XF.search(line)
        if m:
            xf[int(m.group(1))].append({"n": int(m.group(2)), "runs": int(m.group(3)), "last": m.group(4) == "True",
                                        "w0": float(m.group(5)), "t0": float(m.group(6)), "t1": float(m.group(7)),
                                        "ret": m.group(8)})
        m = RTS.search(line)
        if m and m.group(2) == "prefill":
            pf[int(m.group(1))] = fields(m.group(3))
    for line in Path(d0).read_text(errors="replace").splitlines():
        m = RTS.search(line)
        if m and m.group(2) == "decode":
            dc[int(m.group(1))] = fields(m.group(3))
    return xf, pf, dc


def row(name, n, room, send, fwd_start, fwd_end, first_token, xf, dc, slo=None):
    d = dc.get(room, {})
    out = {"name": name, "n": n, "room": room, "slo": slo}
    rel = lambda t: None if t is None else round(t - send, 4)  # noqa: E731
    if "alloc_wait_duration" in d:
        g = d["entry_time"] + d["bootstrap_duration"] + d["alloc_wait_duration"]
        out["grant"], out["kv_landed"] = rel(g), rel(g + d["transfer_duration"])
    out["fwd_start"], out["fwd_end"], out["first_token"] = rel(fwd_start), rel(fwd_end), rel(first_token)
    x = sorted(xf.get(room, []), key=lambda c: c["t0"])
    if x:
        out["chunks"] = len(x)
        out["send_first_w0"], out["send_first_t0"] = rel(x[0]["w0"]), rel(x[0]["t0"])
        out["send_last_t1"] = rel(max(c["t1"] for c in x))
        out["event_wait_s"] = round(sum(c["t0"] - c["w0"] for c in x), 4)
        out["send_s"] = round(sum(c["t1"] - c["t0"] for c in x), 4)
        out["runs"] = sum(c["runs"] for c in x)
        out["runs_per_token"] = round(out["runs"] / max(1, sum(c["n"] for c in x)), 4)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["pair", "replay"])
    ap.add_argument("src", type=Path)
    ap.add_argument("p0", type=Path)
    ap.add_argument("d0", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    xf, pf, dc = load_logs(a.p0, a.d0)
    rows = []
    if a.kind == "pair":
        run = json.loads(a.src.read_text())
        for r in run["requests"]:
            meta = (r.get("prefill") or {}).get("meta") or {}
            ft = ((r.get("decode") or {}).get("chunk_walls") or [None])[0]
            rows.append(row(r["name"], r["n"], r["room"], r["send_wall"], meta.get("forward_entry_time"),
                            meta.get("prefill_finished_time"), ft, xf, dc))
            print(json.dumps(rows[-1]))
    else:
        t0 = json.loads((a.src / "run.json").read_text())["t0_unix"]
        recs = [json.loads(x) for x in (a.src / "requests.jsonl").read_text().splitlines() if x.strip()]
        for r in recs:
            ft = None if r["first_token_s"] is None else t0 + r["first_token_s"]
            x = row(r["rid"], r["served_tokens"], r["room"], t0 + r["sent_s"], r.get("prefill_forward_entry_time"),
                    r.get("prefill_prefill_finished_time"), ft, xf, dc, r["slo"])
            x["met"] = r["error"] is None and r["finish"] != "abort" and x["first_token"] is not None \
                and r["first_token_s"] - r["arrival_s"] <= r["slo"]
            rows.append(x)
        for met in (True, False):
            sel = [x for x in rows if x["met"] is met and x.get("fwd_end") is not None and x.get("kv_landed")]
            if not sel:
                continue
            keys = ["grant", "fwd_start", "fwd_end", "send_first_w0", "send_first_t0", "send_last_t1", "kv_landed",
                    "first_token", "event_wait_s", "send_s", "runs_per_token"]
            med = {k: round(statistics.median(x[k] for x in sel if x.get(k) is not None), 4)
                   for k in keys if any(x.get(k) is not None for x in sel)}
            fwd = statistics.median(x["fwd_end"] - x["fwd_start"] for x in sel)
            print(json.dumps({"met": met, "count": len(sel), "median_after_send": med, "forward_s": round(fwd, 4)}))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=0) + "\n")


if __name__ == "__main__":
    main()
