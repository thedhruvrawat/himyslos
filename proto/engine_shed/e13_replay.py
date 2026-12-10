#!/usr/bin/env python3
"""E13 binding check (b): replay one FIFO run's logged send queue under FIFO and under srpt_cap (E13 plan v0.4,
section 4 step 5). EXPLORATORY, replay from hardware logs; open loop. Pure stdlib.

usage: python proto/engine_shed/e13_replay.py RUN_DIR --step S --warm-s W [--json OUT]
  RUN_DIR holds replay/requests.jsonl and p0.log of one FIFO run (E13 module, order fifo).

Model (fixed in the plan):
- One serial worker per shard. Each room's chunks are the room's pick lines in order (pick k pairs with the room's
  k-th send line); a chunk's service time is its logged send duration t1 - t0.
- Readiness: chunk k of K of a room is ready at entry + (finished - entry) x k / K, with entry and finished the
  request's prefill_forward_entry_time and prefill_prefill_finished_time (absolute; one forward span is logged per
  request, so readiness inside it is interpolated).
- FIFO: chunks in pick-line seq order; each starts at max(worker free, its readiness) (FIFO blocks on its head).
- srpt_cap: at each decision time, among ready room heads: capped first (now + step > d + 2B, earliest cap), else
  fewest remaining bytes (the room's unsent chunks, sent or not yet ready), ties by the head's seq; with no ready head
  the worker waits for the next readiness.
- First token: the request's logged first token shifted by (replayed end - logged end) of its last send. So the
  residual after the last send (decode admission and first step) is the logged one. Prefill is held as logged.
- V = 1 if ttft <= slo else exp(-(ttft - slo) / slo) (k = 1); a request with no first token or no send lines keeps
  its logged outcome (V = 0 without a first token). Scored: arrival_s >= warm_s.
- demote: E9's mh_scav walk at G = inf (Moore-Hodgson over queued kept rooms in deadline order at a fixed rate, the
  victim the largest remaining; victims move to the late tier for good, served by arrival d - B only when no kept
  head is ready). A room is queued from its forward entry. Rate: --rate-bps, default the run's busy send rate.
Output (plan v0.5, B1): the gate |V srpt_cap - V FIFO| (replayed; no sign); V srpt_cap - V demote (replayed;
reported, never gates); the fidelity line: replayed FIFO V against logged V, and |replayed - logged TTFT| (median,
p90) over scored requests with a first token.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

CAP_K = 2.0
BUDGET = {"short": 2.0, "long": 6.0, "very_long": 10.0}
LINE = re.compile(r"TRANSFER_ORDER (pick|send) (.*)$")
KV = re.compile(r"(\w+)=(\S+)")


def value(ttft, slo):
    if ttft is None or not math.isfinite(ttft):
        return 0.0
    return 1.0 if ttft <= slo else math.exp(-(ttft - slo) / slo)


def load(run: Path):
    reqs = [json.loads(x) for x in (run / "replay" / "requests.jsonl").read_text().splitlines() if x.strip()]
    picks, sends = {}, {}
    for line in (run / "p0.log").read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        f = dict(KV.findall(m.group(2)))
        room = f["room"]
        if m.group(1) == "pick":
            picks.setdefault(room, []).append(f)
        else:
            sends.setdefault(room, []).append(f)
    return reqs, picks, sends


def chunks_of(reqs, picks, sends):
    """Chunk records: room, shard, seq, bytes, dur, ready, logged t1, d, B, last."""
    by_room = {str(r["room"]): r for r in reqs if r.get("room") is not None}
    out = []
    for room, pl in picks.items():
        sl = sends.get(room, [])
        r = by_room.get(room)
        if r is None or len(sl) < len(pl):
            continue  # a room without its request record or with unsent picks (e.g. failed) keeps its outcome
        k_tot = len(pl)
        e, fin = r.get("prefill_forward_entry_time"), r.get("prefill_prefill_finished_time")
        for k, (p, s) in enumerate(zip(pl, sl[:len(pl)], strict=True)):
            t0, t1 = float(s["t0"]), float(s["t1"])
            ready = t0 if e is None or fin is None else e + (fin - e) * (k + 1) / k_tot
            put = min(ready, t0) if e is None else min(e, ready, t0)
            d = float(p["deadline"])
            if not math.isfinite(d):  # D498 B1: a keyless run would replay plain SRPT and a gate of 0
                raise ValueError(f"room {room}: non-finite deadline {p['deadline']!r}; the FIFO run needs order keys")
            out.append({"room": room, "shard": p["shard"], "seq": int(p["seq"]), "bytes": int(p["bytes"]),
                        "dur": max(0.0, t1 - t0), "ready": min(ready, t0), "t1": t1, "put": put,
                        "d": d, "B": BUDGET[r["klass"]], "k": k})
    return out


def replay(chunks, order, step, rate=None):
    """Replayed end time of every chunk, keyed (room, k). order: fifo, srpt_cap or demote (E9's mh_scav walk at
    G = inf with the late tier in arrival order, walking at `rate` bytes per second)."""
    end = {}
    for shard in sorted({c["shard"] for c in chunks}):
        cs = sorted((c for c in chunks if c["shard"] == shard), key=lambda c: (c["room"], c["k"]))
        rooms = {}
        for c in cs:
            rooms.setdefault(c["room"], []).append(c)
        t = min(c["ready"] for c in cs)
        if order == "fifo":
            for c in sorted(cs, key=lambda c: c["seq"]):
                t = max(t, c["ready"]) + c["dur"]
                end[(c["room"], c["k"])] = t
            continue
        nxt = {room: 0 for room in rooms}
        bg = set()  # demote: rooms moved to the late tier for good
        left = len(cs)
        while left:
            heads = [(room, rooms[room][i]) for room, i in nxt.items() if i < len(rooms[room])]
            ready = [(room, c) for room, c in heads if c["ready"] <= t]
            if not ready:
                t = min(c["ready"] for _, c in heads)
                continue

            def rem(room, rooms=rooms, nxt=nxt):
                return sum(x["bytes"] for x in rooms[room][nxt[room]:])

            if order == "srpt_cap":
                def key(rc, t=t, rem=rem):
                    room, c = rc
                    cap = c["d"] + CAP_K * c["B"]
                    if t + step > cap:
                        return (1, cap, c["seq"])
                    return (2, rem(room), c["seq"])
            elif order == "demote":
                queued = sorted((rooms[room][0]["d"], c["seq"], room) for room, c in heads
                                if room not in bg and rooms[room][0]["put"] <= t)
                tw, kept = t, []
                for d, sq, room in queued:  # Moore-Hodgson walk over the kept, queued rooms in deadline order
                    b = rem(room)
                    tw += b / rate
                    kept.append((-b, sq, room))
                    kept.sort()
                    if tw + step > d:
                        nb, _, victim = kept.pop(0)
                        tw += nb / rate
                        bg.add(victim)

                def key(rc, bg=bg):
                    room, c = rc
                    if room in bg:
                        return (2, c["d"] - c["B"], c["seq"])
                    return (1, c["d"], c["seq"])
            else:
                raise ValueError(order)
            room, c = min(ready, key=key)
            t += c["dur"]
            end[(room, c["k"])] = t
            nxt[room] += 1
            left -= 1
    return end


def score(reqs, chunks, end, warm_s):
    """(mean V, scored count, TTFTs by rid: None without a first token)."""
    last = {}
    for c in chunks:
        if c["room"] not in last or c["k"] > last[c["room"]]["k"]:
            last[c["room"]] = c
    vs, tt = [], {}
    for r in reqs:
        if r["arrival_s"] < warm_s:
            continue
        ft = r.get("first_token_s")
        ttft = None if ft is None else ft - r["arrival_s"]
        c = last.get(str(r.get("room")))
        if ttft is not None and c is not None and end is not None:
            ttft += end[(c["room"], c["k"])] - c["t1"]
        vs.append(value(ttft, r["slo"]))
        tt[r["rid"]] = ttft
    return (sum(vs) / len(vs) if vs else math.nan), len(vs), tt


def run(run_dir, step, warm_s, rate=None):
    reqs, picks, sends = load(Path(run_dir))
    chunks = chunks_of(reqs, picks, sends)
    if rate is None:  # the run's busy send rate: bytes over summed send durations
        dur = sum(c["dur"] for c in chunks)
        rate = sum(c["bytes"] for c in chunks) / dur if dur > 0 else math.inf
    logged, n, tt_log = score(reqs, chunks, None, warm_s)
    fifo, _, tt_fifo = score(reqs, chunks, replay(chunks, "fifo", step), warm_s)
    srpt, _, _ = score(reqs, chunks, replay(chunks, "srpt_cap", step), warm_s)
    dem, _, _ = score(reqs, chunks, replay(chunks, "demote", step, rate), warm_s)
    diffs = sorted(abs(tt_fifo[k] - tt_log[k]) for k in tt_log if tt_log[k] is not None)
    return {"run": str(run_dir), "scored": n, "chunks": len(chunks), "rate_bps": rate,
            "V_logged": logged, "V_fifo_replay": fifo, "V_srpt_cap_replay": srpt, "V_demote_replay": dem,
            "gate_abs_dV_srpt_cap_vs_fifo": abs(srpt - fifo), "reported_dV_srpt_cap_vs_demote": srpt - dem,
            "fidelity_V_fifo_replay_minus_logged": fifo - logged,
            "fidelity_ttft_abs_diff_median_s": diffs[len(diffs) // 2] if diffs else math.nan,
            "fidelity_ttft_abs_diff_p90_s": diffs[int(0.9 * (len(diffs) - 1))] if diffs else math.nan}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--step", type=float, required=True, help="decode step delta, seconds")
    ap.add_argument("--warm-s", type=float, required=True, help="scored when arrival_s >= this (6 / compress)")
    ap.add_argument("--rate-bps", type=float, help="demote walk rate; default the run's busy send rate")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    out = run(a.run_dir, a.step, a.warm_s, a.rate_bps)
    print(f"fidelity: replayed FIFO V {out['V_fifo_replay']:.4f} vs logged {out['V_logged']:.4f}; "
          f"|TTFT replayed - logged| median {out['fidelity_ttft_abs_diff_median_s']:.3f} s, "
          f"p90 {out['fidelity_ttft_abs_diff_p90_s']:.3f} s")
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
