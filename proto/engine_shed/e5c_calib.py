#!/usr/bin/env python3
"""E5c's rate R_opt from the alone calibration (DESIGN_ENGINE_SHED "Amendment E5c" E5c.2; D252 item 3, D253).

Input: the run directory of run_e5.sh's calib item (replay/requests.jsonl from replay_direct.py --alone, p0.log with
patch 0006's `TRANSFER_ORDER send` lines). Validity is structural (D253 item 2); forward times are not used. A repeat
(one record, in client order) is valid when
  - the client counts it (both legs 200, a first token, no error or abort, not closed at the end);
  - it was sent at least IDLE_S after both legs of the previous attempt returned (client Unix timestamps), so one
    request at a time was in the engines;
  - its room has at least one send line with bytes > 0, every one inside the request's client span [sent, last leg
    returned], and no other room's send overlaps its send interval;
  - its prefill was not chunked (D254 item 2), where the log shows it: its prompt is at most the run's
    chunked_prefill_size (p0.log's server_args), and when p0.log has `Prefill batch` lines, one of the lines between
    the previous room's first send and its own first send has #new-token + #cached-token >= its prompt (the whole
    prompt in one batch). Without such lines in the log, chunking is reported as not logged and not checked.
Rate of a valid repeat: its send lines' bytes over [first t0, last t1]. The first MIN_VALID valid repeats in client
order are used (the later rows are the at most 5 re-runs of broken ones, D253 item 2). R_opt = their maximum (D253
item 1), rounded up to three significant figures so that it stays at or above every repeat. With fewer than MIN_VALID
valid repeats the calibration fails (exit 1) and mh_opt does not run.

usage: python e5c_calib.py RUN_DIR [--json OUT]    writes RUN_DIR/r_opt.json; prints it
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

MIN_VALID = 10
IDLE_S = 5.0
CLOCK_TOL_S = 0.05  # client and server stamps come from one host's clock; this covers log and scheduling jitter
SEND = re.compile(r"TRANSFER_ORDER send shard=\d+ room=(\d+) last=\d bytes=(\d+) t0=([\d.]+) t1=([\d.]+)")
PREFILL = re.compile(r"Prefill batch, #new-seq: \d+, #new-token: (\d+), #cached-token: (\d+)")
CHUNK = re.compile(r"chunked_prefill_size=(-?\d+)")


def chunk_size(p0: str) -> int | None:
    """The run's chunked_prefill_size from SGLang's server_args line (None if not logged; <= 0 means no chunking)."""
    m = CHUNK.search(p0)
    return None if m is None else int(m.group(1))


def prefill_segments(p0: str) -> dict:
    """Room -> the prefill batch sizes (new + cached tokens) logged after the previous room's first send line and
    before this room's first send line. The client is serial, so these are this request's batches."""
    out, pending = {}, []
    for line in p0.splitlines():
        m = PREFILL.search(line)
        if m:
            pending.append(int(m.group(1)) + int(m.group(2)))
            continue
        m = SEND.search(line)
        if m and int(m.group(1)) not in out:
            out[int(m.group(1))], pending = pending, []
    return out


def client_ok(r: dict) -> bool:
    return (r.get("http_status") == 200 and r.get("prefill_status") == 200 and r.get("error") is None
            and r.get("finish") != "abort" and r.get("first_token_s") is not None and not r.get("closed_at_end"))


def sends(p0: str) -> dict:
    out = {}
    for m in SEND.finditer(p0):
        room, b, t0, t1 = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
        if b > 0:
            out.setdefault(room, []).append((b, t0, t1))
    return out


def repeats(recs: list[dict], p0: str) -> list[dict]:
    by_room, segs, chunk = sends(p0), prefill_segments(p0), chunk_size(p0)
    logged = PREFILL.search(p0) is not None
    out, prev_done = [], None
    for r in recs:
        why = []
        done = max((x for x in (r.get("prefill_done_unix"), r.get("decode_done_unix")) if x is not None), default=None)
        if not client_ok(r):
            why.append("the client did not count it")
        if r.get("sent_unix") is None or done is None:
            why.append("client timestamps missing")
        elif prev_done is not None and r["sent_unix"] < prev_done + IDLE_S - CLOCK_TOL_S:
            why.append(f"sent {r['sent_unix'] - prev_done:.3f} s after the previous attempt returned (< {IDLE_S} s)")
        n = r.get("served_tokens")
        if n is not None and chunk is not None and 0 < chunk < n:
            why.append(f"prompt {n} exceeds chunked_prefill_size {chunk} (chunked prefill)")
        elif n is not None and logged and r.get("room") in segs and not any(x >= n for x in segs[r["room"]]):
            why.append(f"prefill chunked: no single prefill batch of {n} tokens before its send")
        ss = by_room.get(r.get("room"), [])
        rate = None
        if not ss:
            why.append("no send line for its room")
        else:
            a, b = min(s[1] for s in ss), max(s[2] for s in ss)
            if r.get("sent_unix") is not None and done is not None and not (
                    r["sent_unix"] - CLOCK_TOL_S <= a and b <= done + CLOCK_TOL_S):
                why.append("a send lies outside the request's client span")
            if any(o != r.get("room") and s[1] < b and s[2] > a for o, sl in by_room.items() for s in sl):
                why.append("another room's send overlaps its send")
            rate = sum(s[0] for s in ss) / (b - a) if b > a else None
            if rate is None:
                why.append("zero-length send interval")
        out.append({"rid": r.get("rid"), "room": r.get("room"), "rate_Bps": rate,
                    "bytes": sum(s[0] for s in ss), "sends": len(ss), "valid": not why, "invalid_for": why})
        prev_done = done if done is not None else prev_done
    return out


def ceil3(x: float) -> float:
    """x rounded up to three significant figures."""
    e = math.floor(math.log10(x)) - 2
    v = math.ceil(round(x / 10**e, 9)) * 10**e
    return float(f"{v:.3g}")


def calibrate(d: Path) -> dict:
    recs = [json.loads(x) for x in (d / "replay" / "requests.jsonl").read_text().splitlines() if x.strip()]
    p0 = (d / "p0.log").read_text(errors="replace")
    rep = repeats(recs, p0)
    rates = [x["rate_Bps"] for x in rep if x["valid"]][:MIN_VALID]
    res = {"dir": str(d), "chunked_prefill_size": chunk_size(p0), "chunking_logged": PREFILL.search(p0) is not None,
           "rule": "max of the first 10 valid alone repeats, rounded up to 3 sig. figures (D253)",
           "attempts": len(rep), "valid": len(rates), "min_valid": MIN_VALID, "repeats": rep}
    if len(rates) < MIN_VALID:
        return res | {"ok": False, "r_opt_bps": None,
                      "verdict": f"calibration failed: {len(rates)} valid repeats (< {MIN_VALID}); mh_opt does not run"}
    return res | {"ok": True, "r_opt_bps": ceil3(max(rates)), "max_Bps": max(rates), "min_Bps": min(rates),
                  "median_Bps": statistics.median(rates), "spread_max_over_min": max(rates) / min(rates)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = calibrate(a.run_dir)
    txt = json.dumps(res, indent=1)
    (a.run_dir / "r_opt.json").write_text(txt + "\n")
    if a.json:
        a.json.write_text(txt + "\n")
    print(txt)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
