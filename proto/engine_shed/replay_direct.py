#!/usr/bin/env python3
"""Open-loop replay of a make_slice.py slice with direct legs (DESIGN_ENGINE_SHED 2 and 9, client C; E0 subset).

E0 subset: arms ref, fifo and prio only, no client timeouts, no deadline header (those come with the full client).
Each row is sent at t0 + arrival_s on both legs with the same body and bootstrap fields (twin.py's front), following
sgl-router's PD semantics (D151): the prefill leg runs in a detached task whose connection stays open until the
prefill answers; the request's record is the decode leg. Body as proto/deadline/replay.py: seeded random token ids
(no prefix sharing), max_new_tokens = the trace's output length, ignore_eos, temperature 0. The prio arm sends the
body field `priority` = class rank (short 0, long 1, very_long 2) on both legs; the engines must run with
--enable-priority-scheduling --schedule-low-priority-values-first --disable-priority-preemption.
E5 (patch 0006, D166 H1): --order-keys adds, in every arm, the body fields `deadline` (absolute Unix seconds: t0 +
arrival_s + slo, patch 0001's field) and `priority` = class rank, so the class, edf and mh orders see real keys. E5
servers run without --enable-priority-scheduling, so the prefill queue stays FCFS; the transfer order's class
direction is fixed in transfer_order.py (smaller rank first). E5 runs pass --transfer-order with the servers'
SGLANG_TRANSFER_ORDER; a non-fifo order without --order-keys is refused before anything is sent (D166 round 2).

End of a run: at last arrival + max SLO + GRACE_S every open leg is closed. Every TTFT outcome is decided by then
(a request without a first token at arrival + slo has missed), so closing changes no score; it bounds the wall time.
Records are replay.py's (score.py reads them), plus room, the prefill leg's status and (D161 diagnosis) the prefill
leg's meta_info forward_entry_time and prefill_finished_time (servers with --enable-metrics).
Times are seconds after t0.
E5c calibration (D252 item 3, D253 item 2): --alone N replaces the open loop with a serial client. Rows are attempts,
in file order: each one's two legs are sent together only after both legs of the previous attempt returned and
--alone-idle-s (5 s) passed, so one request at a time is in the engines. It stops at N valid attempts (both legs 200,
a first token, no error or abort; at most --alone-timeout-s each) or when the rows run out. Each record carries the
client's Unix timestamps (sent_unix, prefill_done_unix, decode_done_unix) as the proof of the structure.
Step 1 (docs/explore/STEP1_TCP_CABORT_PLAN.md, arm fifo_cabort): --abort-at-deadline gives each request a rid (body
field `rid` on both legs, abort_rid: unique and prefix-free, since SGLang's AbortReq matches by prefix) and a timer at
t0 + arrival_s + slo - step (--abort-step-s, default ABORT_STEP_S), the deadline minus the decode step that the
servers' fifo_late and fifo_demote use (run_e5.sh passes the same DECODE_STEP to both). When the timer fires and
the request has no first token and its decode leg is still open, the client cancels both legs (it stops waiting) and
sends stock SGLang's POST /abort_request {"rid": ...} to the prefill and the decode server at once. The record gets
abort_rid and cabort (None, or the planned and actual send times and each server's reply: status, body, reply time);
run.json gets abort_at_deadline. An aborted request's decode leg ends as a client close (closed_at_end True, no error),
so it scores as a miss. Off by default; off, the client sends and records exactly what it did before
(tests/test_step1.py).

usage: python replay_direct.py --slice S.jsonl --arm ref|fifo|prio --out DIR [--seed 0] [--limit N] [--order-keys]
       [--transfer-order fifo|class|srpt|edf|mh|rfifo] [--alone N [--alone-idle-s 5] [--alone-timeout-s 120]]
       [--abort-at-deadline] [--close-budgets K]
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as R  # noqa: E402  proto/deadline/replay.py, copied beside this file

P = ("127.0.0.1", 31000, 32000)
D = ("127.0.0.1", 31100)
USER_AGENT = "himyslos-gate0-twin/1"
RANK = {"short": 0, "long": 1, "very_long": 2}
GRACE_S = 5.0
ABORT_STEP_S = 0.0100  # --abort-at-deadline: run_e5.sh's SGLANG_TRANSFER_ORDER_DECODE_STEP_S (D186), fifo_late's step
ABORT_TIMEOUT_S = 10.0  # per /abort_request call; a timeout is recorded as that server's reply


async def prefill_leg(session, body, rec):
    try:
        async with session.post(f"http://{P[0]}:{P[1]}/generate", json=body) as r:
            async for raw in r.content:
                ev = R.parse_event(raw.decode("utf-8", "replace"))
                meta = (ev or {}).get("meta_info") or {}
                for k in ("forward_entry_time", "prefill_finished_time"):  # wall clock, with --enable-metrics
                    if k in meta:
                        rec["prefill_" + k] = meta[k]
            rec["prefill_status"] = r.status
    except asyncio.CancelledError:
        rec["prefill_status"] = "closed"
        raise
    except Exception as e:  # noqa: BLE001 - recorded
        rec["prefill_status"] = f"error {type(e).__name__}"[:100]


async def decode_leg(session, body, rec, t0):
    try:
        async with session.post(f"http://{D[0]}:{D[1]}/generate", json=body) as r:
            rec["http_status"] = r.status
            if r.status != 200:
                rec["error"] = (await r.text())[:500]
                return
            async for raw in r.content:
                ev = R.parse_event(raw.decode("utf-8", "replace"))
                if ev is not None:
                    R.fold_event(rec, ev, time.time() - t0)
    except asyncio.CancelledError:
        rec["closed_at_end"] = True
        raise
    except Exception as e:  # noqa: BLE001 - a transport failure is a logged miss
        rec["error"] = f"{type(e).__name__}: {e}"[:500]


TRANSFER_ORDERS = ("fifo", "class", "srpt", "edf", "mh", "rfifo", "edfl")  # transfer_order.ORDERS


def check_order_keys(transfer_order, order_keys, error):
    """E5 preflight: a non-fifo arm without --order-keys would run class, edf and mh with no keys; refuse it."""
    if transfer_order not in (None, "fifo") and not order_keys:
        error(f"--transfer-order {transfer_order} needs --order-keys (D166): without keys the arm reduces to FIFO")


def order_fields(row, t0):
    """E5's per-request order keys (D166 H1): the 0001 deadline field and the class rank as priority."""
    return {"deadline": t0 + row["arrival_s"] + row["slo"], "priority": RANK[row["klass"]]}


def abort_rid(row, room) -> str:
    """The rid --abort-at-deadline sends. SGLang's AbortReq.matches is rid.startswith, so rids must be prefix-free:
    the slice rid (an int) ends at '-', and the room (below 2^62) is 16 hex digits wide."""
    return f"cab-{row['rid']}-{room:016x}"


async def post_abort(session, host, port, rid, t0):
    """One stock POST /abort_request; the reply (or the exception) with its time after t0."""
    try:
        async with session.post(f"http://{host}:{port}/abort_request", json={"rid": rid},
                                timeout=aiohttp.ClientTimeout(total=ABORT_TIMEOUT_S)) as r:
            return {"status": r.status, "body": (await r.text())[:200], "reply_s": time.time() - t0}
    except Exception as e:  # noqa: BLE001 - recorded
        return {"status": None, "body": f"{type(e).__name__}: {e}"[:200], "reply_s": time.time() - t0}


async def abort_at_deadline(session, row, rec, t0, pf, dc, step=ABORT_STEP_S):
    """Step 1's client abort: at the deadline minus one step, stop waiting and abort on both servers (no poll)."""
    at = t0 + row["arrival_s"] + row["slo"] - step
    await asyncio.sleep(max(0.0, at - time.time()))
    if rec["first_token_s"] is not None or dc.done():
        return
    rec["cabort"] = {"planned_s": at - t0, "sent_s": None, "sent_unix": None, "replies": None}
    pf.cancel()
    dc.cancel()
    sent = time.time()
    rec["cabort"].update(sent_s=sent - t0, sent_unix=sent)
    p, d = await asyncio.gather(post_abort(session, P[0], P[1], rec["abort_rid"], t0),
                                post_abort(session, D[0], D[1], rec["abort_rid"], t0))
    rec["cabort"]["replies"] = {"prefill": p, "decode": d}


async def one(session, row, body, t0, arm, legs, order_keys=False, abort_at=False, abort_step=ABORT_STEP_S):
    rec = {"rid": row["rid"], "klass": row["klass"], "slo": row["slo"], "tokens": row["tokens"],
           "served_tokens": row["served_tokens"], "output": row["output"], "arrival_s": row["arrival_s"],
           "sent_s": None, "first_token_s": None, "end_s": None, "http_status": None, "finish": None,
           "abort_status": None, "completion_tokens": 0, "error": None, "room": None, "prefill_status": None,
           "closed_at_end": False}
    await asyncio.sleep(max(0.0, t0 + row["arrival_s"] - time.time()))
    body = dict(body, bootstrap_host=P[0], bootstrap_port=P[2], bootstrap_room=random.getrandbits(62))
    if arm == "prio":
        body["priority"] = RANK[row["klass"]]
    if order_keys:
        body.update(order_fields(row, t0))
    if abort_at:
        rec.update(abort_rid=abort_rid(row, body["bootstrap_room"]), cabort=None)
        body["rid"] = rec["abort_rid"]
    rec["room"] = body["bootstrap_room"]
    rec["sent_s"] = time.time() - t0
    pf = asyncio.ensure_future(prefill_leg(session, body, rec))
    dc = asyncio.ensure_future(decode_leg(session, body, rec, t0))
    legs += [pf, dc]
    ab = asyncio.ensure_future(abort_at_deadline(session, row, rec, t0, pf, dc, abort_step)) if abort_at else None
    try:
        await dc
    except asyncio.CancelledError:
        pass
    if ab is not None:
        if rec["cabort"] is None:  # not fired: the request was decided first
            ab.cancel()
        await asyncio.gather(ab, return_exceptions=True)  # fired: wait for both servers' replies
    rec["end_s"] = time.time() - t0
    return rec


def alone_valid(rec) -> bool:
    """A serial attempt the client counts toward --alone N (e5c_calib.py rechecks it against the server log)."""
    return (rec["http_status"] == 200 and rec["prefill_status"] == 200 and rec["error"] is None
            and rec["finish"] != "abort" and rec["first_token_s"] is not None and not rec["closed_at_end"])


async def one_alone(session, row, body, t0, timeout_s):
    """One serial attempt: both legs at once, timed by the client (Unix seconds)."""
    rec = {"rid": row["rid"], "klass": row["klass"], "slo": row["slo"], "tokens": row["tokens"],
           "served_tokens": row["served_tokens"], "output": row["output"], "arrival_s": time.time() - t0,
           "sent_s": None, "first_token_s": None, "end_s": None, "http_status": None, "finish": None,
           "abort_status": None, "completion_tokens": 0, "error": None, "room": None, "prefill_status": None,
           "closed_at_end": False, "sent_unix": None, "prefill_done_unix": None, "decode_done_unix": None}
    body = dict(body, bootstrap_host=P[0], bootstrap_port=P[2], bootstrap_room=random.getrandbits(62))
    rec["room"] = body["bootstrap_room"]
    rec["sent_unix"] = time.time()
    rec["sent_s"] = rec["sent_unix"] - t0

    async def timed(coro, key):
        try:
            await coro
        finally:
            rec[key] = time.time()

    legs = [asyncio.ensure_future(timed(prefill_leg(session, body, rec), "prefill_done_unix")),
            asyncio.ensure_future(timed(decode_leg(session, body, rec, t0), "decode_done_unix"))]
    _, pending = await asyncio.wait(legs, timeout=timeout_s)
    for x in pending:
        x.cancel()
    await asyncio.gather(*legs, return_exceptions=True)
    if pending and rec["error"] is None:
        rec["error"] = f"alone timeout {timeout_s:g} s"
    rec["end_s"] = time.time() - t0
    return rec


async def replay_alone(args, rows):
    bodies = [R.build_body(r, args.seed) for r in rows]
    t0 = time.time() + 3.0
    recs, valid = [], 0
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), headers={"User-Agent": USER_AGENT},
                                     timeout=aiohttp.ClientTimeout(total=None)) as s:
        await asyncio.sleep(max(0.0, t0 - time.time()))
        for r, b in zip(rows, bodies, strict=True):
            if valid >= args.alone:
                break
            if recs:
                await asyncio.sleep(args.alone_idle_s)
            recs.append(await one_alone(s, r, b, t0, args.alone_timeout_s))
            valid += alone_valid(recs[-1])
    return t0, recs, 0


def close_after_s(rows, close_budgets=None):
    """Seconds after t0 at which the client closes every open leg: last arrival + max budget + GRACE_S (E5 to E9), or
    with --close-budgets K (E13 amendment A1, D498) last arrival + K x max budget."""
    last, max_b = max(r["arrival_s"] for r in rows), max(r["slo"] for r in rows)
    return last + (max_b + GRACE_S if close_budgets is None else close_budgets * max_b)


async def replay(args, rows):
    bodies = [R.build_body(r, args.seed) for r in rows]
    t0 = time.time() + 3.0
    end_at = t0 + close_after_s(rows, getattr(args, "close_budgets", None))
    legs = []
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, headers={"User-Agent": USER_AGENT},
                                     timeout=aiohttp.ClientTimeout(total=None)) as s:
        extra = ({"abort_at": True, "abort_step": args.abort_step_s} if getattr(args, "abort_at_deadline", False)
                 else {})
        tasks = [asyncio.ensure_future(one(s, r, b, t0, args.arm, legs, args.order_keys, **extra))
                 for r, b in zip(rows, bodies, strict=True)]
        await asyncio.sleep(max(0.0, end_at - time.time()))
        open_legs = [x for x in legs if not x.done()]
        for x in open_legs:
            x.cancel()
        recs = await asyncio.gather(*tasks)
        await asyncio.gather(*legs, return_exceptions=True)
    return t0, recs, len(open_legs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slice", type=Path, required=True)
    ap.add_argument("--arm", required=True, choices=["ref", "fifo", "prio"])
    ap.add_argument("--seed", type=int, default=0, help="seed of the random prompt ids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--order-keys", action="store_true", help="E5: send deadline and class rank in every arm")
    ap.add_argument("--transfer-order", choices=TRANSFER_ORDERS, default=None,
                    help="E5: the servers' SGLANG_TRANSFER_ORDER, recorded and checked against --order-keys")
    ap.add_argument("--alone", type=int, default=None, help="E5c calibration: serial attempts until N are valid")
    ap.add_argument("--alone-idle-s", type=float, default=5.0)
    ap.add_argument("--alone-timeout-s", type=float, default=120.0)
    ap.add_argument("--abort-at-deadline", action="store_true",
                    help="step 1, fifo_cabort: POST /abort_request at arrival + slo - one decode step (off by default)")
    ap.add_argument("--abort-step-s", type=float, default=ABORT_STEP_S,
                    help="--abort-at-deadline's decode step (step 1: calibration's measured step, D388 S7)")
    ap.add_argument("--close-budgets", type=float, default=None, metavar="K",
                    help="E13 only (amendment A1, D498): close open legs at last arrival + K x max budget instead of "
                         "last arrival + max budget + GRACE_S (E13 passes 4)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    check_order_keys(args.transfer_order, args.order_keys, ap.error)
    if args.close_budgets is not None and not (math.isfinite(args.close_budgets) and args.close_budgets > 0):
        ap.error("--close-budgets must be a finite number > 0")
    if args.close_budgets is not None and args.alone is not None:
        ap.error("--close-budgets is for the open-loop replay, not --alone")
    if args.abort_at_deadline and args.alone is not None:
        ap.error("--abort-at-deadline is for the open-loop replay, not --alone")
    if not (args.abort_step_s >= 0 and math.isfinite(args.abort_step_s)):
        ap.error("--abort-step-s must be a finite number >= 0")
    if args.alone is not None and (args.alone < 1 or args.order_keys or args.arm != "fifo"):
        ap.error("--alone needs N >= 1, --arm fifo and no --order-keys (the calibration runs fifo, D252)")
    rows = [json.loads(x) for x in args.slice.read_text().splitlines() if x.strip()][: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    t0, recs, closed = asyncio.run(replay_alone(args, rows) if args.alone is not None else replay(args, rows))
    with open(args.out / "requests.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    meta_path = Path(str(args.slice) + ".meta.json")
    run = {"arm": args.arm, "order_keys": args.order_keys, "transfer_order": args.transfer_order,
           "front": "direct legs (replay_direct.py)",
           "seed": args.seed, "t0_unix": t0,
           "n": len(recs), "user_agent": USER_AGENT, "host": platform.node(), "slice": str(args.slice),
           "slice_sha256": hashlib.sha256(args.slice.read_bytes()).hexdigest(),
           "slice_meta": json.loads(meta_path.read_text()) if meta_path.exists() else None, "limit": args.limit,
           "legs_closed_at_end": closed, "grace_s": GRACE_S,
           "max_send_lag_s": max((r["sent_s"] - r["arrival_s"] for r in recs), default=0.0),
           "wall_s": max((r["end_s"] for r in recs), default=0.0)}
    if args.close_budgets is not None:  # E13 only: other runs' run.json is unchanged
        run["close_budgets"] = args.close_budgets
        run["close_after_s"] = close_after_s(rows, args.close_budgets)
    if args.alone is not None:  # the E5c calibration only: other runs' run.json is unchanged
        run["alone"] = {"valid_target": args.alone, "idle_s": args.alone_idle_s, "timeout_s": args.alone_timeout_s,
                        "valid": sum(map(alone_valid, recs))}
    if args.abort_at_deadline:  # step 1's fifo_cabort only: other runs' run.json is unchanged
        run["abort_at_deadline"] = {"step_s": args.abort_step_s, "timeout_s": ABORT_TIMEOUT_S,
                                    "fired": sum(r["cabort"] is not None for r in recs)}
    (args.out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: run[k] for k in ("arm", "n", "max_send_lag_s", "wall_s", "legs_closed_at_end")}))


if __name__ == "__main__":
    main()
