#!/usr/bin/env python3
"""E0 calibration client (docs/DESIGN_ENGINE_SHED.md section 3, steps 4 to 7): stock engine, direct legs.

Servers from launch.sh: prefill p0 (HTTP 31000, bootstrap 32000), decode d0 (HTTP 31100), both with
--enable-request-time-stats-logging. Every request goes to both legs at once with the same body and bootstrap fields
(twin.py's front). All times are wall clock (time.time()), the clock of the engine's stamps.

Sources of each quantity (stock SGLang 1b38828, read in observability/req_time_stats.py and disaggregation/):
- prefill forward start and end: the prefill leg's meta_info forward_entry_time (first chunk enters a forward) and
  prefill_finished_time (the last chunk's forward result is processed); T(n) = end - start;
- decode grant, KV landed: d0's ReqTimeStats line (entry_time + bootstrap + alloc_wait; + transfer_duration);
- prefill bootstrap done (the decode's preallocation reached the prefill): p0's line entry_time + bootstrap_duration;
- transfer first byte to done: p0's line transfer_total / transfer_speed (first KV chunk sent to transfer done);
- first client token: the first streamed chunk of the decode leg.
The ReqTimeStats lines are joined afterwards by calib_analyze.py; this client writes the client side only.

modes (one JSON file each):
  tn     isolated prefills: n in N_LIST, REPEATS repeats in a seeded random order, 2 warm-ups discarded, one request
         at a time, max_new_tokens 1. Feeds steps 4 (T(n)), 6 (transfer) and 7(a) (first-token gap).
  step   decode step at batch B in {1, 4, 16, 64}: B requests of 256 prompt tokens and 512 output tokens sent together;
         with --during-prefill, a 16,384-token request is sent once all B have their first token.
  order  steps 7(c) and 7(d): two holders (6,000 prompt, 2,000 output), then after 3 s a long L (16,384 prompt,
         priority 500), then A (2,000 prompt, priority 900) and B (2,000 prompt, priority 100), 50 ms apart. Run
         against a decode pool capped (POOL) so L cannot be preallocated while the holders run.
  porder step 7(c) on the prefill leg: a 30,720-token blocker (priority 0), then A (6,000 prompt, priority 900) and
         B (6,000 prompt, priority 100) 0.30 and 0.35 s later, decode uncapped. One chunk (8,192 tokens) after the
         blocker holds B and part of A under priority order, A and part of B under FCFS: who finishes first tells.

usage: python calib.py tn|step|order|porder|pair OUT.json [--seed S] [--during-prefill] [--priority] [--n-list N ...]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import sys
import time

import aiohttp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

P = ("127.0.0.1", 31000, 32000)
D = ("127.0.0.1", 31100)
UA = {"User-Agent": "himyslos-gate0-twin/1"}
TOKEN_LO, TOKEN_HI = 1000, 100000  # replay.py's range: below Qwen2.5's special tokens
N_LIST = [256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 30720]
REPEATS = 5
WARMUPS = 2
STEP_BATCHES = [1, 4, 16, 64]


def ids(rng, n):
    return [rng.randrange(TOKEN_LO, TOKEN_HI) for _ in range(n)]


async def leg(session, url, body, rec, key):
    """Stream one leg; keep every chunk's arrival time and the last meta_info."""
    times, meta = [], None
    try:
        async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=900)) as r:
            async for line in r.content:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                times.append(time.time())
                try:
                    meta = json.loads(line[5:]).get("meta_info", meta)
                except json.JSONDecodeError:
                    pass
            rec[key] = {"status": r.status, "chunk_walls": times, "meta": meta, "end": time.time()}
    except Exception as e:  # noqa: BLE001 - recorded, never a crash of the run
        rec[key] = {"status": f"error {type(e).__name__}: {e}"[:200], "chunk_walls": times, "meta": meta,
                    "end": time.time()}


async def one(session, name, prompt, max_new, priority=None, at=None):
    """Send one request on both legs (at wall time `at` if given); return its record."""
    if at is not None:
        await asyncio.sleep(max(0.0, at - time.time()))
    room = random.getrandbits(62)
    body = {"input_ids": prompt, "stream": True, "bootstrap_host": P[0], "bootstrap_port": P[2],
            "bootstrap_room": room,
            "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0, "ignore_eos": True}}
    if priority is not None:
        body["priority"] = priority
    rec = {"name": name, "n": len(prompt), "max_new": max_new, "priority": priority, "room": room,
           "send_wall": time.time()}
    await asyncio.gather(leg(session, f"http://{P[0]}:{P[1]}/generate", body, rec, "prefill"),
                         leg(session, f"http://{D[0]}:{D[1]}/generate", body, rec, "decode"))
    return rec


async def mode_tn(s, a, out):
    rng = random.Random(a.seed)
    plan = [("warm", 2048)] * WARMUPS
    for r in range(REPEATS):
        order = list(a.n_list or N_LIST)
        rng.shuffle(order)
        plan += [(f"r{r}", n) for n in order]
    for tag, n in plan:
        rec = await one(s, tag, ids(rng, n), 1)
        out["requests"].append(rec)
        print(tag, n, rec["prefill"]["status"], rec["decode"]["status"], flush=True)
        await asyncio.sleep(0.5)


async def mode_step(s, a, out):
    rng = random.Random(a.seed)
    for b in STEP_BATCHES:
        tasks = [asyncio.ensure_future(one(s, f"b{b}_{k}", ids(rng, 256), 512)) for k in range(b)]
        if a.during_prefill:
            # wait until every decode stream has its first token, then one 16,384-token prefill
            tasks.append(asyncio.ensure_future(one(s, f"b{b}_prefill16k", ids(rng, 16384), 1, at=time.time() + 3.0)))
        recs = await asyncio.gather(*tasks)
        out["requests"] += recs
        out.setdefault("batches", []).append({"batch": b, "during_prefill": a.during_prefill,
                                              "names": [r["name"] for r in recs]})
        print("batch", b, "done", flush=True)
        await asyncio.sleep(2.0)


async def mode_order(s, a, out):
    rng = random.Random(a.seed)
    t = time.time() + 0.5
    pr = (lambda v: v) if a.priority else (lambda v: None)
    tasks = [one(s, "H1", ids(rng, 6000), 2000, pr(0), t), one(s, "H2", ids(rng, 6000), 2000, pr(0), t),
             one(s, "L", ids(rng, 16384), 1, pr(500), t + 3.0),
             one(s, "A", ids(rng, 2000), 16, pr(900), t + 3.05),
             one(s, "B", ids(rng, 2000), 16, pr(100), t + 3.10)]
    out["requests"] = list(await asyncio.gather(*tasks))


async def mode_porder(s, a, out):
    rng = random.Random(a.seed)
    t = time.time() + 0.5
    pr = (lambda v: v) if a.priority else (lambda v: None)
    tasks = [one(s, "X", ids(rng, 30720), 1, pr(0), t), one(s, "A", ids(rng, 6000), 1, pr(900), t + 0.30),
             one(s, "B", ids(rng, 6000), 1, pr(100), t + 0.35)]
    out["requests"] = list(await asyncio.gather(*tasks))


async def mode_pair(s, a, out):
    """Diagnosis (D161): X of n1 tokens, then Y of n2 tokens `offset` s later, max_new_tokens 16 each; REPEATS times,
    3 s apart after both finish, plus each alone first (repeat tag 'solo')."""
    n1, n2, off = a.pair
    n1, n2 = int(n1), int(n2)
    rng = random.Random(a.seed)
    out["requests"].append(await one(s, "soloX", ids(rng, n1), 16))
    await asyncio.sleep(2.0)
    out["requests"].append(await one(s, "soloY", ids(rng, n2), 16))
    await asyncio.sleep(2.0)
    for r in range(REPEATS):
        t = time.time() + 0.2
        out["requests"] += list(await asyncio.gather(one(s, f"r{r}X", ids(rng, n1), 16, at=t),
                                                     one(s, f"r{r}Y", ids(rng, n2), 16, at=t + off)))
        await asyncio.sleep(3.0)


async def main(a):
    out = {"mode": a.mode, "seed": a.seed, "during_prefill": a.during_prefill, "priority": a.priority,
           "start_wall": time.time(), "n_list": a.n_list or N_LIST, "repeats": REPEATS, "warmups": WARMUPS,
           "step_batches": STEP_BATCHES, "argv": sys.argv, "requests": []}
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(headers=UA, connector=conn) as s:
        await {"tn": mode_tn, "step": mode_step, "order": mode_order, "porder": mode_porder,
                "pair": mode_pair}[a.mode](s, a, out)
    out["end_wall"] = time.time()
    pathlib.Path(a.out).write_text(json.dumps(out))
    print("written", a.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tn", "step", "order", "porder", "pair"])
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--during-prefill", action="store_true")
    ap.add_argument("--priority", action="store_true", help="order mode: send the priority field")
    ap.add_argument("--pair", type=float, nargs=3, metavar=("N1", "N2", "OFFSET_S"), help="pair mode")
    ap.add_argument("--n-list", type=int, nargs="+", help="tn mode: prompt lengths in place of N_LIST")
    asyncio.run(main(ap.parse_args()))
