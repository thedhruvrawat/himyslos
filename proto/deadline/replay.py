"""Open-loop replay of a make_slice.py slice against the gateway, with one log row per request (GPU node side).

Each request is sent at t0 + arrival_s, whether or not earlier requests have finished (open loop). It goes to the
gateway's /generate as streaming token ids (random ids, seeded per request, so no prefix is shared and every arm
sends the same bytes), with max_new_tokens = the trace's output length and ignore_eos. The headers depend on the
arm (--deadline, --priority):
- x-override-deadline: t0 + arrival_s + slo, absolute Unix seconds (patch 0001 reads it);
- x-override-priority: round((arrival_s + slo) * 1000), the deadline in ms after t0, for engines started with
  --enable-priority-scheduling --schedule-low-priority-values-first, so the stock priority sort is EDF order.
Both engines need SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1, and the gateway forwards both headers (0002, 0004).

TTFT is the first streamed chunk that carries a token, measured from the planned arrival t0 + arrival_s (not from
the send), so client lag counts against the arm; the log keeps both and run.json reports the worst send lag.
Times in requests.jsonl are seconds after t0. Every HTTP request carries User-Agent himyslos-deadline-replay/1.

usage: python replay.py --slice slice.jsonl --url http://127.0.0.1:30000 --arm patch_early --deadline --out DIR
"""

import argparse
import asyncio
import hashlib
import json
import platform
import random
import time
from pathlib import Path

USER_AGENT = "himyslos-deadline-replay/1"
DEADLINE_HEADER = "x-override-deadline"
PRIORITY_HEADER = "x-override-priority"
# Token ids are drawn from this range: below Qwen2.5's special tokens (151643 and up) and above byte-level pieces.
TOKEN_LO, TOKEN_HI = 1000, 100000


def prompt_ids(rid, n, seed):
    rng = random.Random(f"{seed}:{rid}")
    return [rng.randrange(TOKEN_LO, TOKEN_HI) for _ in range(n)]


def build_body(row, seed):
    return {
        "input_ids": prompt_ids(row["rid"], row["served_tokens"], seed),
        "sampling_params": {"max_new_tokens": row["output"], "ignore_eos": True, "temperature": 0.0},
        "stream": True,
    }


def build_headers(row, t0, *, deadline, priority):
    """The headers of one slice row; t0 is the replay epoch in Unix seconds."""
    headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json", "x-request-id": f"dl-{row['rid']}"}
    if deadline:
        headers[DEADLINE_HEADER] = repr(t0 + row["arrival_s"] + row["slo"])
    if priority:
        headers[PRIORITY_HEADER] = str(round((row["arrival_s"] + row["slo"]) * 1000))
    return headers


def parse_event(line):
    """The JSON object of one SSE line, or None for blank lines, comments and the [DONE] sentinel."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[len("data:"):].strip()
    if not data or data == "[DONE]":
        return None
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return {"error": {"message": f"unparsed event: {data[:200]}"}}


def fold_event(rec, ev, now_rel):
    """Update one request's record with one parsed event at time now_rel (seconds after t0)."""
    if "error" in ev:
        err = ev["error"]
        rec["error"] = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        if isinstance(err, dict) and err.get("code") is not None:
            rec["abort_status"] = err.get("code")
        return
    meta = ev.get("meta_info", {})
    fr = meta.get("finish_reason")
    if isinstance(fr, dict) and fr.get("type") == "abort":
        rec["abort_status"] = fr.get("status_code")
        rec["error"] = fr.get("message")
        rec["finish"] = "abort"
        return
    if rec["first_token_s"] is None and (meta.get("completion_tokens") or 0) >= 1:
        rec["first_token_s"] = now_rel
    rec["completion_tokens"] = meta.get("completion_tokens", rec["completion_tokens"])
    if isinstance(fr, dict):
        rec["finish"] = fr.get("type")


async def one(session, url, row, body, t0, args, out):
    rec = {"rid": row["rid"], "klass": row["klass"], "slo": row["slo"], "tokens": row["tokens"],
           "served_tokens": row["served_tokens"], "output": row["output"], "arrival_s": row["arrival_s"],
           "sent_s": None, "first_token_s": None, "end_s": None, "http_status": None, "finish": None,
           "abort_status": None, "completion_tokens": 0, "error": None}
    headers = build_headers(row, t0, deadline=args.deadline, priority=args.priority)
    await asyncio.sleep(max(0.0, t0 + row["arrival_s"] - time.time()))
    rec["sent_s"] = time.time() - t0
    try:
        async with session.post(url + "/generate", json=body, headers=headers) as resp:
            rec["http_status"] = resp.status
            if resp.status != 200:
                rec["error"] = (await resp.text())[:500]
            else:
                async for raw in resp.content:
                    ev = parse_event(raw.decode("utf-8", "replace"))
                    if ev is not None:
                        fold_event(rec, ev, time.time() - t0)
    except Exception as e:  # a transport failure is a logged miss, never a crash of the replay
        rec["error"] = f"{type(e).__name__}: {e}"[:500]
    rec["end_s"] = time.time() - t0
    out.write(json.dumps(rec) + "\n")
    out.flush()
    return rec


async def replay(args, rows):
    import aiohttp  # an SGLang dependency, so present in the node's venv; the laptop tests never import it

    bodies = [build_body(r, args.seed) for r in rows]  # before t0, so drawing the ids never delays a send
    t0 = time.time() + args.lead_s
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    conn = aiohttp.TCPConnector(limit=0)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "requests.jsonl", "w") as out:
        async with aiohttp.ClientSession(timeout=timeout, connector=conn, headers={"User-Agent": USER_AGENT}) as s:
            recs = await asyncio.gather(*(one(s, args.url, r, b, t0, args, out)
                                          for r, b in zip(rows, bodies, strict=True)))
    return t0, recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slice", type=Path, required=True)
    ap.add_argument("--url", required=True, help="gateway base URL")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--deadline", action="store_true", help="send x-override-deadline")
    ap.add_argument("--priority", action="store_true", help="send x-override-priority (deadline in ms after t0)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random prompt ids")
    ap.add_argument("--lead-s", type=float, default=3.0, help="t0 is this far after start-up")
    ap.add_argument("--timeout-s", type=float, default=900.0, help="per-request client timeout")
    ap.add_argument("--limit", type=int, default=None, help="send only the first N rows (smoke)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in args.slice.read_text().splitlines() if line.strip()][: args.limit]
    t0, recs = asyncio.run(replay(args, rows))
    meta_path = Path(str(args.slice) + ".meta.json")
    run = {
        "arm": args.arm, "url": args.url, "deadline_header": args.deadline, "priority_header": args.priority,
        "seed": args.seed, "t0_unix": t0, "n": len(recs), "user_agent": USER_AGENT, "host": platform.node(),
        "slice": str(args.slice), "slice_sha256": hashlib.sha256(args.slice.read_bytes()).hexdigest(),
        "slice_meta": json.loads(meta_path.read_text()) if meta_path.exists() else None, "limit": args.limit,
        "max_send_lag_s": max((r["sent_s"] - r["arrival_s"] for r in recs), default=0.0),
        "wall_s": max((r["end_s"] for r in recs), default=0.0),
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: run[k] for k in ("arm", "n", "max_send_lag_s", "wall_s")}))


if __name__ == "__main__":
    main()
