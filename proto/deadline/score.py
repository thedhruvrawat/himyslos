"""Score replay.py runs: SLO attainment per class, drops, and goodput at 1% lost (laptop side, seconds).

A request meets its SLO when its first token came within slo seconds of its planned arrival and it was not aborted.
Each run directory holds requests.jsonl and run.json. Two shares are reported per run:
- miss: requests that missed their SLO, over all requests of the run;
- lost: with --ref, the requests the reference run met and this run missed (paired by rid), over all requests. The
  reference is the same slice under stock FIFO with an uncapped decode pool, so lost is the harm that decode
  admission adds (the engine counterpart of kvsim's lost). Without --ref, lost is not reported.
Goodput at a target (default 1%) over runs of one arm at several loads: the largest offered load whose share is at
or below the target with every lower load also passing, and the linear crossing between that load and the next one.
A drop is an abort whose message names deadline_exceeded or whose status is 410; 502 at the client is counted apart
(the gateway's answer when the prefill leg fails after the decode aborts the room).

usage: python score.py RUN_DIR [RUN_DIR ...] [--ref REF_DIR] [--target 0.01] [--json OUT]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def load(run_dir):
    run_dir = Path(run_dir)
    recs = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text().splitlines() if line.strip()]
    return json.loads((run_dir / "run.json").read_text()), recs


def ttft(rec):
    return math.inf if rec["first_token_s"] is None else rec["first_token_s"] - rec["arrival_s"]


def met(rec):
    return rec["finish"] != "abort" and rec["error"] is None and ttft(rec) <= rec["slo"]


def dropped(rec):
    return rec["abort_status"] == 410 or "deadline_exceeded" in (rec["error"] or "")


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return math.nan
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


def score_run(recs, ref=None, wall_s=None):
    """Summary of one run; ref is the reference run's records (pairs by rid) or None."""
    n = len(recs)
    if n == 0:
        raise ValueError("a run without requests")
    by = defaultdict(list)
    for r in recs:
        by[r["klass"]].append(r)
    out = {
        "n": n, "met": sum(map(met, recs)), "miss_share": 1 - sum(map(met, recs)) / n,
        "drops": sum(map(dropped, recs)), "http_502": sum(r["http_status"] == 502 for r in recs),
        "other_errors": sum(r["error"] is not None and not dropped(r) for r in recs),
        "per_class": {k: {"n": len(v), "attainment": sum(map(met, v)) / len(v), "drops": sum(map(dropped, v)),
                          "ttft_p50": quantile([ttft(r) for r in v], 0.5),
                          "ttft_p99": quantile([ttft(r) for r in v], 0.99)} for k, v in sorted(by.items())},
    }
    out["attainment"] = out["met"] / n
    # Time per output token after the first, for setting DECODE_STEP_S from the smoke.
    out["tpot_p50"] = quantile([(r["end_s"] - r["first_token_s"]) / (r["completion_tokens"] - 1) for r in recs
                                if r["first_token_s"] is not None and r.get("completion_tokens", 0) > 1], 0.5)
    if wall_s:
        out["met_per_s"] = out["met"] / wall_s
    if ref is not None:
        ref_met = {r["rid"]: met(r) for r in ref}
        if set(ref_met) != {r["rid"] for r in recs}:
            raise ValueError("the reference run has other requests; lost needs the same slice")
        out["lost_share"] = sum(ref_met[r["rid"]] and not met(r) for r in recs) / n
        out["ref_attainment"] = sum(ref_met.values()) / n
    return out


def goodput(points, target):
    """points: (offered load, share) pairs of one arm. Returns (largest passing grid load, linear crossing)."""
    pts = sorted(points)
    best, cross = None, None
    for i, (load, share) in enumerate(pts):
        if share > target:
            if best is not None:
                lo, s_lo = pts[i - 1]
                cross = lo + (target - s_lo) * (load - lo) / (share - s_lo)
            break
        best = load
    else:
        cross = best  # never failed on the grid: the crossing lies above it
    return best, cross


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--ref", type=Path, action="append", default=[],
                    help="reference run dirs; each run pairs with the one on the same slice")
    ap.add_argument("--target", type=float, default=0.01)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    refs = {}
    for d in args.ref:
        meta, recs = load(d)
        refs[meta["slice_sha256"]] = recs
    rows, curves = [], defaultdict(list)
    for d in args.runs:
        meta, recs = load(d)
        sm = meta.get("slice_meta") or {}
        s = score_run(recs, refs.get(meta["slice_sha256"]), sm.get("wall_s"))
        load_rps = sm.get("offered_rps")
        rows.append({"run": str(d), "arm": meta["arm"], "offered_rps": load_rps, **s})
        share = s.get("lost_share", s["miss_share"])  # lost when the slice has a reference run, else miss
        if load_rps is not None and meta.get("limit") is None:
            curves[meta["arm"]].append((load_rps, share))
        print(f"{meta['arm']:28s} rps={load_rps} n={s['n']} att={s['attainment']:.4f} "
              f"miss={s['miss_share']:.4f} lost={s.get('lost_share', float('nan')):.4f} drops={s['drops']} "
              f"502={s['http_502']} other={s['other_errors']} tpot_p50={s['tpot_p50']:.4f}")
    good = {arm: dict(zip(("grid", "crossing"), goodput(p, args.target), strict=True)) for arm, p in curves.items()}
    for arm, g in sorted(good.items()):
        print(f"goodput@{args.target:g} {arm:28s} grid={g['grid']} crossing={g['crossing']}")
    if args.json:
        args.json.write_text(json.dumps({"runs": rows, "goodput": good, "target": args.target}, indent=1) + "\n")


if __name__ == "__main__":
    main()
