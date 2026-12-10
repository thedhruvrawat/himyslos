"""Cut a time-scaled slice of a normalized trace into the JSONL that replay.py sends (laptop side, seconds).

The requests come from kvsim.workload.from_frame, the function every kvsim screen uses, so the SLO class, the tick
jitter and the time scaling match the simulator exactly (D93: the kvsim twin and the engine arm see one workload).
`compress` is kvsim's: arrival times are divided by it, so compress < 1 slows the trace down.

Prompts longer than --max-prompt are clipped to it (a logged deviation, D93 item 7, the same for every arm). The
class and budget follow the original prompt length, so a clipped request keeps the SLO of the request it stands
for; the meta file counts the clipped requests.

E13 subset M (docs/explore/E13_PLAN.md v0.5 section 8; seed ruled in D496): --redraw-window K replaces each
request's length-based class (and so its budget and rank) by a draw from {short, long, very_long} with the whole
trace's length-based class shares, numpy.random.default_rng(42 + K) for window e_K, one draw per request in slice
order; prompts, arrivals and outputs are unchanged. Each row keeps its length-based class as `klass_len`; the meta
file records the window, the seed, the shares and both class counts. Without the flag the output is unchanged.

E14 (docs/explore/E14_PLAN.md section 3): --class-cuts LONG,VERY_LONG replaces the frozen tiers' minimum prompt lengths
(8,192 and 32,768) by trace-specific cut-points; the names and budgets (2, 6 and 10 s) stay, and a request is in the
largest class whose cut it meets (tokens >= cut). The meta file records the classes used. Without the flag the output
is unchanged.

usage: uv run python proto/deadline/make_slice.py --start-s 1800 --wall-s 600 --compress 0.1 --seed 3 \
           --max-prompt 31000 --out /path/slice.jsonl [--redraw-window 42] [--class-cuts 1314,4090]
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The frozen tiers (configs/handoffU_mooncake_toolagent.yaml slo_classes): (name, budget s, min prompt tokens).
CLASSES = [("short", 2.0, 0), ("long", 6.0, 8192), ("very_long", 10.0, 32768)]


def classes_from_cuts(cuts):
    """The frozen tiers with LONG and VERY_LONG minimum prompt lengths replaced; None keeps CLASSES (E14)."""
    if cuts is None:
        return CLASSES
    lo, hi = cuts
    if not (isinstance(lo, int) and isinstance(hi, int) and 0 < lo < hi):
        raise ValueError(f"class cuts must be ints with 0 < LONG < VERY_LONG, got {cuts!r}")
    return [(CLASSES[0][0], CLASSES[0][1], 0), (CLASSES[1][0], CLASSES[1][1], lo), (CLASSES[2][0], CLASSES[2][1], hi)]


def parse_cuts(text):
    try:
        lo, hi = (int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--class-cuts wants LONG,VERY_LONG as two ints, got {text!r}") from None
    try:
        classes_from_cuts((lo, hi))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return (lo, hi)


def slice_requests(df, start_s, wall_s, compress, seed, max_prompt, classes=CLASSES):
    """Rows for replay.py: the from_frame requests of trace time [start_s, start_s + wall_s * compress)."""
    sys.path.insert(0, str(ROOT / "sim"))
    from kvsim.workload import from_frame

    if not (wall_s > 0 and compress > 0 and max_prompt >= 1):
        raise ValueError("wall_s and compress must be positive and max_prompt at least 1")
    reqs = from_frame(df, 1.0, classes, start_s=start_s, end_s=start_s + wall_s * compress, compress=compress,
                      seed=seed)
    return [
        {"rid": r.rid, "arrival_s": r.arrival, "tokens": r.tokens, "served_tokens": min(r.tokens, max_prompt),
         "output": max(r.output, 1), "klass": r.klass, "slo": r.slo}
        for r in reqs
    ]


def class_shares(df, classes=CLASSES):
    """The whole trace's length-based class shares, in classes order (kvsim's rule: the largest min_tokens met)."""
    import numpy as np

    tokens = df["input_tokens"].to_numpy(dtype=np.int64)
    cls = np.zeros(len(tokens), dtype=np.int64)
    for i, c in enumerate(classes):  # classes are in ascending min_tokens
        cls[tokens >= c[2]] = i
    return [float((cls == i).mean()) for i in range(len(classes))]


REDRAW_BASE_SEED = 42  # D496: subset M's seed is 42 + the window index k of e_k


def redraw_seed(window):
    if not (isinstance(window, int) and window >= 0):
        raise ValueError(f"the window index must be an int >= 0, got {window!r}")
    return REDRAW_BASE_SEED + window


def redraw_classes(rows, shares, seed):
    """Subset M: each row's class drawn from the shares with default_rng(seed), in row order; budget follows class."""
    import numpy as np

    idx = np.random.default_rng(seed).choice(len(CLASSES), size=len(rows), p=shares)
    return [dict(r, klass_len=r["klass"], klass=CLASSES[i][0], slo=CLASSES[i][1])
            for r, i in zip(rows, idx, strict=True)]


def meta_for(rows, args, trace_path, classes=CLASSES):
    clipped = sum(r["served_tokens"] < r["tokens"] for r in rows)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "proto/deadline", "sim/kvsim"],
                           capture_output=True, text=True).stdout
    return {
        "trace": args.trace, "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "start_s": args.start_s, "wall_s": args.wall_s, "compress": args.compress, "seed": args.seed,
        "max_prompt": args.max_prompt, "classes": classes, "n": len(rows), "clipped": clipped,
        "offered_rps": len(rows) / args.wall_s,
        "per_class": {c[0]: sum(r["klass"] == c[0] for r in rows) for c in classes},
        "commit": commit.strip(), "dirty": bool(dirty.strip()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", default="mooncake_toolagent")
    ap.add_argument("--start-s", type=float, required=True, help="trace time where the slice starts")
    ap.add_argument("--wall-s", type=float, required=True, help="replay duration in wall seconds")
    ap.add_argument("--compress", type=float, required=True, help="kvsim compress: arrivals divided by it")
    ap.add_argument("--seed", type=int, required=True, help="tick-jitter seed (kvsim jitter_seeds)")
    ap.add_argument("--max-prompt", type=int, required=True, help="clip prompts to this many tokens")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--redraw-window", type=int, default=None, metavar="K",
                    help="E13 subset M, window e_K: draw each class from the trace's shares with default_rng(42 + K)")
    ap.add_argument("--class-cuts", type=parse_cuts, default=None, metavar="LONG,VERY_LONG",
                    help="E14: minimum prompt tokens of long and very_long (budgets unchanged)")
    args = ap.parse_args(argv)
    if args.class_cuts is not None and args.redraw_window is not None:
        ap.error("--class-cuts and --redraw-window are not combined (no plan uses both)")
    classes = classes_from_cuts(args.class_cuts)
    sys.path.insert(0, str(ROOT / "sim"))
    from kvsim.workload import _prepare

    df, _ = _prepare().read_processed(args.trace)
    rows = slice_requests(df, args.start_s, args.wall_s, args.compress, args.seed, args.max_prompt, classes)
    redraw = None
    if args.redraw_window is not None:
        shares, seed = class_shares(df), redraw_seed(args.redraw_window)
        redraw = {"window": args.redraw_window, "seed": seed, "shares": shares,
                  "per_class_len": {c[0]: sum(r["klass"] == c[0] for r in rows) for c in CLASSES}}
        rows = redraw_classes(rows, shares, seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = meta_for(rows, args, ROOT / "traces" / "processed" / f"{args.trace}.parquet", classes)
    if args.class_cuts is not None:
        meta["class_cuts"] = list(args.class_cuts)
    if redraw is not None:
        meta["redraw_classes"] = redraw
    Path(str(args.out) + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("n", "clipped", "offered_rps", "per_class")}))


if __name__ == "__main__":
    main()
