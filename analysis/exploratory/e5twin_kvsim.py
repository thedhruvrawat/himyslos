#!/usr/bin/env python3
"""EXPLORATORY (simulation, not scored): kvsim configured as the E5 v3 SGLang testbed.

usage: python -I analysis/exploratory/e5twin_kvsim.py configs/explore/e5twin_kvsim.yaml [--workers N] [--no-goodput]

Reads the E5 v3 request slices, schedules them on one prefill instance with the testbed's prefill fit, and runs every
(variant, window, arm) through kvsim.run.simulate on one send link. It calls kvsim's public functions only; sim/ is
not changed. Writes results/<experiment>/<run_id>/: config.yaml, run.json, cells.csv (one row per variant, window,
arm) and, if enabled, goodput.csv.
"""
import argparse
import copy
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import platform
import re
import shutil
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))

from kvsim.compute import PrefillModel, Request, schedule  # noqa: E402
from kvsim.experiment import goodput  # noqa: E402
from kvsim.policies import Scheme  # noqa: E402
from kvsim.run import simulate  # noqa: E402
from kvsim.topology import single_link  # noqa: E402

GB = 1e9  # bytes


def load_slice(cfg, w):
    p = ROOT / cfg["slices_dir"] / f"c{cfg['compress']}_w{w}.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return rows, hashlib.sha256(p.read_bytes()).hexdigest()


def requests_of(cfg, rows, scale=1.0):
    """Requests at the slice's arrivals times `scale` (1 = compress 0.1); prompt = served_tokens (clipped)."""
    kv = cfg["kv_bytes_per_token"]
    return [Request(i, r["arrival_s"] * scale, int(r["served_tokens"]), r["klass"], float(r["slo"]),
                    8.0 * r["served_tokens"] * kv) for i, r in enumerate(rows)]


def merged(cfg, variant):
    """Base config with one variant's overrides."""
    c = copy.deepcopy(cfg)
    v = cfg["variants"].get(variant, {}) if variant != "base" else {}
    for arm, over in v.get("arms", {}).items():
        c["arms"][arm].update(over)
    if "contention" in v:
        c["contention"] = v["contention"]
    return c


def topology_of(c, reqs):
    if "contention" not in c:
        return single_link(c["link_GBps"] * GB * 8)
    busy, idle = c["contention"]["busy_GBps"] * GB * 8, c["contention"]["idle_GBps"] * GB * 8
    ev = []
    for r in sorted(reqs, key=lambda r: r.prefill_start):  # one instance: forwards never overlap
        ev += [(r.prefill_start, 0, busy), (r.prefill_end, 0, idle)]
    return dataclasses.replace(single_link(idle), capacity_events=ev)


def scheme_of(c, arm):
    kw = dict(c["arms"][arm])
    if "rate_GBps" in kw:
        kw["rate_bps"] = kw.pop("rate_GBps") * GB * 8
    return Scheme(decode_step=c["decode_step_s"], **kw)


def run_cell(c, rows, arm, scale=1.0):
    reqs = requests_of(c, rows, scale)
    schedule(reqs, c["prefill_instances"], PrefillModel(**c["prefill"]))
    topo = topology_of(c, reqs)
    recs, eng = simulate(reqs, topo, scheme_of(c, arm), units=c["units"], mode=c["mode"],
                         sample_s=c["sample_s"], decode_step=c["decode_step_s"])
    return reqs, topo, recs, eng


def summarize(c, rows, arm):
    reqs, topo, recs, eng = run_cell(c, rows, arm)
    warm = c["warmup_trace_s"] / c["compress"]
    sc = [r for r in recs if r["arrival"] >= warm]
    carried = sum(v[0] for v in eng.carried.values())  # bits on the link
    busy_s = sum(1 for v in eng.carried.values() if v[0] > 0) * c["sample_s"]  # bins with any send
    span = max(r["arrival"] for r in recs)
    if topo.capacity_events:  # capacity integral over [0, span]
        cap_int, t, cur = 0.0, 0.0, topo.capacity[0]
        for te, _, ce in sorted(topo.capacity_events, key=lambda e: e[0]):
            te = min(te, span)
            cap_int += cur * max(0.0, te - t)
            t, cur = max(t, te), ce
        cap_int += cur * max(0.0, span - t)
    else:
        cap_int = topo.capacity[0] * span
    out = {"arm": arm, "requests": len(recs), "scored": len(sc), "met": sum(r["met"] for r in sc),
           "attainment": sum(r["met"] for r in sc) / len(sc),
           "drops_scored": sum(bool(r.get("dropped")) for r in sc),
           "drops_all": sum(bool(r.get("dropped")) for r in recs),
           "link_util": carried / cap_int,
           "busy_rate_GBps": carried / 8 / GB / busy_s if busy_s else math.nan,
           "offered_GBps": sum(r.kv_bits for r in reqs) / 8 / GB / span,
           "prefill_util": sum(r.prefill_end - r.prefill_start for r in reqs) / span}
    for k in ("short", "long", "very_long"):
        cl = [r for r in sc if r["klass"] == k]
        out[f"met_{k}"], out[f"n_{k}"] = sum(r["met"] for r in cl), len(cl)
    return out


def cell_job(a):
    cfg, variant, w, arm = a
    rows, sha = load_slice(cfg, w)
    return {"variant": variant, "window": w, "slice_sha256": sha, **summarize(merged(cfg, variant), rows, arm)}


def goodput_job(a):
    cfg, w, arm = a
    c = merged(cfg, "base")
    g = c["goodput"]
    rows, _ = load_slice(c, w)
    ref = {**c, "arms": {"ref": {"ordering": "edf", "chooser": "pin"}}}
    inf = {**ref, "link_GBps": math.inf}

    def at(comp):
        scale = c["compress"] / comp
        warm = c["warmup_trace_s"] / comp
        _, _, recs, _ = run_cell(c, rows, arm, scale)
        _, _, cf, _ = run_cell(inf, rows, "ref", scale)
        pairs = [(r, q) for r, q in zip(recs, cf, strict=True) if r["arrival"] >= warm]
        return {"compress": comp, "attainment": sum(r["met"] for r, _ in pairs) / len(pairs),
                "lost_share": sum(q["met"] and not r["met"] for r, q in pairs) / len(pairs)}

    best, pts = goodput(at, g["lo"], g["hi"], target=g["lost_target"], steps=g["bisection_steps"],
                        ratio=g["scan_ratio"])
    return {"window": w, "arm": arm, "best_compress": best, "points": len(pts),
            "status": "below_range" if best is None else ("above_range" if best >= g["hi"] else "inside")}


def write(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


SOURCE_FILES = ("CODE_SOURCE", "SOURCE.txt", "SOURCE", "COMMIT")  # a source archive names its commit in one of these


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def code_record(*runners):
    """The code version of this run, for run.json: the commit (from a source file in the checkout root, else git HEAD),
    the dirty files, and the sha256 of each runner and of sim/kvsim/*.py. Without a commit, refuse to run."""
    src = next((ROOT / n for n in SOURCE_FILES if (ROOT / n).is_file()), None)
    if src is not None:
        commit = next((t for t in re.findall(r"\b[0-9a-f]{7,40}\b", src.read_text())), "")
        origin = src.name
    else:
        commit, origin = _git("rev-parse", "HEAD"), "git"
    if not commit:
        raise SystemExit(f"no code version: no git HEAD and none of {SOURCE_FILES} in {ROOT}")
    files = sorted({pathlib.Path(p).resolve() for p in (__file__, *runners)} | set((ROOT / "sim/kvsim").glob("*.py")))
    return {"commit": commit, "commit_from": origin,
            "dirty_files": [ln[3:] for ln in _git("status", "--porcelain").splitlines()] if origin == "git" else None,
            "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--no-goodput", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = ROOT / "results" / cfg["experiment"] / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    rec = {"label": cfg["label"], "command": " ".join(sys.argv), **code_record(), "host": platform.node(),
           "python": platform.python_version(), "start": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / "run.json").write_text(json.dumps(rec, indent=1))
    jobs = [(cfg, v, w, a) for v in ["base", *cfg["variants"]] for w in cfg["windows"] for a in cfg["arms"]]
    with mp.Pool(args.workers) as pool:
        cells = sorted(pool.map(cell_job, jobs), key=lambda r: (r["variant"], r["window"], r["arm"]))
        write(out / "cells.csv", cells)
        if cfg.get("goodput", {}).get("enabled") and not args.no_goodput:
            gp = pool.map(goodput_job, [(cfg, w, a) for w in cfg["windows"] for a in cfg["arms"]])
            write(out / "goodput.csv", gp)
    rec["end"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    (out / "run.json").write_text(json.dumps(rec, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
