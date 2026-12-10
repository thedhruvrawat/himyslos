#!/usr/bin/env python3
"""EXPLORATORY (simulation): the background-order screen for E9 alternative S (D334), in the E5 twin.

usage: python -I analysis/exploratory/e5twin_scav.py configs/explore/e5twin_scav.yaml [--workers N]

The twin is e5twin_kvsim.py's (one prefill instance with the testbed's prefill fit, one send link at 0.509 GB/s, 4
layer-wise units per request), on E5c's windows x0 to x11 (held out from E9's w0 to w9). Arms, all with a believed
rate of R_opt = 2.16 GB/s for the walk:
- fifo; mh_opt (EDF plus Moore-Hodgson, true drop);
- mh_scav_<order>_g<G>: mh_opt's walk, whose victims move for good to a background class behind every kept request
  (never promoted; verified against the bounded-stay screen's JSON, D334) and are dropped only when landing now would
  mean now + decode_step - arrival > (1 + G) x slo (kvsim's late_abort). The background order is one function
  (ScavScheme.bg_key) with four candidates: arrival (oldest first), cap (earliest deadline + G x slo first), srpt
  (fewest remaining bits), mh (Moore-Hodgson over the cap deadlines, the walk starting after every kept request's
  remaining bits, as the hardware module's _bg_walk; its victims are sent last, never dropped early).
sim/ is not changed: ScavScheme subclasses kvsim.policies.Scheme and only replaces the background class's key.
Writes results/<experiment>/<run_id>/: config.yaml, run.json, cells.csv (per window and arm; victims = scored requests
the scheme handled (D337 N1): mh_opt's drops; for mh_scav, every request moved to the background or failed at its cap,
the same definition at every G; and how many of them were served; failed_not_victim, 0 for both by construction) and
lateness.csv (one row per served scored miss: window, arm, rid, klass, failed 0, lateness_s = ttft - slo; and, for
mh_scav arms, one row per failed scored request with failed 1 and lateness_s = G x slo, its lateness at the cap: every
mh_scav failure is a cap abort; D336).
"""
import argparse
import csv
import datetime as dt
import hashlib
import heapq
import json
import math
import multiprocessing as mp
import pathlib
import platform
import shutil
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "analysis" / "exploratory"))

import e5twin_kvsim as T  # noqa: E402  (requests_of, topology_of, code_record; unchanged)

from kvsim.compute import PrefillModel, schedule  # noqa: E402
from kvsim.policies import SCAVENGER, Scheme  # noqa: E402
from kvsim.run import simulate  # noqa: E402

GB = 1e9
BG_ORDERS = ("arrival", "cap", "srpt", "mh")


class ScavScheme(Scheme):
    """mh with victims in an ordered background class; ordering mh, hopeless_cap_s 1e9 (no promotion), late_abort G."""

    def __init__(self, bg, **kw):
        if bg not in BG_ORDERS:
            raise ValueError(f"bg must be one of {BG_ORDERS}, got {bg!r}")
        super().__init__(**kw)
        if self.ordering != "mh" or self.true_drop or self.late_abort is None or self.hopeless_cap_s is None:
            raise ValueError("ScavScheme needs ordering mh, no true_drop, hopeless_cap_s set and late_abort G")
        self.bg, self.bg_victims, self.ever = bg, set(), set()  # ever: every request the walk moved to background

    def cap_of(self, req):
        return req.arrival + (1 + self.late_abort) * req.slo

    def bg_key(self, req, bits):
        """The background class's key; every key sorts after every kept key (finite first element) and after
        SCAVENGER's (inf,)."""
        if self.bg == "arrival":
            return (math.inf, req.arrival, req.rid)
        if self.bg == "cap":
            return (math.inf, self.cap_of(req), req.rid)
        if self.bg == "srpt":
            return (math.inf, round(bits if bits is not None else req.kv_bits), req.rid)
        return (math.inf, int(req.rid in self.bg_victims), self.cap_of(req), req.rid)

    def bg_walk(self, now, reqs, rem, ahead=0.0):
        """(d): Moore-Hodgson over the background requests' cap deadlines at the believed rate, starting after `ahead`
        bits (every kept request's remaining bits: the background is served only behind them)."""
        rate, victims = self.rate_bps or math.inf, set()
        kept, t = [], now + ahead / rate
        for rid in sorted(reqs, key=lambda r: (self.cap_of(reqs[r]), r)):
            t += rem[rid] / rate
            heapq.heappush(kept, (-rem[rid], rid))
            if t + self.decode_step > self.cap_of(reqs[rid]):
                big, v = heapq.heappop(kept)
                t += big / rate
                victims.add(v)
        return victims

    def class_at_release(self, flow, req, remaining_bits, engine):
        k = super().class_at_release(flow, req, remaining_bits, engine)
        return self.bg_key(req, remaining_bits) if k == SCAVENGER else k

    def reclassify(self, engine, requests_of, remaining_of, backlog=None):
        super().reclassify(engine, requests_of, remaining_of, backlog)
        self.ever.update(self.scavenged)
        bg, ahead = {}, {}
        for f in engine.active:
            rid = f.owner[0]
            if rid in self.dropped:
                continue
            if rid in self.scavenged:
                bg.setdefault(rid, (requests_of(f), remaining_of(f)))
            else:
                ahead.setdefault(rid, remaining_of(f) or 0.0)
        if self.bg == "mh":
            self.bg_victims = self.bg_walk(engine.now, {r: v[0] for r, v in bg.items()},
                                           {r: v[1] or 0.0 for r, v in bg.items()}, sum(ahead.values()))
        for f in engine.active:
            rid = f.owner[0]
            if rid in bg:
                f.klass = self.bg_key(*bg[rid])


def scheme_of(c, arm):
    kw = dict(c["arms"][arm])
    if "rate_GBps" in kw:
        kw["rate_bps"] = kw.pop("rate_GBps") * GB * 8
    bg = kw.pop("bg", None)
    if bg is None:
        return Scheme(decode_step=c["decode_step_s"], **kw)
    return ScavScheme(bg, decode_step=c["decode_step_s"], **kw)


def load_slice(c, w):
    p = ROOT / c["slices_dir"] / f"c{c['compress']}_{w}.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return rows, hashlib.sha256(p.read_bytes()).hexdigest()


def cell_job(a):
    c, w, arm = a
    rows, sha = load_slice(c, w)
    reqs = T.requests_of(c, rows)
    schedule(reqs, c["prefill_instances"], PrefillModel(**c["prefill"]))
    scheme = scheme_of(c, arm)
    recs, _ = simulate(reqs, T.topology_of(c, reqs), scheme, units=c["units"], mode=c["mode"],
                       sample_s=c["sample_s"], decode_step=c["decode_step_s"])
    victims = scheme.ever | scheme.dropped if isinstance(scheme, ScavScheme) else scheme.dropped  # D337 N1
    warm = c["warmup_trace_s"] / c["compress"]
    slo = {r.rid: r.slo for r in reqs}
    sc = [r for r in recs if r["arrival"] >= warm]
    served = [r for r in sc if math.isfinite(r["ttft"])]
    late = [r for r in served if not r["met"]]
    row = {"window": w, "arm": arm, "slice_sha256": sha, "scored": len(sc), "met": sum(r["met"] for r in sc),
           "served": len(served), "dropped": len(sc) - len(served),
           "victims": sum(r["rid"] in victims for r in sc),
           "victims_served": sum(r["rid"] in victims for r in served),
           "failed_not_victim": sum(r["rid"] not in victims for r in sc if not math.isfinite(r["ttft"]))}
    for g in (1, 2):
        row[f"served_within_g{g}"] = sum(r["ttft"] <= (1 + g) * slo[r["rid"]] for r in served)
    lat = [{"window": w, "arm": arm, "rid": r["rid"], "klass": r["klass"], "failed": 0,
            "lateness_s": r["ttft"] - slo[r["rid"]]} for r in late]
    if isinstance(scheme, ScavScheme):
        lat += [{"window": w, "arm": arm, "rid": r["rid"], "klass": r["klass"], "failed": 1,
                 "lateness_s": scheme.late_abort * slo[r["rid"]]} for r in sc if not math.isfinite(r["ttft"])]
    return row, lat


def write(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ["window"])
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = ROOT / "results" / cfg["experiment"] / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    rec = {"label": cfg["label"], "command": " ".join(sys.argv), **T.code_record(), "host": platform.node(),
           "python": platform.python_version(), "start": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "e5twin_scav_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
    (out / "run.json").write_text(json.dumps(rec, indent=1))
    jobs = [(cfg, w, a) for w in cfg["windows"] for a in cfg["arms"]]
    with mp.Pool(args.workers) as pool:
        res = pool.map(cell_job, jobs)
    write(out / "cells.csv", sorted((r for r, _ in res), key=lambda r: (r["window"], r["arm"])))
    write(out / "lateness.csv", [x for _, lat in res for x in lat])
    rec["end"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    (out / "run.json").write_text(json.dumps(rec, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
