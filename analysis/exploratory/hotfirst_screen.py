#!/usr/bin/env python3
"""EXPLORATORY (simulation): the hot-first screen (D484). Never evidence.

usage: python -I analysis/exploratory/hotfirst_screen.py configs/explore/hotfirst_screen.yaml [--workers N]
       [--windows w0,w1] [--smoke]

Twin: e5twin_kvsim.py's base (one prefill instance with the E5 testbed's fit, one send link, 4 layer-wise units per
request), with the link rate set by bisection so that FIFO's pooled on-time share hits each target (FIFO only, before
any other arm runs). sim/ is not changed: every new order subclasses kvsim.policies.Scheme, as e5twin_scav.py does.

Value (D484): V = 1 if ttft <= slo, else exp(-(ttft - slo) / (k x slo)); a dropped request has V = 0; k = 0 is the
on-time indicator.

Orders added here (rule and derivation: docs/explore/HOT_FIRST_DESIGN.md):
- late: fifo key, and at every event any request with now + decode_step > deadline is dropped (E9 fifo_late).
- demote: e5twin_scav.ScavScheme (E9 mh_reorder: the mh walk at the believed rate; victims go to a late tier for
  good, behind every kept request), with a new late-tier order `hot` (least normalized lateness (now - d) / tau first).
- hot: the hot-first index. For request i at time now, with remaining bits b_i and believed rate r:
    f_i = now + b_i / r + decode_step (first token if served now), W_i the look-ahead wait,
    h_i = (V_i(f_i) - V_i(f_i + W_i)) / (b_i / r).
  Keys (smaller first): past its cap (now + step > d_i + K tau_i): (0, cap_i); h_i > 0: (1, -h_i);
  h_i = 0 and live (f_i <= d_i): (2, d_i); otherwise (3, (f_i - d_i) / tau_i). Ties by rid.
  W: queue = (B - b_i) / r with B the remaining bits of every request in the queue; mean = that over (n - 1);
  zero = W -> 0, the instantaneous slope (the naive c-mu index; dead work always first).
"""
import argparse
import csv
import datetime as dt
import hashlib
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

import e5twin_kvsim as T  # noqa: E402
import e5twin_scav as S  # noqa: E402

from kvsim.compute import PrefillModel, schedule  # noqa: E402
from kvsim.policies import Scheme  # noqa: E402
from kvsim.run import simulate  # noqa: E402

GB = 1e9
BIG_G = 1e6  # stands for G = inf (ScavScheme needs a finite late_abort)


def value(ttft, slo, k):
    if not math.isfinite(ttft):
        return 0.0
    if ttft <= slo:
        return 1.0
    return 0.0 if k == 0 else math.exp(-(ttft - slo) / (k * slo))


class KeyScheme(Scheme):
    """A per-request key recomputed at every event. ordering 'srpt' only so kvsim.run calls reclassify each event."""

    def __init__(self, decode_step, rate_bps=None):
        super().__init__(ordering="srpt", chooser="pin", decode_step=decode_step, rate_bps=rate_bps)

    def hkey(self, req, bits, now, ctx):
        raise NotImplementedError

    def context(self, rem):
        return None

    def class_at_release(self, flow, req, remaining_bits, engine):
        return self.hkey(req, remaining_bits or 0.0, engine.now, getattr(self, "_ctx", None))

    def reclassify(self, engine, requests_of, remaining_of, backlog=None):
        rem = {}
        for f in engine.active:
            rid = f.owner[0]
            if rid not in self.dropped and rid not in rem:
                rem[rid] = (requests_of(f), remaining_of(f) or 0.0)
        self.before(engine, rem)
        self._ctx = self.context(rem)
        for f in engine.active:
            rid = f.owner[0]
            if rid in rem:
                f.klass = self.hkey(rem[rid][0], rem[rid][1], engine.now, self._ctx)

    def before(self, engine, rem):
        pass


class LateScheme(KeyScheme):
    """E9 fifo_late: fifo order, a request past deadline - decode_step is dropped at the next event."""

    def hkey(self, req, bits, now, ctx):
        return (req.arrival, req.rid)

    def before(self, engine, rem):
        for rid, (req, _) in list(rem.items()):
            if engine.now + self.decode_step > req.arrival + req.slo:
                self.drop(rid, engine)
                del rem[rid]


class HotScheme(KeyScheme):
    def __init__(self, decode_step, rate_bps, w, cap_k, tau_mult=1.0):
        super().__init__(decode_step, rate_bps)
        self.w, self.cap_k, self.tau_mult = w, cap_k, tau_mult
        self.capped = set()  # rids that ever entered the cap tier (diagnostic)

    def context(self, rem):
        return (sum(b for _, b in rem.values()), len(rem))

    def V(self, req, t):
        d, tau = req.arrival + req.slo, self.tau_mult * req.slo
        return 1.0 if t <= d else math.exp(-(t - d) / tau)

    def hkey(self, req, bits, now, ctx):
        r, step = self.rate_bps, self.decode_step
        d, tau = req.arrival + req.slo, self.tau_mult * req.slo
        if self.cap_k is not None and now + step > d + self.cap_k * req.slo:  # cap on the budget B (v1.0)
            self.capped.add(req.rid)
            return (0, d + self.cap_k * req.slo, req.rid)
        p = max(bits, 1.0) / r
        f = now + p + step
        total, n = ctx if ctx is not None else (bits, 1)
        others = max(0.0, total - bits)
        if self.w == "queue":
            W = others / r
        elif self.w == "mean":
            W = others / r / max(1, n - 1)
        elif self.w == "srpt_demote":  # SRPT, live before late (added after add2; PI's tie baseline)
            return (1, int(f > d), bits, req.rid)
        elif self.w == "srpt":  # no value term: SRPT below the cap (added after run 035556, addendum 2)
            return (1, bits, req.rid)
        elif self.w == "inf":  # W -> inf: Locke's value density V_i(f_i) / p_i (added after run 035505, D484 addendum)
            h = self.V(req, f) / p
            return (1, -h, req.rid) if h > 0 else (3, (f - d) / tau, req.rid)
        else:  # zero: the slope limit, -dV/dt at f
            h = 0.0 if f <= d else math.exp(-(f - d) / tau) / tau / p
            return (1, -h, req.rid) if h > 0 else ((2, d, req.rid) if f <= d else (3, (f - d) / tau, req.rid))
        h = (self.V(req, f) - self.V(req, f + W)) / p
        if h > 0:
            return (1, -h, req.rid)
        return (2, d, req.rid) if f <= d else (3, (f - d) / tau, req.rid)


class DemoteScheme(S.ScavScheme):
    """ScavScheme with one more late-tier order: hot (least normalized lateness first, re-evaluated every event)."""

    def __init__(self, bg, **kw):
        self._hot = bg in ("hot", "vd")
        self._vd = bg == "vd"  # late tier by value density V(f) / p (added after run 035505)
        self._now = 0.0
        super().__init__("arrival" if self._hot else bg, **kw)

    def bg_key(self, req, bits):
        if self._vd:
            p = max(bits if bits is not None else req.kv_bits, 1.0) / self.rate_bps
            f = self._now + p + self.decode_step
            v = math.exp(-max(0.0, f - (req.arrival + req.slo)) / req.slo)
            return (math.inf, -v / p, req.rid)
        if self._hot:
            return (math.inf, (self._now - (req.arrival + req.slo)) / req.slo, req.rid)
        return super().bg_key(req, bits)

    def class_at_release(self, flow, req, remaining_bits, engine):
        self._now = engine.now
        return super().class_at_release(flow, req, remaining_bits, engine)

    def reclassify(self, engine, requests_of, remaining_of, backlog=None):
        self._now = engine.now
        super().reclassify(engine, requests_of, remaining_of, backlog)


def scheme_for(c, spec, link_bps, f):
    step = c["decode_step_s"]
    kind = spec["kind"]
    if kind == "plain":
        return Scheme(ordering=spec["ordering"], chooser="pin", decode_step=step)
    if kind == "late":
        return LateScheme(step)
    if kind == "demote":
        return DemoteScheme(spec["bg"], ordering="mh", chooser="pin", hopeless_cap_s=1.0e9, mh_compute_test=False,
                            rate_bps=f * link_bps, late_abort=BIG_G, decode_step=step)
    if kind == "hot":
        return HotScheme(step, f * link_bps, spec["w"], spec["cap_k"])
    raise ValueError(kind)


def run_cell(c, w, spec, link_GBps, f=1.0):
    rows, sha = S.load_slice(c, w)
    if c.get("slo_uniform"):  # regime probe (add4): one budget for every class
        rows = [dict(r, slo=float(c["slo_uniform"])) for r in rows]
    reqs = T.requests_of(c, rows)
    schedule(reqs, c["prefill_instances"], PrefillModel(**c["prefill"]))
    link_bps = link_GBps * GB * 8
    scheme = scheme_for(c, spec, link_bps, f)
    recs, _ = simulate(reqs, T.single_link(link_bps), scheme,
                       units=c["units"], mode=c["mode"], sample_s=c["sample_s"], decode_step=c["decode_step_s"])
    warm = c["warmup_trace_s"] / c["compress"]
    slo = {r.rid: r.slo for r in reqs}
    sc = [r for r in recs if r["arrival"] >= warm]
    return sc, slo, sha, scheme


def fifo_met(c, w, link):
    sc, slo, _, _ = run_cell(c, w, {"kind": "plain", "ordering": "fifo"}, link)
    return sum(r["met"] for r in sc), len(sc)


def calibrate(c, target, pool):
    lo, hi = c["bisect_GBps"]
    for _ in range(c["bisect_iters"]):
        mid = math.sqrt(lo * hi)
        res = pool.starmap(fifo_met, [(c, w, mid) for w in c["windows"]])
        share = sum(m for m, _ in res) / sum(n for _, n in res)
        lo, hi = (mid, hi) if share < target else (lo, mid)
    link = math.sqrt(lo * hi)
    res = pool.starmap(fifo_met, [(c, w, link) for w in c["windows"]])
    return link, sum(m for m, _ in res) / sum(n for _, n in res)


def pct(xs, q):
    if not xs:
        return math.nan
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo = math.floor(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def cell_job(a):
    c, w, arm, spec, link, f, load = a
    sc, slo, sha, scheme = run_cell(c, w, spec, link, f)
    row = {"load": load, "link_GBps": round(link, 6), "window": w, "arm": arm, "belief_f": f, "slice_sha256": sha,
           "scored": len(sc)}
    for k in c["ks"]:
        row[f"V_k{k}"] = sum(value(r["ttft"], slo[r["rid"]], k) for r in sc) / len(sc)
    for kl in ("short", "long", "very_long"):
        sub = [r for r in sc if r["klass"] == kl]
        row[f"V_k1_{kl}"] = sum(value(r["ttft"], slo[r["rid"]], 1) for r in sub) / len(sub) if sub else math.nan
        row[f"n_{kl}"] = len(sub)
    fails = [r for r in sc if not math.isfinite(r["ttft"])]
    late = [r["ttft"] - slo[r["rid"]] for r in sc if math.isfinite(r["ttft"]) and not r["met"]]
    row["failed"] = len(fails)
    row["late_served"] = len(late)
    row["late_p50_s"] = pct(late, 0.5)
    row["late_p99_s"] = pct(late, 0.99)
    row["late_max_s"] = max(late) if late else math.nan
    # tail with failures as +inf (survivorship-free): p99 over all misses
    misses = sorted(late) + [math.inf] * len(fails)
    row["miss_p99_s_failinf"] = pct(misses, 0.99) if misses else math.nan
    row["norm_late_max"] = max(((r["ttft"] - slo[r["rid"]]) / slo[r["rid"]] for r in sc
                                if math.isfinite(r["ttft"]) and not r["met"]), default=math.nan)
    row["capped"] = len(getattr(scheme, "capped", ()))
    return row


def write(path, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--windows", default=None)
    ap.add_argument("--smoke", action="store_true", help="first target, f = 1 only, no write")
    args = ap.parse_args()
    c = yaml.safe_load(open(args.config))
    if args.windows:
        c["windows"] = args.windows.split(",")
    t0 = dt.datetime.now(dt.timezone.utc)
    out = ROOT / "results" / c["experiment"] / t0.strftime("%Y%m%d-%H%M%S")
    if not args.smoke:
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.config, out / "config.yaml")
    rows, calib = [], []
    targets = c["fifo_targets"][:1] if args.smoke else c["fifo_targets"]
    fs = [1.0] if args.smoke else c["belief_f"]
    with mp.Pool(args.workers) as pool:
        for tgt in targets:
            link, got = calibrate(c, tgt, pool)
            calib.append({"target": tgt, "link_GBps": link, "fifo_met_share": got})
            print(f"load target {tgt}: link {link:.4f} GB/s, fifo pooled on-time {got:.4f}", flush=True)
            jobs = []
            for arm, spec in c["arms"].items():
                for f in (fs if spec["kind"] in ("demote", "hot") else [1.0]):
                    jobs += [(c, w, arm, spec, link, f, tgt) for w in c["windows"]]
            if c.get("ceiling"):
                jobs += [(c, w, "ceiling", {"kind": "plain", "ordering": "fifo"}, 1e6, 1.0, tgt) for w in c["windows"]]
            rows += pool.map(cell_job, jobs)
    t1 = dt.datetime.now(dt.timezone.utc)
    summary(rows, c)
    if args.smoke:
        print(f"smoke wall {(t1 - t0).total_seconds():.1f} s")
        return
    write(out / "cells.csv", rows)
    rec = {"label": c["label"], "command": " ".join(sys.argv), **T.code_record(), "host": platform.node(),
           "python": platform.python_version(), "start": t0.isoformat(), "end": t1.isoformat(),
           "wall_s": (t1 - t0).total_seconds(), "calibration": calib,
           "hotfirst_screen_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
    (out / "run.json").write_text(json.dumps(rec, indent=1))
    print(f"wrote {out}")


def summary(rows, c):
    """Per load and arm: mean over windows of V at each k; GM ratio of V_k1 and V_k0 against demote_arr (same f)."""
    by = {}
    for r in rows:
        by.setdefault((r["load"], r["arm"], r["belief_f"]), []).append(r)
    for load in sorted({r["load"] for r in rows}):
        print(f"\n### load (FIFO on-time target) {load}")
        print("| arm | f | " + " | ".join(f"V k={k}" for k in c["ks"]) +
              " | /demote_arr k=1 | /demote_arr k=0 | short | long | very_long | failed | late p99 s | late max s |")
        for (ld, arm, f), rs in sorted(by.items(), key=lambda x: (x[0][2], x[0][1])):
            if ld != load:
                continue
            ref = by.get((ld, "demote_arr", f)) or by.get((ld, "demote_arr", 1.0))
            ws = {r["window"]: r for r in ref} if ref else {}

            def gm(key):
                xs = [math.log(r[key] / ws[r["window"]][key]) for r in rs if r["window"] in ws and r[key] > 0]
                return math.exp(sum(xs) / len(xs)) if xs else math.nan

            mean = lambda key: sum(r[key] for r in rs) / len(rs)  # noqa: E731
            print(f"| {arm} | {f:g} | " + " | ".join(f"{mean(f'V_k{k}'):.3f}" for k in c["ks"]) +
                  f" | {gm('V_k1'):.3f} | {gm('V_k0'):.3f} | {mean('V_k1_short'):.3f} | {mean('V_k1_long'):.3f} | "
                  f"{mean('V_k1_very_long'):.3f} | {sum(r['failed'] for r in rs)} | "
                  f"{max(r['late_p99_s'] for r in rs):.1f} | {max(r['late_max_s'] for r in rs):.1f} |")


if __name__ == "__main__":
    main()
