#!/usr/bin/env python3
"""E5 v3 scorer (DESIGN_ENGINE_SHED "Amendment E5 v3" and "E5 v3 fixes after review"; D188, D189). Laptop only.

Run directories are named by e5_v3_plan.py: [aa_|band_]c<compress>_w<k>_<arm>[_rep], arm in stock, fifo, class,
srpt, edf, mh; each holds replay/{requests.jsonl, run.json}, replay_exit.txt, p0.log and d0.log (run_e5.sh). A request
is scored when arrival_s >= 6 / compress (the 6 trace seconds of warm-up, D174) and met when its first token came
within its budget of the planned arrival and it was neither aborted nor errored (proto/deadline/score.py's rule; every
engine miss counts).

Refusals (6.8, review H1), decided before any eval row: a run is refused when a server log is missing or shows more
than one PID (an engine restarted), when it has more than ERROR_CAP = 1 client error (one error counts as a miss, as in
the pilots), when replay_exit.txt is missing or not 0 (review R2-3), or when it logged no sends. A window is refused
when its runs used different slices or scored different counts (or, with --slices, a count other than the slice's). A
refused run fails the A/A gate and leaves the band undecided; the family is not scored while any of its runs is
refused or while the A/A gate fails (12.7: a failure stops E5). Reruns (6.8, H2): a run key may appear once across the
ROOTs; a run under a --rerun root replaces the original only when the original was refused, and every replacement is
listed.

Gates and tests (frozen):
- A/A (compress 0.1, w0 to w2): patched FIFO's met count within the bar of stock FIFO's on every window; bar =
  max(2% of the window's scored requests, AA_BAR_MIN = 2.04 met), the pilot's 2.5 sqrt(2) x SD(26, 26, 27); and, in
  every A/A run, stock and patched, the within-run ready-order check (D201): per destination queue, last chunks go
  out in the order of their requests' forward ends; errored requests and chunks skipped by the stock failed-room path
  are excluded; one violation fails the A/A. The cross-run identical-order share is reported for information only.
- FIFO band: the mean of patched FIFO's attainment over the three A/A windows lies in [0.30, 0.85] (D191); else the
  0.05 cell is primary if the mean of its three band runs (band_c0.05_w0..2_fifo) lies in the band (the same mean rule,
  M3); else E5 is not evaluable on the twin. A refused band run leaves the band undecided (review R2-2): it is rerun
  once under --rerun; still refused, that cell is not evaluable, and no fallback is triggered by a refusal.
- Power (L1): from the primary cell's own band runs: 10,000 draws of 10 normal log ratios per contrast, mean
  log(1.05), SD = 2 x the SD (ddof 1) of log FIFO attainment over those three runs; four independent contrasts, exact
  one-sided sign-flip p, Holm over four at 0.05. Power = the share of draws in which the first contrast is rejected;
  below 0.8 the result is underpowered. The share that also has a geometric mean of at least 1.05 is reported beside
  it, with the note that independence and a common effect make the number optimistic.
- Primary family (Holm over four, one-sided), at the primary cell over its ten windows: H1 srpt / fifo, H2 edf / fifo,
  H3 mh / fifo, H4 mh / B with B the better of edf and srpt by median attainment (ties: the higher mean, then srpt).
  Statistic: per-window attainment ratio; test: exact sign-flip over the windows on log ratios (2^10 sign vectors;
  smallest p 1/1024). Pass: Holm-adjusted p < 0.05, geometric mean ratio >= 1.05, and the class guard: no class's
  pooled attainment more than 2 points below FIFO's (for every arm, H4 included).
- Zero attainment (M1), the screen's clipped-row rule: a denominator with 0 met enters at one met request (a lower
  bound on the ratio); a numerator with 0 met gives ratio 0, p = 1, no CI, no pass.
- Confound label: an arm whose median busy send rate over the windows differs from FIFO's by more than 10% is tested
  as usual; a pass is an end-to-end effect on the twin (order together with its effect on the send rate).
- CI: the 95% sign-flip confidence interval of the geometric-mean ratio (the shifts whose two-sided sign-flip p is
  above 0.05). Null rule: "no gain above 3%" only when the CI's upper end is below 1.03.
- Outcome rules: if srpt or edf passes and H4 does not, the simpler order is the result; if class ties edf (geometric
  mean of class / edf within 2%), the text credits class order.
The other cell (three windows) and the w0 repeats are reported without tests.
Server side, per phase: bash run_e5.sh v3_<phase> $(python e5_v3_plan.py items <phase> [--primary C]).

usage: python e5_score.py ROOT [ROOT ...] [--rerun ROOT ...] [--slices DIR] [--json OUT] [--draws N] [--seed 0]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_pilot as P  # noqa: E402  (send_rates, met)

ARMS = ("fifo", "class", "srpt", "edf", "mh")
CLASSES = ("short", "long", "very_long")
AA_BAR_MIN = 2.5 * math.sqrt(2) * statistics.stdev([26, 26, 27])  # 2.04, pilot 1 (D174)
BAND = (0.30, 0.85)
ALPHA = 0.05
MIN_RATIO = 1.05
GUARD_POINTS = 0.02
CONFOUND = 0.10
NULL_CAP = 1.03
CLASS_TIE = 0.02
NAME = re.compile(r"^(aa_|band_)?c(0\.1|0\.05)_w(\d+)_(stock|fifo|class|srpt|edf|mh)(_rep)?$")


# ---- statistics

def _signs(n: int) -> np.ndarray:
    return np.array(list(itertools.product((1.0, -1.0), repeat=n)))


def signflip_p(x, signs=None) -> float:
    """Exact one-sided sign-flip p for mean(x) > 0: the share of the 2^n sign vectors whose signed sum is at least the
    observed sum (the identity included)."""
    x = np.asarray(x, dtype=float)
    s = _signs(len(x)) if signs is None else signs
    sums = s @ x
    return float(np.mean(sums >= x.sum() - 1e-12))


def signflip_p_two(x, signs=None) -> float:
    x = np.asarray(x, dtype=float)
    s = _signs(len(x)) if signs is None else signs
    return float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-12))


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def signflip_ci(x, level: float = 0.95, grid: int = 4001) -> tuple[float, float]:
    """Shifts d with two-sided sign-flip p of (x - d) above 1 - level, on a grid over [min x, max x], as ratios."""
    x = np.asarray(x, dtype=float)
    s = _signs(len(x))
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return math.exp(lo), math.exp(hi)
    keep = [d for d in np.linspace(lo, hi, grid) if signflip_p_two(x - d, s) > 1 - level]
    if not keep:
        return math.nan, math.nan
    return math.exp(min(keep)), math.exp(max(keep))


def power(sd_log: float, draws: int = 10000, n: int = 10, m: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    s = _signs(n)
    x = rng.normal(math.log(MIN_RATIO), sd_log, size=(draws, m, n))
    sums = x @ s.T  # draws x m x 2^n
    p = (sums >= x.sum(axis=2, keepdims=True) - 1e-12).mean(axis=2)
    rej = np.array([[a < ALPHA for a in holm(list(row))] for row in p])
    gm_ok = np.exp(x.mean(axis=2)) >= MIN_RATIO
    return {"sd_log": sd_log, "draws": draws, "power_test": float(rej[:, 0].mean()),
            "power_test_and_gm": float((rej[:, 0] & gm_ok[:, 0]).mean()),
            "underpowered": bool(rej[:, 0].mean() < 0.8)}


# ---- runs

ERROR_CAP = 1  # harness errors per run: one counts as a miss (pilots: 0 or 1 per run); more refuses the run (D217)
# D217: a request the engine fails or the order module drops is a miss; only harness failures count toward the cap.
# Classes, from the record and p0.log, with explicit patterns; an error text that matches no class refuses the run.
SGLANG_PATTERNS = {
    "id_field": "room",  # the record field that names the request in the server log (compared as a string)
    "drop_id": re.compile(r"TRANSFER_ORDER mh_fail shard=\d+ room=(\d+)"),  # our order module dropped it (p0.log)
    "engine_abort": (re.compile(r"^Decode transfer failed for request "),  # decode.py: the transfer failed (any cause)
                     re.compile(r"deadline_exceeded")),  # our module's failure message, if it ever reaches the client
    "harness": (re.compile(r"^(ServerDisconnectedError|ClientConnectorError|ClientOSError|ServerTimeoutError|"
                           r"ClientPayloadError|TimeoutError|ConnectionResetError|ConnectionRefusedError)\b"),),
    "corroborate_id": None,  # SGLang's abort text is specific; no log corroboration needed
}


def classify(recs: list[dict], log: str, patterns: dict = SGLANG_PATTERNS) -> dict:
    """Per errored record: 'order_drop' (its id has a drop_id line in the log), 'engine_abort' (text matches
    engine_abort, and, when the set has corroborate_id, the log shows a failure or abort line for that id), 'harness'
    (a client transport exception matching harness, or an HTTP status other than 200 before streaming), else
    'unclassified'. Ids are compared as strings. Records without an error are not listed."""
    def ids(rx):
        return {m.group(1) for m in rx.finditer(log)} if rx is not None else None
    dropped, corroborated = ids(patterns["drop_id"]), ids(patterns["corroborate_id"])
    out = {"order_drop": 0, "engine_abort": 0, "harness": 0, "unclassified": 0, "unclassified_texts": []}
    for r in recs:
        err = r.get("error")
        if err is None:
            continue
        rid = None if r.get(patterns["id_field"]) is None else str(r[patterns["id_field"]])
        if dropped is not None and rid in dropped:
            k = "order_drop"
        elif r.get("http_status") not in (None, 200):
            k = "harness"
        elif any(p.search(err) for p in patterns["engine_abort"]) and (corroborated is None or rid in corroborated):
            k = "engine_abort"
        elif r.get("finish") != "abort" and any(p.search(err) for p in patterns["harness"]):
            k = "harness"
        else:
            k = "unclassified"
            out["unclassified_texts"].append(err[:160])
        out[k] += 1
    return out
SEND_ROOM = re.compile(r"TRANSFER_ORDER send .*?room=(\d+)")
XFER_ROOM = re.compile(r"HIMYSLOS_XFER room=(\d+)")
SEND_LAST = re.compile(r"TRANSFER_ORDER send shard=(\d+) room=(\d+) last=(\d)")
XFER_LAST = re.compile(r"HIMYSLOS_XFER room=(\d+) n=\d+ runs=\d+ last=(\w+) .*thr=(\S+)")


def ready_order(p0: str, recs: list[dict]) -> dict:
    """D201: within one run, per destination queue, chunks go out in the order they became ready. The checkable
    ready event is each request's forward end (prefill_finished_time, meta_info), which is when its last chunk is
    queued; so the last chunks' send order must not go back in forward-end time. Excluded: requests that errored,
    requests without a forward-end stamp; a chunk the stock failed-room path skipped logs no send line, so it never
    enters the check. Patched runs log `send ... shard= room= last=`, stock runs diag_0001's `HIMYSLOS_XFER ... last=
    ... thr=`; the queue is the shard or the worker thread."""
    fin = {r["room"]: r.get("prefill_prefill_finished_time") for r in recs if r.get("room") is not None}
    bad = {r["room"] for r in recs if r.get("error") is not None}
    queues, excluded = defaultdict(list), 0
    for line in p0.splitlines():
        m = SEND_LAST.search(line)
        if m:
            q, room, last = m.group(1), int(m.group(2)), m.group(3) == "1"
        else:
            m = XFER_LAST.search(line)
            if not m:
                continue
            q, room, last = m.group(3), int(m.group(1)), m.group(2) == "True"
        if not last:
            continue
        if room in bad or fin.get(room) is None:
            excluded += 1
            continue
        queues[q].append((fin[room], room))
    viol = []
    for q, seq in queues.items():
        viol += [{"queue": q, "index": i, "room": seq[i][1], "back_s": seq[i - 1][0] - seq[i][0]}
                 for i in range(1, len(seq)) if seq[i][0] < seq[i - 1][0]]
    return {"checked": sum(len(v) for v in queues.values()), "excluded": excluded, "queues": len(queues),
            "violations": len(viol), "first_violations": viol[:5]}


def load_run(d: Path, compress: float) -> dict:
    """One run's numbers plus `refuse`, the run-level reasons it cannot be scored (6.8 and H1)."""
    refuse = []
    req = d / "replay" / "requests.jsonl"
    if not req.exists():
        return {"dir": str(d), "refuse": ["no replay/requests.jsonl"]}
    recs = [json.loads(x) for x in req.read_text().splitlines() if x.strip()]
    run = json.loads((d / "replay" / "run.json").read_text()) if (d / "replay" / "run.json").exists() else {}
    warm = 6.0 / compress
    sc = [r for r in recs if r["arrival_s"] >= warm]
    met = [P.met(r) for r in sc]
    pairs = list(zip(sc, met, strict=True))
    per = {k: [sum(m for r, m in pairs if r["klass"] == k), sum(r["klass"] == k for r in sc)] for k in CLASSES}
    served = sorted(r["first_token_s"] - r["arrival_s"] for r in sc
                    if r["first_token_s"] is not None and r["finish"] != "abort" and r["error"] is None)
    logs = {f: (d / f).read_text(errors="replace") for f in ("p0.log", "d0.log") if (d / f).exists()}
    if len(logs) < 2:
        refuse.append("a server log is missing")
    elif any(len(set(re.findall(r"PID(\d+)", t))) != 1 for t in logs.values()):
        refuse.append("an engine restarted during the run (more than one PID in a server log; 6.8)")
    errors = classify(recs, logs.get("p0.log", ""))
    if errors["harness"] > ERROR_CAP:
        refuse.append(f"{errors['harness']} harness errors (cap {ERROR_CAP})")
    if errors["unclassified"]:
        refuse.append(f"{errors['unclassified']} errors match no class (D217): {errors['unclassified_texts'][:3]}")
    ex = d / "replay_exit.txt"
    if not ex.exists():
        refuse.append("no replay_exit.txt (run_e5.sh writes it for every v3 run: the run is incomplete)")
    elif ex.read_text().strip() != "0":
        refuse.append(f"replay exit {ex.read_text().strip()}")
    rates = P.send_rates(d) if "p0.log" in logs else {"rate_send_GBps": None}
    if rates["rate_send_GBps"] is None:
        refuse.append("no sends logged")
    room_rid = {r["room"]: r["rid"] for r in recs if r.get("room") is not None}
    p0 = logs.get("p0.log", "")
    order = [room_rid.get(int(m.group(1))) for m in (SEND_ROOM.search(x) or XFER_ROOM.search(x)
                                                     for x in p0.splitlines()) if m]
    return {"dir": str(d), "refuse": refuse, "scored": len(sc), "met": sum(met),
            "attainment": sum(met) / len(sc) if sc else math.nan, "per_class": per,
            "busy_rate": rates["rate_send_GBps"], "drops": p0.count("TRANSFER_ORDER mh_fail"),
            "miss_prefill_tokens": sum(r["served_tokens"] for r, m in pairs
                                       if not m and r.get("prefill_forward_entry_time")),
            "ttft_p50": float(np.percentile(served, 50)) if served else None,
            "ttft_p99": float(np.percentile(served, 99)) if served else None,
            "errors": errors, "slice_sha256": run.get("slice_sha256"), "send_order_rids": order,
            "ready_order": ready_order(p0, recs)}


def key_of(name: str):
    m = NAME.match(name)
    if not m:
        return None
    pre, c, k, arm, rep = m.groups()
    kind = {"aa_": "aa", "band_": "band"}.get(pre or "", "rep" if rep else "main")
    return kind, float(c), int(k), arm


def collect(roots: list[Path], rerun_roots: list[Path] = ()) -> tuple[dict, list]:
    """Runs by key. A key found twice in ROOTs is an error (H2). A run in a --rerun root replaces the original only
    when the original was refused (6.8: an invalid run is rerun once); a rerun of a scorable run is an error. Every
    replacement is returned."""
    runs, replaced = {}, []
    for root in roots:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            key = key_of(d.name)
            if key is None:
                continue
            if key in runs:
                raise ValueError(f"duplicate run {d.name}: {runs[key]['dir']} and {d}; pass reruns with --rerun")
            runs[key] = load_run(d, key[1])
    for root in rerun_roots:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            key = key_of(d.name)
            if key is None:
                continue
            old = runs.get(key)
            if old is not None and not old["refuse"]:
                raise ValueError(f"rerun {d} replaces a scorable run {old['dir']}")
            runs[key] = load_run(d, key[1]) | {"from_rerun": True}
            replaced.append({"key": d.name, "old": None if old is None else old["dir"],
                             "old_refused_for": None if old is None else old["refuse"], "new": str(d)})
    return runs, replaced


def window_checks(rows: list[dict], expected: int | None = None) -> list[str]:
    """Every run of one window replayed the same slice and scored the same requests (H1)."""
    out = []
    if len({r.get("slice_sha256") for r in rows}) > 1:
        out.append("runs of one window used different slices")
    if len({r.get("scored") for r in rows}) > 1:
        out.append("runs of one window scored different request counts")
    if expected is not None and any(r.get("scored") != expected for r in rows):
        out.append(f"scored count differs from the slice's {expected}")
    return out


def expected_scored(slices: Path | None, c: float, k: int) -> int | None:
    if slices is None:
        return None
    f = slices / f"c{c:g}_w{k}.jsonl"
    if not f.exists():
        return None
    return sum(json.loads(x)["arrival_s"] >= 6.0 / c for x in f.read_text().splitlines() if x.strip())


# ---- gates and family

def aa_gate(runs: dict, slices: Path | None = None) -> dict:
    """12.7 and v3 with D201: per window, patched FIFO's met count within the bar of stock's, and in every A/A run,
    stock and patched, the within-run ready-order check holds (no violation). The share of chunks sent in an
    identical order across the two runs (over the requests both sides sent) is reported for information only. Any
    refused run fails the gate."""
    rows, refused = [], []
    for k in range(3):
        st, fi = runs.get(("aa", 0.1, k, "stock")), runs.get(("aa", 0.1, k, "fifo"))
        if not st or not fi:
            return {"complete": False, "pass": False}
        for r in (st, fi):
            refused += [f"{r['dir']}: {x}" for x in r["refuse"]]
        if st["refuse"] or fi["refuse"]:
            continue
        refused += [f"aa w{k}: {x}" for x in window_checks([st, fi], expected_scored(slices, 0.1, k))]
        bar = max(0.02 * fi["scored"], AA_BAR_MIN)
        agree = abs(fi["met"] - st["met"]) <= bar
        common = set(st["send_order_rids"]) & set(fi["send_order_rids"])
        a = [x for x in st["send_order_rids"] if x in common]
        b = [x for x in fi["send_order_rids"] if x in common]
        same = sum(x == y for x, y in zip(a, b, strict=False)) / max(len(a), 1) if a and b else None
        rows.append({"window": k, "stock_met": st["met"], "fifo_met": fi["met"], "scored": fi["scored"],
                     "bar": bar, "agree": agree, "ready_order_stock": st["ready_order"],
                     "ready_order_fifo": fi["ready_order"],
                     "ready_order_ok": st["ready_order"]["violations"] == 0 and fi["ready_order"]["violations"] == 0,
                     "cross_run_identical_share_info": same,
                     "excluded_from_cross_run": sorted(set(st["send_order_rids"]) ^ set(fi["send_order_rids"]),
                                                       key=str),
                     "stock_rate": st["busy_rate"], "fifo_rate": fi["busy_rate"]})
    ok = not refused and len(rows) == 3 and all(r["agree"] and r["ready_order_ok"] for r in rows)
    return {"complete": True, "pass": ok, "windows": rows, "refused": refused}


def band(runs: dict, kind: str, c: float) -> dict:
    """The FIFO band: the mean of the three FIFO runs' attainment (D191 for 0.1; the same rule for 0.05, M3)."""
    rs = [runs.get((kind, c, k, "fifo")) for k in range(3)]
    if any(r is None for r in rs):
        return {"complete": False}
    refused = [f"{r['dir']}: {x}" for r in rs for x in r["refuse"]]
    if refused:  # not decided (review R2-2): rerun under --rerun (6.8); still refused after it: not evaluable
        return {"complete": True, "refused": refused, "inside": None,
                "rerun_done": any(r.get("from_rerun") for r in rs if r["refuse"])}
    att = [r["attainment"] for r in rs]
    mean = statistics.mean(att)
    floored = [max(a, 1.0 / r["scored"]) for a, r in zip(att, rs, strict=True)]  # clipped as the ratios (M1)
    return {"complete": True, "attainment": att, "mean": mean, "inside": BAND[0] <= mean <= BAND[1],
            "sd_log": statistics.stdev([math.log(a) for a in floored]), "refused": []}


def pooled(rows: list[dict], k: str) -> float:
    met = sum(r["per_class"][k][0] for r in rows)
    n = sum(r["per_class"][k][1] for r in rows)
    return met / n if n else math.nan


def contrast(num: list[dict], den: list[dict], fifo: list[dict]) -> dict:
    """Per-window log ratios with the screen's clipped-row rule (M1; analysis/shed_screen.py): a denominator with 0
    met enters at the floor of one met request (a lower bound on the ratio); a numerator with 0 met gives ratio 0,
    so the test has p = 1, no CI and no pass."""
    x, clipped = [], []
    for k, (a, b) in enumerate(zip(num, den, strict=True)):
        if a["met"] == 0:
            x.append(-math.inf)
            clipped.append(f"w{k}: numerator 0 met (ratio 0)")
            continue
        den_att = b["attainment"]
        if b["met"] == 0:
            den_att = 1.0 / b["scored"]
            clipped.append(f"w{k}: denominator 0 met, floored at one (lower bound)")
        x.append(math.log(a["attainment"] / den_att))
    guard = {k: pooled(num, k) - pooled(fifo, k) for k in CLASSES}
    base = {"log_ratios": x, "clipped": clipped, "class_vs_fifo": guard,
            "guard_ok": all(not (v < -GUARD_POINTS) for v in guard.values() if not math.isnan(v))}
    if any(math.isinf(v) for v in x):
        return base | {"gm": 0.0, "p": 1.0, "ci": [None, None], "no_gain_above_3pct": None}
    gm = math.exp(statistics.mean(x))
    lo, hi = signflip_ci(x)
    return base | {"gm": gm, "p": signflip_p(x), "ci": [lo, hi], "no_gain_above_3pct": hi < NULL_CAP}


def family(runs: dict, c: float, slices: Path | None = None) -> dict:
    by = {arm: [runs.get(("main", c, k, arm)) for k in range(10)] for arm in ARMS}
    missing = [f"w{k}_{a}" for a, rows in by.items() for k, r in enumerate(rows) if r is None]
    if missing:
        return {"complete": False, "missing": missing}
    refused = [f"{r['dir']}: {x}" for rows in by.values() for r in rows for x in r["refuse"]]
    for k in range(10):
        refused += [f"w{k}: {x}" for x in window_checks([by[a][k] for a in ARMS], expected_scored(slices, c, k))]
    if refused:
        return {"complete": True, "scorable": False, "refused": refused}
    med = {a: statistics.median(r["attainment"] for r in by[a]) for a in ("edf", "srpt")}
    mean = {a: statistics.mean(r["attainment"] for r in by[a]) for a in ("edf", "srpt")}
    best = max(("srpt", "edf"), key=lambda a: (med[a], mean[a], a == "srpt"))
    hs = {"H1 srpt/fifo": contrast(by["srpt"], by["fifo"], by["fifo"]),
          "H2 edf/fifo": contrast(by["edf"], by["fifo"], by["fifo"]),
          "H3 mh/fifo": contrast(by["mh"], by["fifo"], by["fifo"]),
          f"H4 mh/{best}": contrast(by["mh"], by[best], by["fifo"])}
    adj = holm([h["p"] for h in hs.values()])
    rates = {a: statistics.median(r["busy_rate"] for r in by[a]) for a in ARMS}
    for (name, h), pa in zip(hs.items(), adj, strict=True):
        arm = name.split()[1].split("/")[0]
        h["holm_p"] = pa
        h["confounded"] = abs(rates[arm] / rates["fifo"] - 1) > CONFOUND
        h["pass"] = pa < ALPHA and h["gm"] >= MIN_RATIO and h["guard_ok"]
        h["label"] = ("pass" if h["pass"] else "no pass") + (
            " (end-to-end effect on the twin: rate-confounded)" if h["confounded"] else "")
    cls = contrast(by["class"], by["edf"], by["fifo"])
    h1, h2, h4 = hs["H1 srpt/fifo"], hs["H2 edf/fifo"], hs[f"H4 mh/{best}"]
    outcome = []
    if (h1["pass"] or h2["pass"]) and not h4["pass"]:
        outcome.append("the simpler order is the result: " + ", ".join(
            a for a, h in (("srpt", h1), ("edf", h2)) if h["pass"]) + "; mh adds nothing over it")
    if cls["gm"] > 0 and abs(cls["gm"] - 1) <= CLASS_TIE:
        outcome.append("class ties edf (within 2%): the text credits class order")
    if not any(h["pass"] for h in hs.values()):
        outcome.append("no arm passes")
    return {"complete": True, "scorable": True, "compress": c, "best_of_edf_srpt": best, "medians": med,
            "contrasts": hs, "class_over_edf": {"gm": cls["gm"], "ci": cls["ci"]}, "rates_median": rates,
            "outcome": outcome}


def describe(runs: dict, kind: str, c: float, ks) -> dict:
    out = defaultdict(list)
    for (kd, cc, k, arm), r in runs.items():
        if kd == kind and cc == c and k in ks:
            if r["refuse"]:
                out[arm].append({"window": k, "refused": r["refuse"]})
                continue
            out[arm].append({key: r[key] for key in ("attainment", "met", "scored", "drops", "miss_prefill_tokens",
                                                     "ttft_p50", "ttft_p99", "busy_rate", "per_class")}
                            | {"window": k})
    return dict(out)


POWER_NOTE = ("the simulation puts a true 5% effect on all four contrasts and treats them as independent; H4 (mh over "
              "the better of edf and srpt) and the shared FIFO denominator make it optimistic for the first Holm step")


def score(roots: list[Path], draws: int = 10000, seed: int = 0, rerun_roots: list[Path] = (),
          slices: Path | None = None) -> dict:
    runs, replaced = collect(roots, rerun_roots)
    res = {"reruns": replaced, "error_counts": {v["dir"]: v.get("errors") for v in runs.values()},
           "aa": aa_gate(runs, slices), "band_0.1": band(runs, "aa", 0.1),
           "band_0.05": band(runs, "band", 0.05)}
    b1, b05 = res["band_0.1"], res["band_0.05"]
    primary, verdict = None, None
    for cell, b in ((0.1, b1), (0.05, b05)):  # 0.1 first; 0.05 only when 0.1 is decided and outside (no fallback
        if not b.get("complete"):             # is triggered by a refusal, review R2-2)
            verdict = f"band at {cell} not decided yet (runs missing)"
            break
        if b["inside"] is None:
            verdict = (f"cell {cell} not evaluable: its band runs are still refused after the 6.8 rerun"
                       if b["rerun_done"]
                       else f"band at {cell} not decided: rerun its refused runs under --rerun (6.8)")
            break
        if b["inside"]:
            primary = cell
            break
    else:
        verdict = "E5 not evaluable on the twin: FIFO outside [0.30, 0.85] in both cells"
    res["primary_cell"] = primary
    if verdict:
        res["verdict"] = verdict
    pb = {0.1: b1, 0.05: b05}.get(primary)
    if pb and pb.get("sd_log") is not None:  # L1: power from the primary cell's own band runs
        res["power"] = power(2 * pb["sd_log"], draws=draws, seed=seed) | {
            "from": "A/A patched FIFO at 0.1" if primary == 0.1 else "band runs at 0.05", "note": POWER_NOTE}
    if primary is not None:
        if not res["aa"].get("pass"):
            res["family"] = {"scorable": False, "refused": ["the A/A gate did not pass (12.7: a failure stops E5)"]
                             + res["aa"].get("refused", [])}
        else:
            res["family"] = family(runs, primary, slices)
        other = 0.05 if primary == 0.1 else 0.1
        res["secondary"] = describe(runs, "main", other, range(3))
        res["repeats"] = {"repeat": describe(runs, "rep", primary, [0]), "first": describe(runs, "main", primary, [0])}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rerun", type=Path, nargs="*", default=[], help="roots of 6.8 reruns (replace refused runs)")
    ap.add_argument("--slices", type=Path, help="the v3 slice directory, to check each run's scored count")
    a = ap.parse_args()
    res = score(a.roots, a.draws, a.seed, a.rerun, a.slices)
    txt = json.dumps(res, indent=1, default=str)
    if a.json:
        a.json.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
