#!/usr/bin/env python3
"""Recompute the report's numbers from this repository and compare them with the text of report/final/main.tex.

Every check names the string it expects in the report and recomputes the value from code and data in this
repository. The checks fall into three groups, printed in this order:

  A. Regenerated on CPU: arithmetic, the patch line counts, the unit-test count, and the simulator table (from the
     newest results/report_sim/<time>/cells.csv that `make sim` wrote, else from the shipped reference run).
  B. Recomputed from the shipped scored summaries of the GPU runs (results/): the order ratios and their intervals,
     the dead-work counts, the tail comparison and the wait medians.
  C. Read from shipped summary lines of the GPU runs (no recomputation is possible without the raw logs): the
     two-request experiment, the TTFT buckets and the binding share.

The numbers that need raw GPU logs, which this repository does not ship, are listed at the end as "not checked".
Exit status 0 when every check passes.

usage: uv run python -I scripts/check_numbers.py
"""
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proto" / "engine_shed"))
import e5_score as S  # noqa: E402  (the scorer's exact sign-flip interval)

# the report text and its figure sources (Figures 11 and 12 plot typed-in values)
SOURCES = [ROOT / "report/final/main.tex", *sorted((ROOT / "report/final/build/figsrc").glob("*.tex"))]
TEX = re.sub(r"\s+", " ", " ".join(p.read_text() for p in SOURCES))
FAILS = []


def check(name, got, want, text):
    """got: the recomputed value, rounded as the report rounds it; want: the value the report states; text: the
    string the report (or a figure source) must contain."""
    ok_val = got == want
    ok_txt = text in TEX
    status = "ok  " if ok_val and ok_txt else "FAIL"
    if status == "FAIL":
        FAILS.append(name)
    note = "" if ok_txt else f"   (report text not found: {text!r})"
    print(f"  {status} {name}: recomputed {got}, report {want}{note}")


def gm(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def part_a():
    print("A. Regenerated on CPU")
    check("KV of an 8K-token prompt, Llama-3.1-70B, BF16 (GB)", round(8192 * 320 * 1024 / 1e9, 2), 2.68, "2.68\\,GB")
    check("utility 1 s late at tau 2 s", round(math.exp(-0.5), 2), 0.61, "1\\,s late keeps 0.61")
    check("utility 10 s late at tau 2 s", round(math.exp(-5), 3), 0.007, "10\\,s late keeps 0.007")
    check("utility at the cap, e^-2", round(math.exp(-2), 3), 0.135, "e^{-2} = 0.135")

    patch = (ROOT / "proto/deadline/patches_1b38828_e13/0006-transfer-order-e13.patch").read_text().splitlines()
    added, removed, cur = {}, {}, None
    for ln in patch:
        if ln.startswith("diff --git"):
            cur = ln.split(" b/")[-1]
        elif ln.startswith("+") and not ln.startswith("+++"):
            added[cur] = added.get(cur, 0) + 1
        elif ln.startswith("-") and not ln.startswith("---"):
            removed[cur] = removed.get(cur, 0) + 1
    conn = next(k for k in added if k.endswith("mooncake/conn.py"))
    pre = next(k for k in added if k.endswith("disaggregation/prefill.py"))
    mod = next(k for k in added if k.endswith("disaggregation/transfer_order.py"))
    # 28 "+" lines and 1 "-" line in conn.py: 27 new lines plus one changed line
    check("patch: lines added to conn.py (new, changed)", (added[conn] - removed[conn], removed[conn]), (27, 1),
          "adds 27 lines to the connector (and changes one)")
    check("patch: lines added to prefill.py", added[pre], 11, "11 to the prefill scheduler")
    check("patch: lines of the order module", added[mod], 871, "one 871-line module")

    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                          "tests/test_transfer_order_e13.py"], cwd=ROOT, capture_output=True, text=True).stdout
    n = int(re.search(r"(\d+) tests? collected", out).group(1))
    check("unit tests of the order module (collected)", n, 130, "130 unit tests")

    runs = sorted(p for p in (ROOT / "results/report_sim").glob("2*/cells.csv"))
    src = runs[-1] if runs else ROOT / "results/report_sim/reference/cells.csv"
    rows = list(csv.DictReader(open(src)))
    print(f"  simulator cells: {src.relative_to(ROOT)}")
    if runs:
        ref_csv = ROOT / "results/report_sim/reference/cells.csv"
        ref = {(r["load"], r["arm"], r["window"]): r for r in csv.DictReader(open(ref_csv))}
        diff = sum(1 for r in rows if any(r[k] != ref[(r["load"], r["arm"], r["window"])][k] for k in r))
        check("simulator: cells that differ from the reference run", diff, 0, "In our simulator")
    by = {}
    for r in rows:
        by.setdefault((float(r["load"]), r["arm"]), []).append(r)
    heavy, light = sorted({k[0] for k in by})[0], sorted({k[0] for k in by})[1]

    def mean_v(load, arm):
        return statistics.mean(float(r["V_k1"]) for r in by[(load, arm)])

    def worst(load, arm):
        return max(float(r["late_max_s"]) for r in by[(load, arm)])

    def ratio(load, a, b):
        wa = {r["window"]: float(r["V_k1"]) for r in by[(load, a)]}
        wb = {r["window"]: float(r["V_k1"]) for r in by[(load, b)]}
        return gm([wa[w] / wb[w] for w in wa]), sum(wa[w] > wb[w] for w in wa)

    def pooled_on_time(load):
        rs = by[(load, "fifo")]
        return sum(float(r["V_k0"]) * int(r["scored"]) for r in rs) / sum(int(r["scored"]) for r in rs)

    check("simulator: FIFO pooled on-time share, heavier load", round(pooled_on_time(heavy), 3), 0.586, "58.6\\%")
    check("simulator: FIFO pooled on-time share, lighter load", round(pooled_on_time(light), 2), 0.75, "meets 75\\%")
    table = {"fifo": (0.764, 24.6), "edf": (0.860, 23.1), "demote_arr": (0.883, 50.5), "srpt": (0.920, 82.1),
             "hf_nocap": (0.930, 140.7), "srpt_cap": (0.912, 25.4), "hf": (0.914, 31.5)}
    text = {"fifo": "0.764 for FIFO", "edf": "0.860 for EDF", "demote_arr": "0.883 for demotion",
            "srpt": "82.1\\,s for SRPT", "hf_nocap": "140.7\\,s for hot-first", "srpt_cap": "srpt-cap 0.912",
            "hf": "Hot-first delivers 0.914"}
    for arm, (v, w) in table.items():
        check(f"simulator: mean utility of {arm} (heavier load)", round(mean_v(heavy, arm), 3), v, text[arm])
        check(f"simulator: worst lateness of {arm} (s, heavier load)", round(worst(heavy, arm), 1), w,
              f"({v:.3f},{w})")  # the point (utility, worst lateness) in Figure 12's source
    g, k = ratio(heavy, "hf", "demote_arr")
    check("simulator: hot-first / demotion, heavier load (gain, windows higher)", (round(g, 3), k), (1.035, 9),
          "gain over demotion is 3.5\\% (higher in 9 of 10 windows)")
    g, k = ratio(light, "hf", "demote_arr")
    check("simulator: hot-first / demotion, lighter load (gain, windows higher)", (round(g, 3), k), (1.037, 10),
          "3.7\\% at the lighter load (10 of 10)")
    check("simulator: hot-first / FIFO, heavier load", round(ratio(heavy, "hf", "fifo")[0], 3), 1.201, "20.1\\%")
    check("simulator: hot-first / FIFO, lighter load", round(ratio(light, "hf", "fifo")[0], 3), 1.094, "9.4\\%")
    check("simulator: hot-first / srpt-cap, heavier load", round(ratio(heavy, "hf", "srpt_cap")[0], 3), 1.002,
          "hot-first/srpt-cap 1.002 and 1.007")
    check("simulator: hot-first / srpt-cap, lighter load", round(ratio(light, "hf", "srpt_cap")[0], 3), 1.007,
          "hot-first/srpt-cap 1.002 and 1.007")
    check("simulator: price of the cap, heavier load", round(ratio(heavy, "hf_nocap", "hf")[0], 3), 1.019,
          "hot-first without cap/hot-first 1.019")
    check("simulator: price of the cap, lighter load", round(ratio(light, "hf_nocap", "hf")[0], 3), 1.001,
          "and 0.1\\% at the lighter one")
    check("simulator: cap cuts hot-first's worst lateness (x)", round(worst(heavy, "hf_nocap") / worst(heavy, "hf"), 1),
          4.5, "4.5$\\times$")
    check("simulator: SRPT's utility cost of the cap (%)",
          round(100 * (mean_v(heavy, "srpt") / mean_v(heavy, "srpt_cap") - 1), 1), 0.9, "0.9\\% of mean utility")


def part_b():
    print("B. Recomputed from the shipped scored summaries of the GPU runs")
    e9 = json.loads((ROOT / "results/engine_e5/v3/score/e9s.json").read_text())
    e5 = json.loads((ROOT / "results/engine_e5/v3/score/e5_primary.json").read_text())
    for name, c, want, n, text in (
            ("A100: demotion / FIFO", e9["reported"]["mh_reorder/fifo"], (1.082, 1.055, 1.110), 13,
             "1.082 [1.055, 1.110]"),
            ("A100: SRPT / FIFO", e5["family"]["contrasts"]["H1 srpt/fifo"], (1.042, 1.020, 1.064), 10,
             "1.042 [1.020, 1.064]"),
            ("A100: EDF / FIFO", e5["family"]["contrasts"]["H2 edf/fifo"], (1.007, 1.000, 1.014), 10,
             "1.007 [1.000, 1.014]")):
        x = c["log_ratios"]
        lo, hi = S.signflip_ci(x)
        got = (round(math.exp(sum(x) / len(x)), 3), round(lo, 3), round(hi, 3))
        check(f"{name}, geometric mean and 95% sign-flip interval", got, want, text)
        check(f"{name}, windows", len(x), n, "earlier 10-window run" if n == 10 else "scored on 13 windows")
    check("A100: SRPT's change for the longest class (points)",
          round(100 * e5["family"]["contrasts"]["H1 srpt/fifo"]["class_vs_fifo"]["very_long"], 1), -5.0,
          "class 5.0 points of on-time share")
    pool = e9["family"]["pooled"]
    check("A100: FIFO on-time share (14 windows, pooled)", round(pool["fifo"]["on_time"], 2), 0.58,
          "FIFO meets 58\\% of deadlines")
    check("A100: requests demotion dropped (module, engine)",
          (pool["mh_reorder"]["failed_module"], pool["mh_reorder"]["failed_engine"]), (0.0, 0.0), "drops no request")
    check("A100: share of requests in the low-priority queue", round(pool["mh_reorder"]["victims"]["victim_share"], 2),
          0.34, "held 34\\% of requests")

    m = json.loads((ROOT / "results/exploratory/e9_mech/e9_mech.json").read_text())
    g = m["q2_pooled"]["groups"]
    check("A100 dead work: rescued requests covered (of n)", (g["fifo_missed_reorder_met"]["sufficient"],
                                                              g["fifo_missed_reorder_met"]["n"]), (99, 143),
          "For 99 of the 143 requests")
    check("A100 dead work: rescued share (%)", round(100 * 99 / 143), 69, "(69\\%)")
    check("A100 dead work: missed under both (of n)", (g["missed_both"]["sufficient"], g["missed_both"]["n"]),
          (154, 1008), "154 of 1,008 (15\\%)")
    check("A100 dead work: windows", sum(not v["refused"] for v in m["q2"].values()), 13, "13 windows, measured after")

    runs = json.loads((ROOT / "results/engine_e13/score/e13.json").read_text())["runs"]

    def val(x):
        return math.inf if x in ("inf", None) else float(x)
    s = [val(runs[f"e{w}_srpt_cap"]["p99_with_failures"]) for w in range(36)]
    c = [val(runs[f"e{w}_cascade"]["p99_with_failures"]) for w in range(36)]
    wins = sum(a < b for a, b in zip(s, c, strict=True))
    ratios = [a / b for a, b in zip(s, c, strict=True) if math.isfinite(a) and math.isfinite(b)]
    check("A30 tail: srpt-cap p99 below least-late-first (segments of 36)", wins, 31, "in 31 of 36 segments")
    check("A30 tail: segments where both are finite", len(ratios), 30, "over the 30 segments")
    check("A30 tail: median ratio", round(statistics.median(ratios), 2), 0.62, "the median ratio is 0.62")

    j = json.loads((ROOT / "results/engine_e0/diag/L0_stock_c0.1/c0.1.join.json").read_text())
    w = {True: [], False: []}
    for r in j:
        if r["kv_landed"] is not None and r["fwd_end"] is not None:
            w[r["met"]].append(r["kv_landed"] - r["fwd_end"])
    check("A100 stock: median wait, missed (s)", round(statistics.median(w[False]), 1), 8.8, "8.8\\,s for")
    check("A100 stock: median wait, met (s)", round(statistics.median(w[True]), 2), 0.34, "0.34\\,s for")
    check("A100 stock: missed requests", len(w[False]), 303, "303 missed requests")


def part_c():
    print("C. Read from shipped summary lines of the GPU runs")
    line = (ROOT / "results/engine_e0/diag/pairs_summary.txt").read_text().split(" ", 1)[1]
    p = json.loads(line)
    check("A100 pair: TTFT of the 1,024-token request after the 30,720-token one (s)", round(p["ttft_Y"], 2), 4.47,
          "TTFT of 4.47\\,s")
    check("A100 pair: TTFT alone (s)", round(p["ttft_Y_solo"], 2), 0.14, "against 0.14\\,s alone")
    check("A100 pair: wait from own prefill end to first KV send (s)", round(p["handoff_wait_Y"], 2), 1.25,
          "1.25\\,s of it")
    b = json.loads((ROOT / "results/engine_e0/diag/buckets_diag.txt").read_text())
    check("A100 buckets: missed requests", b["missed"], 303, "303 missed requests")
    check("A100 buckets: share from own prefill end to KV landed (%)", round(100 * b["share_of_missed_ttft"]["b3"], 1),
          72.9, "72.9\\%")
    k = json.loads((ROOT / "results/engine_e13/calib/binding_share.json").read_text())
    check("A30: send decisions with two or more ready requests (%)", round(100 * k["nready_share_ge2"]), 63,
          "63\\% of 2,262 send decisions")
    check("A30: send decisions", k["picks"], 2262, "2,262 send decisions")


NOT_CHECKED = [
    ("948 of 1,366 cross-class pairs (69.4%)",
     "analysis/exploratory/e9_decay_rescore.py on the raw A100 demotion logs"),
    ("66% against 10% for requests 0 to 1 s late", "a stratified count over the raw A100 logs (one-off analysis)"),
    ("84% of the wait the send worker was busy with other requests", "a one-off analysis of the stock A100 run's "
     "per-chunk log; the script is not in this repository"),
    ("about 90% of TTFT waiting for decode memory, 2.5% in the send queue",
     "one exploratory run with prefill and decode on separate hosts; not part of this repository"),
]


def main():
    part_a()
    part_b()
    part_c()
    print("Not checked here (need the raw GPU logs):")
    for claim, how in NOT_CHECKED:
        print(f"  - {claim}: {how}")
    print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all checks passed'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
