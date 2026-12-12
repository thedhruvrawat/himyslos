#!/usr/bin/env python3
"""Recompute the report's numbers from this repository and compare them with the text of the submitted report.

The report is report/final/main.pdf, the PDF submitted for CSE 589. Its LaTeX source is not in this repository, so
the checks read report/final/main.txt, the text of that PDF, and first confirm the PDF's sha256.

Every check names the string it expects in the report and recomputes the value from code and data in this
repository. The checks fall into three groups, printed in this order:

  A. Regenerated on CPU: the simulator results (from the newest results/report_sim/<time>/cells.csv that `make sim`
     wrote, else from the shipped reference run).
  B. Recomputed from the shipped scored summaries of the GPU runs (results/): the order ratios and their intervals,
     the dead-work counts, the tail comparison and the wait medians.
  C. Read from shipped summary lines of the GPU runs (no recomputation is possible without the raw logs): the
     two-request experiment and the TTFT buckets.

The numbers that need raw GPU logs, which this repository does not ship, are listed at the end as "not checked".
Exit status 0 when every check passes.

usage: uv run python -I scripts/check_numbers.py
"""
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proto" / "engine_shed"))
import e5_score as S  # noqa: E402  (the scorer's exact sign-flip interval)

# the submitted PDF and its text (figure labels included), whitespace collapsed
PDF = ROOT / "report/final/main.pdf"
PDF_SHA256 = "dbe3e675cabcd10a3fd8f694aa8878167e006bcf42580d5297b89efa70115f47"
TEX = re.sub(r"\s+", " ", (ROOT / "report/final/main.txt").read_text())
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
    runs = sorted(p for p in (ROOT / "results/report_sim").glob("2*/cells.csv"))
    src = runs[-1] if runs else ROOT / "results/report_sim/reference/cells.csv"
    rows = list(csv.DictReader(open(src)))
    print(f"  simulator cells: {src.relative_to(ROOT)}")
    if runs:
        ref_csv = ROOT / "results/report_sim/reference/cells.csv"
        ref = {(r["load"], r["arm"], r["window"]): r for r in csv.DictReader(open(ref_csv))}
        diff = sum(1 for r in rows if any(r[k] != ref[(r["load"], r["arm"], r["window"])][k] for k in r))
        check("simulator: cells that differ from the reference run", diff, 0, "Our discrete-event simulator")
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

    check("simulator: FIFO pooled on-time share, heavier load", round(pooled_on_time(heavy), 3), 0.586,
          "FIFO met 58.6% of deadlines")
    check("simulator: FIFO pooled on-time share, lighter load", round(pooled_on_time(light), 2), 0.75,
          "75% at the lighter load")
    for arm, v, text in (("fifo", 0.764, "0.764 for FIFO"), ("edf", 0.860, "0.764 0.860 0.883 0.912 0.914"),
                         ("demote_arr", 0.883, "0.883 for demotion"), ("srpt_cap", 0.912, "0.912 for SRPT-Cap"),
                         ("hf", 0.914, "0.914 for Hot-First")):
        check(f"simulator: mean utility of {arm} (heavier load)", round(mean_v(heavy, arm), 3), v, text)
    check("simulator: worst lateness, hot-first without and with the cap (s)",
          (round(worst(heavy, "hf_nocap"), 1), round(worst(heavy, "hf"), 1)), (140.7, 31.5), "from 140.7 to 31.5 s")
    check("simulator: worst lateness, SRPT without and with the cap (s)",
          (round(worst(heavy, "srpt"), 1), round(worst(heavy, "srpt_cap"), 1)), (82.1, 25.4), "from 82.1 to 25.4 s")
    check("simulator: worst lateness of demotion (s)", round(worst(heavy, "demote_arr"), 1), 50.5,
          "worst miss was 50.5 s")
    # the text subtracts the rounded values 25.4 and 24.6; the unrounded difference rounds to 0.9
    check("simulator: srpt-cap's worst lateness above FIFO's (s, from the rounded values)",
          round(round(worst(heavy, "srpt_cap"), 1) - round(worst(heavy, "fifo"), 1), 1), 0.8, "within 0.8 s of FIFO")
    check("simulator: hot-first / demotion, heavier and lighter load",
          (round(ratio(heavy, "hf", "demote_arr")[0], 3), round(ratio(light, "hf", "demote_arr")[0], 3)),
          (1.035, 1.037), "3.5% at the heavier load and 3.7% at the lighter load")
    check("simulator: hot-first / FIFO, heavier and lighter load",
          (round(ratio(heavy, "hf", "fifo")[0], 3), round(ratio(light, "hf", "fifo")[0], 3)), (1.201, 1.094),
          "Hot-First gained 20.1% and 9.4%")
    check("simulator: hot-first / srpt-cap below 1.01 at both loads",
          all(ratio(x, "hf", "srpt_cap")[0] < 1.01 for x in (heavy, light)), True,
          "At both loads SRPT-Cap came within 1% of Hot-First")
    check("simulator: price of the cap for hot-first, heavier load", round(ratio(heavy, "hf_nocap", "hf")[0], 3),
          1.019, "at a cost of 1.9% in mean utility")
    check("simulator: cap cuts hot-first's worst lateness (x)", round(worst(heavy, "hf_nocap") / worst(heavy, "hf"), 1),
          4.5, "the cap: 4.5× shorter worst")
    check("simulator: SRPT's utility cost of the cap (%)",
          round(100 * (mean_v(heavy, "srpt") / mean_v(heavy, "srpt_cap") - 1), 1), 0.9, "mean utility by 0.9%")
    wd = {r["window"]: float(r["V_k0"]) for r in by[(heavy, "demote_arr")]}
    wf = {r["window"]: float(r["V_k0"]) for r in by[(heavy, "fifo")]}
    check("simulator: demotion / FIFO, deadlines met (heavier load)", round(gm([wd[w] / wf[w] for w in wd]), 2), 1.44,
          "Demotion met 1.44× as many deadlines as FIFO in simulation")


def part_b():
    print("B. Recomputed from the shipped scored summaries of the GPU runs")
    e9 = json.loads((ROOT / "results/engine_e5/v3/score/e9s.json").read_text())
    e5 = json.loads((ROOT / "results/engine_e5/v3/score/e5_primary.json").read_text())
    for name, c, want, n, text in (
            ("A100: demotion / FIFO", e9["reported"]["mh_reorder/fifo"], (1.082, 1.055, 1.110), 13,
             "(ratio 1.082, interval [1.055, 1.110])"),
            ("A100: SRPT / FIFO", e5["family"]["contrasts"]["H1 srpt/fifo"], (1.042, 1.020, 1.064), 10,
             "1.042 for SRPT ([1.020, 1.064])"),
            ("A100: EDF / FIFO", e5["family"]["contrasts"]["H2 edf/fifo"], (1.007, 1.000, 1.014), 10,
             "1.007 for EDF ([1.000, 1.014])")):
        x = c["log_ratios"]
        lo, hi = S.signflip_ci(x)
        got = (round(math.exp(sum(x) / len(x)), 3), round(lo, 3), round(hi, 3))
        check(f"{name}, geometric mean and 95% sign-flip interval", got, want, text)
        check(f"{name}, windows", len(x), n, "earlier ten-window experiment" if n == 10 else "Across 13 windows")
    check("A100: SRPT's change for the longest class (points)",
          round(100 * e5["family"]["contrasts"]["H1 srpt/fifo"]["class_vs_fifo"]["very_long"], 1), -5.0,
          "fell by 5.0 percentage points")
    pool = e9["family"]["pooled"]
    check("A100: FIFO on-time share (14 windows, pooled)", round(pool["fifo"]["on_time"], 2), 0.58,
          "Patched FIFO met 58% of deadlines")
    check("A100: requests demotion dropped (module, engine)",
          (pool["mh_reorder"]["failed_module"], pool["mh_reorder"]["failed_engine"]), (0.0, 0.0),
          "without dropping a request")


    m = json.loads((ROOT / "results/exploratory/e9_mech/e9_mech.json").read_text())
    g = m["q2_pooled"]["groups"]
    check("A100 dead work: rescued requests covered (of n)", (g["fifo_missed_reorder_met"]["sufficient"],
                                                              g["fifo_missed_reorder_met"]["n"]), (99, 143),
          "lateness for 99 of the 143 misses")
    check("A100 dead work: missed under both (of n)", (g["missed_both"]["sufficient"], g["missed_both"]["n"]),
          (154, 1008), "154 of the 1,008")


    runs = json.loads((ROOT / "results/engine_e13/score/e13.json").read_text())["runs"]

    def val(x):
        return math.inf if x in ("inf", None) else float(x)
    s = [val(runs[f"e{w}_srpt_cap"]["p99_with_failures"]) for w in range(36)]
    c = [val(runs[f"e{w}_cascade"]["p99_with_failures"]) for w in range(36)]
    wins = sum(a < b for a, b in zip(s, c, strict=True))
    ratios = [a / b for a, b in zip(s, c, strict=True) if math.isfinite(a) and math.isfinite(b)]
    check("A30 tail: srpt-cap p99 below least-late-first (segments of 36)", wins, 31, "31 of 36 below the diagonal")
    check("A30 tail: segments where both are finite", len(ratios), 30, "median ratio 0.62 (30 finite pairs)")
    check("A30 tail: segments where the p99 is a failure (srpt-cap, least-late-first)",
          (sum(not math.isfinite(a) for a in s), sum(not math.isfinite(b) for b in c)), (5, 1),
          "srpt-cap p99 is a failure (5)")
    check("A30 tail: median ratio", round(statistics.median(ratios), 2), 0.62, "median ratio 0.62 (30 finite pairs)")

    j = json.loads((ROOT / "results/engine_e0/diag/L0_stock_c0.1/c0.1.join.json").read_text())
    w = {True: [], False: []}
    for r in j:
        if r["kv_landed"] is not None and r["fwd_end"] is not None:
            w[r["met"]].append(r["kv_landed"] - r["fwd_end"])
    check("A100 stock: median wait, missed (s)", round(statistics.median(w[False]), 1), 8.8,
          "The median interval was 8.8 s for requests")
    check("A100 stock: median wait, met (s)", round(statistics.median(w[True]), 2), 0.34,
          "0.34 s for those that met them")
    check("A100 stock: missed requests", len(w[False]), 303, "For the 303 requests that missed")


def part_c():
    print("C. Read from shipped summary lines of the GPU runs")
    line = (ROOT / "results/engine_e0/diag/pairs_summary.txt").read_text().split(" ", 1)[1]
    p = json.loads(line)
    check("A100 pair: TTFT of the 1,024-token request after the 30,720-token one (s)", round(p["ttft_Y"], 2), 4.47,
          "0.14 s in isolation and 4.47 s when submitted")
    check("A100 pair: TTFT alone (s)", round(p["ttft_Y_solo"], 2), 0.14, "TTFT of 0.14 s in isolation")
    check("A100 pair: wait from own prefill end to first KV send (s)", round(p["handoff_wait_Y"], 2), 1.25,
          "spent 1.25 s between")
    b = json.loads((ROOT / "results/engine_e0/diag/buckets_diag.txt").read_text())
    check("A100 buckets: missed requests", b["missed"], 303, "For the 303 requests that missed")
    check("A100 buckets: share from own prefill end to KV landed (%)", round(100 * b["share_of_missed_ttft"]["b3"], 1),
          72.9, "accounted for 72.9% of aggregate TTFT")



def part_d():
    print("D. Recomputed from the summaries behind Sections 6.1 (utility), 6.3 and 7 (scripts/trim_scores_final.py)")
    u = json.loads((ROOT / "results/engine_e13/score/e13_utility.json").read_text())["runs"]

    def mean_u(arm):
        return statistics.mean(u[f"e{w}_{arm}"]["V_k1"] for w in range(36))
    got = tuple(round(mean_u(a), 3) for a in ("cascade", "hf", "demote", "srpt_cap", "niyama", "fifo"))
    check("A30: mean utility over 36 windows (least-late, hot-first, demotion, srpt-cap, Niyama, FIFO)", got,
          (0.618, 0.579, 0.572, 0.571, 0.569, 0.551), "retained requests (0.618)")
    check("A30: the same, as listed in the text", got[1:],
          (0.579, 0.572, 0.571, 0.569, 0.551),
          "Hot-First scored 0.579, demotion 0.572, SRPT-Cap 0.571, the Niyama rule 0.569, and FIFO 0.551")
    cd = [u[f"e{w}_capdrop"] for w in range(36)]
    check("A30: capped drop, mean utility and failed share (%)",
          (round(mean_u("capdrop"), 3), round(100 * sum(sum(r["failures"].values()) for r in cd)
                                               / sum(r["scored"] for r in cd), 1)),
          (0.691, 18.8), "mean utility of 0.691 while 18.8% of requests failed")

    e = json.loads((ROOT / "results/engine_e14/score/e14.json").read_text())
    t1, ff = e["primary"]["T1_sign"], e["primary"]["F_fail_windows"]
    check("Azure: windows", len(e["primary"]["windows"]), 93, "We tested this observation on 93 windows")
    check("Azure: srpt-cap p99 lower, higher (windows)", (t1["wins"], t1["losses"]), (56, 19),
          "lateness in 56 windows and higher lateness in 19")
    check("Azure: failure windows, srpt-cap and least-late-first",
          (ff["both"] + ff["only_a"], ff["both"] + ff["only_b"]), (17, 3),
          "17 windows contained failures under SRPT-Cap, compared with three under least-late-first")
    r = e["reference"]["srpt_cap/fifo"]["T1_sign"]
    check("Azure: FIFO's p99 lower than srpt-cap's in more windows than not (FIFO lower, srpt-cap lower)",
          r["losses"] > r["wins"], True, "Across all 93 windows, FIFO also had lower tail lateness than SRPT-Cap")
    print(f"  info Azure: srpt-cap / least-late-first utility ratio {e['primary']['V1_ratio']['gm']:.3f}, a cost of "
          f"{100 * (1 - e['primary']['V1_ratio']['gm']):.1f}% (in the scorer's headline, not in the report)")

    pq = ROOT / "traces/processed/azure2023_conv.parquet"
    if pq.exists():  # after `make traces-azure`
        sys.path.insert(0, str(ROOT / "sim"))
        import e14_plan  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415
        cuts = e14_plan.cut_points(pd.read_parquet(pq, columns=["input_tokens"])["input_tokens"].to_numpy())
        ok = cuts == (1314, 4090)
        if not ok:
            FAILS.append("Azure class cut-offs")
        print(f"  {'ok  ' if ok else 'FAIL'} Azure class cut-offs (tokens; used to cut the Azure windows, not in "
              f"the report): recomputed {cuts}, expected (1314, 4090)")
    else:
        print("  skip Azure class cut-offs 1,314 and 4,090 tokens: run `make traces-azure` first")

    q4 = (ROOT / "results/exploratory/e13_diag/q4_headroom.txt").read_text()
    sh = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w+)\s+congested8: .* entry ([\d.]+)$", q4, re.M)}
    never_drop = [sh[a] for a in ("fifo", "demote", "cascade", "srpt_cap", "hf", "niyama")]
    check("A30 (exploratory): share of lateness before prefill, congested windows, range over never-drop orders (%)",
          (round(100 * min(never_drop)), round(100 * max(never_drop))), (50, 66),
          "50–66% of lateness accrued before prefill began")

    d = json.loads((ROOT / "results/exploratory/e9_decay/e9_decay.json").read_text())
    runs = d["runs"]

    def contrast(a, k):
        ws = [w for w in d["windows"] if not runs[f"{w}_{a}"]["refused"] and not runs[f"{w}_fifo"]["refused"]]
        x = [math.log(runs[f"{w}_{a}"][k] / runs[f"{w}_fifo"][k]) for w in ws]
        lo, hi = S.signflip_ci(x)
        return round(math.exp(sum(x) / len(x)), 3), round(lo, 3), round(hi, 3), len(x)
    ab0, ab1 = contrast("fifo_late", "V_k0"), contrast("fifo_late", "V_k1")
    check("A100: abort / FIFO, deadlines met (gm, CI, windows)", ab0, (1.137, 1.098, 1.179, 14),
          "line ratio of 1.137 ([1.098, 1.179])")
    check("A100: abort / FIFO, utility", ab1[:3], (0.929, 0.903, 0.955),
          "a utility ratio of 0.929 ([0.903, 0.955])")
    check("A100: abort, more deadlines (%), less utility (%), windows",
          (round(100 * (ab0[0] - 1), 1), round(100 * (1 - ab1[0]), 1), ab0[3]), (13.7, 7.1, 14),
          "In a separate 14-window comparison, aborting overdue transfers met 13.7% more deadlines than FIFO but "
          "reduced utility by 7.1%")
    check("A100: demotion / FIFO, utility (gm, CI, windows)", contrast("mh_reorder", "V_k1"), (1.018, 1.003, 1.033, 13),
          "The utility ratio for demotion was 1.018 ([1.003, 1.033])")
    check("A100: demotion utility +1.8%", round(100 * (contrast("mh_reorder", "V_k1")[0] - 1), 1), 1.8,
          "Demotion improved mean utility by 1.8% over FIFO")


NOT_CHECKED = [
    ("66% against 10% for requests at most 1 s late (Appendix A)",
     "a stratified count over the raw A100 logs; lab-only, not shipped"),
    ("the worker spent 84% of the interval sending data for other requests (Section 2)",
     "a one-off analysis of the stock A100 run's per-chunk log; the script was not kept. The shipped "
     "buckets_diag.txt reports 0.89 for a different window (wait to the last chunk's start)"),
]


def main():
    got = hashlib.sha256(PDF.read_bytes()).hexdigest()
    check("report/final/main.pdf is the submitted PDF (sha256)", got[:12], PDF_SHA256[:12], "How I Met Your SLOs")
    part_a()
    part_b()
    part_c()
    part_d()
    print("Not checked here (lab-only, not shipped):")
    for claim, how in NOT_CHECKED:
        print(f"  - {claim}: {how}")
    print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all checks passed'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
