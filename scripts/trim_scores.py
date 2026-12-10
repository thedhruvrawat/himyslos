#!/usr/bin/env python3
"""Cut the full scorer outputs of the GPU runs down to the small summaries shipped under results/.

The full outputs hold per-run directories, host names and arms that the report does not use. This script keeps only
the fields that the report's figures and numbers read, and records the sha256 of each full file it read. It changes
no value. It needs the full outputs, which come from the GPU steps in the README (section "GPU reproduction").

usage: python scripts/trim_scores.py --e9s E9S.json --e5 E5_PRIMARY.json --mech E9_MECH.json --e13 E13.json \
           --join C0.1.JOIN.JSON --pairs PAIRS_SUMMARY.TXT --buckets BUCKETS_DIAG.TXT --calib CALIB_LOG.JSONL \
           [--out results]
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    for k in ("e9s", "e5", "mech", "e13", "join", "pairs", "buckets", "calib"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    o = a.out

    # A100, demotion against FIFO (13 windows): the contrast, and the pooled outcome of both orders.
    e9 = json.loads(a.e9s.read_text())
    keep_pool = ("on_time", "served", "failed_module", "failed_engine", "late_tail", "victims")
    dump(o / "engine_e5/v3/score/e9s.json", {
        "label": e9["label"], "trimmed_from_sha256": sha(a.e9s),
        "reported": {"mh_reorder/fifo": e9["reported"]["mh_reorder/fifo"]},
        "family": {"pooled": {k: {f: e9["family"]["pooled"][k][f] for f in keep_pool if f in e9["family"]["pooled"][k]}
                              for k in ("fifo", "mh_reorder")}}})

    # A100, SRPT and EDF against FIFO (10 windows, earlier run).
    e5 = json.loads(a.e5.read_text())
    keep_c = ("log_ratios", "clipped", "class_vs_fifo", "gm", "p", "ci", "holm_p")
    dump(o / "engine_e5/v3/score/e5_primary.json", {
        "label": "hardware", "trimmed_from_sha256": sha(a.e5),
        "family": {"contrasts": {k: {f: e5["family"]["contrasts"][k][f] for f in keep_c}
                                 for k in ("H1 srpt/fifo", "H2 edf/fifo")}}})

    # A100, dead work on FIFO's timeline (13 windows with a scored demotion run).
    m = json.loads(a.mech.read_text())
    dump(o / "exploratory/e9_mech/e9_mech.json", {
        "label": m["label"], "trimmed_from_sha256": sha(a.mech),
        "q2": {w: {"refused": bool(v.get("refused"))} for w, v in m["q2"].items()},
        "q2_pooled": m["q2_pooled"]})

    # A30, per-segment p99 lateness of srpt-cap and the least-late-first tier (36 segments).
    e = json.loads(a.e13.read_text())
    runs = {f"e{w}_{arm}": {"p99_with_failures": e["runs"][f"e{w}_{arm}"]["p99_with_failures"]}
            for w in range(36) for arm in ("srpt_cap", "cascade")}
    dump(o / "engine_e13/score/e13.json", {"label": e["label"], "trimmed_from_sha256": sha(a.e13), "runs": runs})

    # A30, share of send decisions with two or more ready requests (FIFO calibration runs on one host).
    rows = [json.loads(x) for x in a.calib.read_text().splitlines() if x.strip()]
    r = next(x for x in rows if "nready_share_ge2" in x)
    dump(o / "engine_e13/calib/binding_share.json", {
        "label": "hardware", "trimmed_from_sha256": sha(a.calib),
        **{k: r[k] for k in ("compress", "picks", "nready_share_ge2")}})

    # A100, stock SGLang: per-request wait from own prefill end to KV landed (one run at compression 0.1).
    j = json.loads(a.join.read_text())
    dump(o / "engine_e0/diag/L0_stock_c0.1/c0.1.join.json",
         [{k: x.get(k) for k in ("name", "fwd_end", "kv_landed", "met")} for x in j])

    # A100, stock SGLang: the two-request experiment and the TTFT buckets of missed requests.
    pair = [ln for ln in a.pairs.read_text().splitlines() if ln.startswith("s0_stock ") and "pair_30720_1024_0.2" in ln]
    buck = [ln for ln in a.buckets.read_text().splitlines() if '"dir": "L0_stock_c0.1"' in ln]
    assert len(pair) == 1 and len(buck) == 1
    for name, line in (("pairs_summary.txt", pair[0]), ("buckets_diag.txt", buck[0])):
        p = o / "engine_e0/diag" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(line + "\n")
        print("wrote", p)


if __name__ == "__main__":
    main()
