#!/usr/bin/env python3
"""Cut the full outputs behind the submitted report's A30 utilities, Azure result and A100 utility re-score down to
small summaries under results/. Companion to scripts/trim_scores.py; it changes no value and records the sha256 of
each full input. It needs the full scorer outputs and, for --e9-runs, the raw A100 demotion runs (README, section
"GPU reproduction").

  --e13 E13.json            full e13_score.py output (two A30 hosts, tool-agent trace)
                            -> results/engine_e13/score/e13_utility.json: per window and order, mean utility (k = 1),
                               scored requests and failures
  --e14 E14.json            full e14_score.py output (two A30 hosts, Azure 2023 conversation trace)
                            -> results/engine_e14/score/e14.json: the per-order outcomes and the paired tests
  --e9s E9S.json --e9-runs ROOT
                            full e9s_score.py output and the directory its run paths are relative to
                            -> results/exploratory/e9_decay/e9_decay.json: per window, mean utility at k = 0 (deadline
                               met) and k = 1 for FIFO, abort (fifo_late) and demotion (mh_reorder), computed with
                               analysis/exploratory/e9_decay_rescore.py's value() and load_recs()

usage: python scripts/trim_scores_final.py [--e13 E13.json] [--e14 E14.json] [--e9s E9S.json --e9-runs ROOT]
           [--out results]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    print("wrote", path)


E13_ARMS = ("fifo", "demote", "cascade", "srpt_cap", "hf", "niyama", "capdrop")
TEST_KEYS = ("F_fail_windows", "T1_sign", "V1_ratio", "failed", "reading", "windows")


def trim_e13(src, out):
    e = json.loads(src.read_text())
    runs = {f"e{w}_{a}": {"V_k1": e["runs"][f"e{w}_{a}"]["V"]["1.0"], "scored": e["runs"][f"e{w}_{a}"]["scored"],
                          "failures": e["runs"][f"e{w}_{a}"]["failures"]}
            for w in range(36) for a in E13_ARMS}
    per_arm = {a: {"mean_V_k1": e["reported"]["per_arm"][a]["mean_V"]["1.0"],
                   "scored": e["reported"]["per_arm"][a]["scored"],
                   "failures": e["reported"]["per_arm"][a]["failures"]} for a in E13_ARMS}
    dump(out / "engine_e13/score/e13_utility.json", {"label": e["label"], "trimmed_from_sha256": sha(src),
                                                     "runs": runs, "scorer_per_arm": per_arm})


def trim_e14(src, out):
    e = json.loads(src.read_text())
    keep_arm = ("runs", "mean_V1", "mean_on_time", "failure_windows", "failures_by_cause")
    dump(out / "engine_e14/score/e14.json", {
        "label": e["label"], "plan": e["plan"], "trimmed_from_sha256": sha(src), "headline": e["headline"],
        "per_arm": {a: {k: v[k] for k in keep_arm} for a, v in e["per_arm"].items()},
        "primary": {"pair": e["primary"]["pair"], **{k: e["primary"][k] for k in TEST_KEYS}},
        "reference": {p: {"pair": c["pair"], **{k: c[k] for k in TEST_KEYS}} for p, c in e["reference"].items()}})


def trim_e9_decay(src, runs_root, out):
    sys.path.insert(0, str(ROOT / "analysis" / "exploratory"))
    import e9_decay_rescore as D  # noqa: PLC0415  (value and load_recs, unchanged)
    import numpy as np  # noqa: PLC0415
    sj = json.loads(src.read_text())
    wins = sj["family"]["windows"]
    cells = {}
    for w in wins:
        for a in ("fifo", "fifo_late", "mh_reorder"):
            st = sj["runs"][f"{w}_{a}"]
            recs = D.load_recs(runs_root / st["dir"])
            assert (sum(D.value(r, 0) for r in recs), len(recs)) == (st["met"], st["scored"])
            cells[f"{w}_{a}"] = {"refused": bool(st["refuse"]), "scored": len(recs),
                                 "V_k0": float(np.mean([D.value(r, 0) for r in recs])),
                                 "V_k1": float(np.mean([D.value(r, 1) for r in recs]))}
    dump(out / "exploratory/e9_decay/e9_decay.json", {
        "label": "hardware, A100, exploratory re-score after the runs", "trimmed_from_sha256": sha(src),
        "windows": wins, "runs": cells})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e13", type=Path)
    ap.add_argument("--e14", type=Path)
    ap.add_argument("--e9s", type=Path)
    ap.add_argument("--e9-runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    if a.e13:
        trim_e13(a.e13, a.out)
    if a.e14:
        trim_e14(a.e14, a.out)
    if a.e9s:
        trim_e9_decay(a.e9s, a.e9_runs, a.out)


if __name__ == "__main__":
    main()
