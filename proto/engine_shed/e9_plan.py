#!/usr/bin/env python3
"""E9 alternative S run plan (DESIGN_ENGINE_SHED "E9 alternative S", S.5 and S.6; D334, D336 I1 and I6). Shaped like
e5c_plan.py. Proof of concept, not yet reviewed.

Slices (conversation trace, compress 0.1, each with 6 trace seconds of unscored warm-up before its window):
  primary  w_k = E5 v3's own slice files v3/c0.1_w<k>.jsonl, trace [1800 + 60k, 1860 + 60k), k = 0 to 9, not re-cut,
           so E9's fifo replays exactly E5's requests (D336 ruling 2, for I6's drift check); each must match its
           pinned SHA256 (W_SHA256, from E5 v3's SHA256SUMS). Labeled "not fresh" (S.5)
  desc     d_k = E5d's window positions, trace [3258 + 66k, 3318 + 66k), k = 0 to 3 (e5d_plan.slice_args), cut into
           e9s/; no arm has run them, so they are fresh. Each joins the family when complete (D337 N8)
Arms: fifo, mh_opt, mh_scav, mh_reorder (D336 I1: mh_scav at SCAV_G = inf; edf_late stays in the module but leaves
the run order), fifo_late (amendment A1, D343: fifo plus the late abort, late shedding) and fifo_mh (D344: fifo's
send order plus mh_opt's walk, predictive shedding), interleaved within each window and rotated by window (k mod 6;
E5c's rule with six arms). Each run is one
fresh server pair (run_e5.sh). Run names e9s_c0.1_<w|d><k>_<arm>, under the run root v3_e9s.
Phases (one run_e9.sh call each, which checks v1.0's settings and then runs run_e5.sh; in this order): primary, then
desc. The cut order (D344 item 6; it replaces D343's, S.6 v1.0's and D336's) if time runs short, by `--cut N`
(cumulative; N = 0, no cut, is the default):
  1. fifo_mh's d runs (`items desc --cut 1`);
  2. mh_reorder's d runs (`items desc --cut 2`);
  3. fifo_late's d runs (`items desc --cut 3`);
  4. the family arms' d runs, one window at a time from d3 down: drop that window's items from the end of the
     `--cut 3` list (by hand; `items desc --cut 4` or more is refused);
  5. fifo_mh's w runs (`items primary --cut 5`);
  6. mh_reorder's w runs (`items primary --cut 6`).
A cut drops an arm and keeps the other arms' order; `items primary` with N below 5 is the full list. fifo_late's w runs
and fifo, mh_opt and mh_scav on w0 to w9 are never cut. With step 5 or 6 cut, the readings that need that arm are
void (D344).
The stored run order (D336 I6): `slices` writes OUTDIR/e9s/run_order.json, one entry per window with its slice, the
slice's sha256 and the arms in run order; the scorer checks the runs against it.

usage: python e9_plan.py slices OUTDIR    check the 10 w slices in OUTDIR/v3/, cut the 4 d slices into OUTDIR/e9s/,
                                          and write OUTDIR/e9s/run_order.json
                                          (OUTDIR = run_e5.sh's $S/e5, so items' e9s/... paths resolve)
       python e9_plan.py items primary|desc [--cut N]
       python e9_plan.py counts OUTDIR    the slices' scored counts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_v3_plan as V  # noqa: E402
import e5d_plan as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("fifo", "mh_opt", "mh_scav", "mh_reorder", "fifo_late", "fifo_mh")
C = 0.1
WARMUP_TRACE_S = 6.0
WINDOWS = {"w": 10, "d": 4}
PHASES = {"primary": "w", "desc": "d"}
FAMILY_ARMS = ("fifo", "mh_opt", "mh_scav")  # never cut on w (D344)
CUT_DESC = {1: "fifo_mh", 2: "mh_reorder", 3: "fifo_late"}  # D344 item 6, steps 1 to 3
CUT_PRIMARY = {5: "fifo_mh", 6: "mh_reorder"}  # steps 5 and 6
W_SHA256 = {  # E5 v3's slices at 0.1 (results/engine_e5/v3/slices_d59f34a/SHA256SUMS; D336 ruling 2)
    0: "40b13142b4633c741ba349f956db9cb8089d9098c3743e4b636760832eae495e",
    1: "7b5c35fb5d507f98b85c8977911860ea2dca3da085579ac5dc4768b63e02681d",
    2: "364aaca08105ba6457adacc87aff10ac51127a01cd95e9bafe456969d5f0618e",
    3: "2a32e4f0be752aa141a57d64bee4e6551b8c40fea04fffeb9568feca2e696106",
    4: "d21f139e1cd13e774565cd4cb1018a7102d3db06838cb966320645b134fdded6",
    5: "37b4c11442ac90f23595c75717d794106d29c8f689b5fd81150fc69b93da74fd",
    6: "a21a1d4b8ad2271a9e0f018b76639971c44fc15d491b6ff97222cc59dc064134",
    7: "122ac0294c68ba53d14d24d88e9b4405e6f417f3ee9a7c9d2934f694fc73f059",
    8: "47ca6d8fd70db6979a04456faff9b707c317cc97534e8c78e9664a67ef6e871c",
    9: "149a5c1a96eb74c81ba44ca0d187628eb464983784b1397cfcb93d32e101fec1",
}


def window(kind: str, k: int) -> tuple[float, float]:
    return V.window(C, k) if kind == "w" else D.window(k)


def slice_args(kind: str, k: int) -> list[str]:
    return V.slice_args(C, k) if kind == "w" else D.slice_args(C, k)


def slice_name(kind: str, k: int) -> str:
    return V.slice_name(C, k) if kind == "w" else f"e9s/c{C:g}_{kind}{k}.jsonl"


def checked_sha(out: Path, kind: str, k: int) -> str:
    """The slice's sha256; a w slice must be E5 v3's own file."""
    h = hashlib.sha256((out / slice_name(kind, k)).read_bytes()).hexdigest()
    if kind == "w" and h != W_SHA256[k]:
        raise ValueError(f"{slice_name(kind, k)} has sha256 {h}, not E5 v3's {W_SHA256[k]}")
    return h


def rotated(k: int) -> list[str]:
    return list(ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)])


def run_name(kind: str, k: int, arm: str) -> str:
    return f"e9s_c{C:g}_{kind}{k}_{arm}"


def items(phase: str, cut: int = 0) -> list[str]:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {sorted(PHASES)}, got {phase!r}")
    if not 0 <= cut <= 6:
        raise ValueError(f"cut must be 0 to 6 (D344 item 6), got {cut}")
    if phase == "desc" and cut >= 4:
        raise ValueError("step 4 drops whole d windows from d3 down: take `--cut 3` and drop windows from its end")
    kind = PHASES[phase]
    steps = CUT_DESC if phase == "desc" else CUT_PRIMARY
    drop = {a for n, a in steps.items() if n <= cut}
    return [f"run:{arm}:{run_name(kind, k, arm)}:{slice_name(kind, k)}" for k in range(WINDOWS[kind])
            for arm in rotated(k) if arm not in drop]


def run_order(out: Path) -> dict:
    res = {}
    for kind, n in WINDOWS.items():
        for k in range(n):
            res[f"{kind}{k}"] = {"slice": slice_name(kind, k), "sha256": checked_sha(out, kind, k),
                                 "trace_window": list(window(kind, k)), "arms": rotated(k),
                                 "runs": [run_name(kind, k, a) for a in rotated(k)]}
    return res


def counts(out: Path) -> dict:
    res = {}
    for kind, n in WINDOWS.items():
        for k in range(n):
            rows = [json.loads(x) for x in (out / slice_name(kind, k)).read_text().splitlines() if x.strip()]
            res[f"{kind}{k}"] = {"rows": len(rows), "scored": sum(r["arrival_s"] >= WARMUP_TRACE_S / C for r in rows)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["slices", "items", "counts"])
    ap.add_argument("arg")
    ap.add_argument("--cut", type=int, default=0, help="items: D344's cut steps 1 to N (desc 0 to 3, primary 5, 6)")
    a = ap.parse_args()
    if a.mode == "items":
        print(" ".join(items(a.arg, a.cut)))
        return
    out = Path(a.arg)
    if a.mode == "slices":
        for k in range(WINDOWS["w"]):
            checked_sha(out, "w", k)  # E5 v3's files, never re-cut
        for k in range(WINDOWS["d"]):
            p = out / slice_name("d", k)
            p.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(ROOT / "proto/deadline/make_slice.py"), *slice_args("d", k),
                            "--out", str(p)], check=True)
        (out / "e9s" / "run_order.json").write_text(json.dumps(run_order(out), indent=1) + "\n")
    print(json.dumps(counts(out), indent=1))


if __name__ == "__main__":
    main()
