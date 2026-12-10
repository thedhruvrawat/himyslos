"""Data for the report's dead-work figure (exploratory, post hoc; hardware runs, analysis on the laptop).

Reads results/exploratory/e9_mech/e9_mech.json (written by analysis/exploratory/e9_mech/e9_mech.py), pooled over
the 13 windows with a scored demote run. Groups are paired by request id between FIFO and the demote run.
 - stuck: at the request's prefill end, FIFO's send queue held a request already past its deadline;
 - sufficient: FIFO's worker time on such dead requests before the request's own send covers its lateness.
Writes report/figdata/mech.dat and prints the plotted numbers.
Run: python3 analysis/report/fig_mech.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/exploratory/e9_mech/e9_mech.json"
OUT = ROOT / "report/figdata/mech.dat"

GROUPS = [("fifo_met", "met"), ("missed_both", "both"), ("fifo_missed_reorder_met", "rescued")]


def main():
    d = json.loads(SRC.read_text())
    windows = [w for w, v in d["q2"].items() if not v.get("refused")]
    g = d["q2_pooled"]["groups"]
    rows = ["x group n stuck sufficient"]
    print(f"windows ({len(windows)}): {' '.join(windows)}")
    for x, (key, name) in enumerate(GROUPS):
        v = g[key]
        st, su = 100 * v["stuck"] / v["n"], 100 * v["sufficient"] / v["n"]
        rows.append(f"{x} {name} {v['n']} {st:.1f} {su:.1f}")
        print(f"  {name:8s} n={v['n']:5d} stuck {v['stuck']} ({st:.1f}%) sufficient {v['sufficient']} ({su:.1f}%)")
    dm = d["q2_pooled"]["demoted"]
    print(f"  demoted: n={dm['n']} served={dm['served']} on_time={dm['on_time']} "
          f"late p50={dm['late_p50']:.2f} s p90={dm['late_p90']:.2f} s")
    OUT.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
