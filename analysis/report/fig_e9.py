"""Data for the course report's main result figure and outcome table (hardware, SGLang, one A100).

Reads the committed scorer outputs; computes nothing new except per-window ratios from stored log ratios.
  results/engine_e5/v3/score/e9s.json      main run (14 trace windows; the demote run has 13, one refused)
  results/engine_e5/v3/score/e5_primary.json  earlier run, same testbed, 10 of the same windows (EDF, SRPT)
Writes report/figdata/e9_bar_<scheme>.dat and e9_bars.dat (one row per scheme: geometric mean, 95% interval, n) and
report/figdata/e9_dots.dat (per-window ratios).
Prints every plotted number. Intervals are the scorers' exact sign-flip intervals over windows.
Run: python3 analysis/report/fig_e9.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E9 = ROOT / "results/engine_e5/v3/score/e9s.json"
E5 = ROOT / "results/engine_e5/v3/score/e5_primary.json"
OUT = ROOT / "report/figdata"

# (row id used by the figure, label, source, key). Order is bottom to top in the plot.
ROWS = [
    ("edf", "EDF order", "e5", "H2 edf/fifo"),
    ("srpt", "SRPT order", "e5", "H1 srpt/fifo"),
    ("demote", "Demote, never drop", "e9", "mh_reorder/fifo"),
]

def contrast(src, key, e9, e5):
    if src == "e9":
        c = e9["reported"][key]
    else:
        c = e5["family"]["contrasts"][key]
    return c["gm"], c["ci"], c["log_ratios"]


def main():
    e9 = json.loads(E9.read_text())
    e5 = json.loads(E5.read_text())
    OUT.mkdir(parents=True, exist_ok=True)

    bars = ["y id gm lo hi n gain lo_gain hi_gain"]
    dots = ["y ratio"]
    print("scheme / FIFO: geometric mean [95% exact sign-flip interval], windows")
    for y, (rid, label, src, key) in enumerate(ROWS):
        gm, ci, logs = contrast(src, key, e9, e5)
        n = len(logs)
        g = [100 * (gm - 1), 100 * (ci[0] - 1), 100 * (ci[1] - 1)]
        bars.append(f"{y} {rid} {gm:.4f} {ci[0]:.4f} {ci[1]:.4f} {n} {g[0]:.2f} {g[1]:.2f} {g[2]:.2f}")
        (OUT / f"e9_bar_{rid}.dat").write_text(bars[0] + "\n" + bars[-1] + "\n")
        for lr in logs:
            dots.append(f"{y} {math.exp(lr):.4f}")
        print(f"  {label:28s} {gm:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  n={n}  ({src}: {key})")
    (OUT / "e9_bars.dat").write_text("\n".join(bars) + "\n")
    (OUT / "e9_dots.dat").write_text("\n".join(dots) + "\n")

    # Class changes against FIFO, in points of on-time share, for the demote run and SRPT.
    for src, key in (("e9", "mh_reorder/fifo"), ("e5", "H1 srpt/fifo")):
        c = e9["reported"][key] if src == "e9" else e5["family"]["contrasts"][key]
        pts = {k: round(100 * v, 1) for k, v in c["class_vs_fifo"].items()}
        print(f"  class change vs FIFO, points ({key}): {pts}")

    pooled = e9["family"]["pooled"]["mh_reorder"]
    print(f"  demote, pooled: dropped by the module {pooled['failed_module']}, "
          f"engine failures {pooled['failed_engine']}, "
          f"low-priority queue share {pooled['victims']['victim_share']:.4f}")

if __name__ == "__main__":
    main()
