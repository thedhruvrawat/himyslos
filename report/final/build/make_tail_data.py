"""Per-segment p99 lateness (failed requests counted as +inf) for srpt-cap and the least-late-first tier, from the
hardware score file (SGLang, A30). Writes a pgfplots table; infinite values become the plot's ceiling with a flag.
Usage: python3 make_tail_data.py e13.json tail.dat"""
import json, math, statistics, sys

CEIL = 400.0  # plot position for a segment whose p99 is a failed request
runs = json.load(open(sys.argv[1]))["runs"]
def val(x):
    return math.inf if x in ("inf", None) or (isinstance(x, float) and math.isinf(x)) else float(x)
rows, wins, ratios = [], 0, []
for w in range(36):
    s, c = val(runs[f"e{w}_srpt_cap"]["p99_with_failures"]), val(runs[f"e{w}_cascade"]["p99_with_failures"])
    wins += s < c
    if math.isfinite(s) and math.isfinite(c):
        ratios.append(s / c)
    kind = 0 if math.isfinite(s) and math.isfinite(c) else (1 if not math.isfinite(s) else 2)  # 0 both finite, 1 srpt-cap fail, 2 least-late fail
    rows.append((w, min(s, CEIL), min(c, CEIL), kind))
print(f"below in {wins} of 36; finite pairs {len(ratios)}, median ratio {statistics.median(ratios):.4f}")
with open(sys.argv[2], "w") as f:
    f.write("seg srpt ll kind\n")
    for r in rows:
        f.write(f"{r[0]} {r[1]:.3f} {r[2]:.3f} {r[3]}\n")
