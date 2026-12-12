# Shipped data

These are small derived files. The raw engine logs of the GPU runs are not in this repository; README.md,
section "GPU reproduction", says how to make them. Every scored summary below was cut from the full scorer output by
`scripts/trim_scores.py` or `scripts/trim_scores_final.py`, which keeps only the fields the report reads and records the sha256 of the full file. The
paths match the ones the analysis scripts read, so the scripts run unchanged.

| File | Label | What it holds | Read by |
|---|---|---|---|
| `engine_e5/v3/slices/v3/c0.1_w{0..9}.jsonl` (+ `.meta.json`) | trace slices | The 10 windows of the Mooncake conversation trace at 10x compression: arrival, prompt and output length, class and budget per request. `make slices-check` re-cuts them from the downloaded trace. | simulator; A100 runs |
| `engine_e5/v3/score/e9s.json` | hardware, A100 | Demotion against FIFO: per-window log ratios of on-time counts (13 windows), pooled outcomes. | `analysis/report/fig_e9.py`, `scripts/check_numbers.py` |
| `engine_e5/v3/score/e5_primary.json` | hardware, A100 | SRPT and EDF against FIFO: per-window log ratios (10 windows), class changes. | same |
| `exploratory/e9_mech/e9_mech.json` | hardware, A100, analysis after the runs | Dead work on FIFO's timeline: per group, requests stuck behind late work and those whose lateness the dead time covers. | `analysis/report/fig_mech.py` |
| `engine_e0/diag/L0_stock_c0.1/c0.1.join.json` | hardware, A100, stock SGLang | Per request: prefill end, KV landed, met. | `analysis/report/fig_sendwait.py` |
| `engine_e0/diag/pairs_summary.txt` | hardware, A100, stock SGLang | The two-request experiment (medians of 5 repeats). | Figure 3 source, `scripts/check_numbers.py` |
| `engine_e0/diag/buckets_diag.txt` | hardware, A100, stock SGLang | TTFT buckets of the missed requests. | Figure 4 source, `scripts/check_numbers.py` |
| `engine_e13/score/e13.json` | hardware, A30 | Per segment p99 lateness of srpt-cap and the least-late-first tier, failures as `inf` (36 segments). | `report/final/build/make_tail_data.py` |
| `engine_e13/calib/binding_share.json` | hardware, A30 | Share of send decisions with two or more ready requests, FIFO runs on one host. | not read by the submitted report |
| `engine_e13/score/e13_utility.json` | hardware, A30 | Per window (36) and order (7): mean utility at k = 1, scored requests, failures by cause. | `scripts/check_numbers.py` |
| `engine_e14/score/e14.json` | hardware, A30, Azure trace | Per order outcomes over 93 windows and the paired tests (sign test on p99 lateness, failure windows, utility ratio) of srpt-cap against least-late-first and of each against FIFO. Host names removed. | `scripts/check_numbers.py` |
| `exploratory/e9_decay/e9_decay.json` | hardware, A100, re-scored after the runs | Per window (14): mean utility at k = 0 (deadline met) and k = 1 for FIFO, abort (`fifo_late`) and demotion (`mh_reorder`), with refusals. | `scripts/check_numbers.py` |
| `exploratory/e13_diag/q4_headroom.txt` | hardware, A30, exploratory | Output of `analysis/exploratory/e13_diag/q4_headroom.py`: share of lateness before prefill per order in 8 congested windows. | `scripts/check_numbers.py` |
| `report_sim/reference/cells.csv` | simulation | The simulator run behind Figures 10 and 11 (`configs/report_sim.yaml`), one row per load, order and window. Identical, cell by cell, to the two original runs. | not read by the submitted report |

Run names inside the files (for example `mh_reorder` for demotion and `cascade` for the least-late-first tier) are
the runner's arm names; README.md maps them to the report's names.
