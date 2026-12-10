# How I Met Your SLOs: Soft-Deadline Scheduling for KV Transfers in Disaggregated LLM Serving

Code, data and report for our CSE 589 (University of Michigan, Fall 2026) course project. The report is
`report/final/main.pdf`.

**Interactive demo:** https://thedhruvrawat.github.io/himyslos/ (the `gh-pages` branch of this repository).

## The idea

Disaggregated LLM serving runs the prompt (prefill) and the token generation (decode) on different GPUs. After
prefill, the request's key-value (KV) cache moves to the decode GPU, and the user sees the first token only after
that transfer. SGLang sends these transfers through serial workers in first-in, first-out (FIFO) order, and the
workers read no deadline. Under overload, requests that are already past their time-to-first-token (TTFT) target
sit at the head of the queue and hold up requests that could still finish on time. On stock SGLang with one A100,
a 1,024-token request sent 0.2 s after a 30,720-token one waits 4.47 s for its first token instead of 0.14 s, and
72.9% of the TTFT of requests that miss is spent between the end of their own prefill and the arrival of their KV.

We treat TTFT targets as soft deadlines. A request's utility is 1 up to its deadline and decays exponentially after
it, with a time constant equal to its class's TTFT budget. No request is ever dropped. Requests bound to miss move
to a low-priority queue ("demotion"); on SGLang with an A100 this alone meets 8.2% more deadlines than FIFO and drops
nothing. To order the late work we propose two send orders behind a lateness cap: srpt-cap sends the fewest
remaining bytes first, and hot-first sends the request that would lose the most utility per second of its own
work. In our flow-level simulator, hot-first delivers 20.1% more utility than FIFO and 3.5% more than demotion, and
the cap cuts the worst lateness 4.5x for 1.9% of utility. Srpt-cap comes within 1% of hot-first and needs no rate
estimate. Both orders are implemented as a patch to SGLang's KV send queue.

## Repository layout

```
report/final/            the submitted report: main.tex, main.pdf, figures/, build/ (figure sources and scripts)
report/figures/, figdata/  shared figure styles and figure data that report/final/build/ reads
proto/deadline/          the SGLang patch (patches_*/), the order modules (src/), the trace slicer and the client
proto/engine_shed/       GPU run, build and score scripts (launch, run, calibrate, audit, score)
sim/kvsim/               the flow-level simulator
analysis/exploratory/    the simulator runner for the report (hotfirst_screen.py) and analyses of the GPU logs
analysis/report/         scripts that turn the shipped summaries into figure data
configs/report_sim.yaml  the simulator configuration behind the report's simulator results
results/                 small derived data: trace slices, scored summaries of the GPU runs, the reference
                         simulator run (results/README.md lists every file)
traces/                  download (pinned, SHA-256 checked) and normalization of the Mooncake traces
scripts/                 check_numbers.py (make check), stage_patches.sh, trim_scores.py
tests/                   unit tests (pytest), no GPU and no network needed
```

File and directory names keep the run names the scripts use (for example `e9s.json`, `run_e13.sh`). The table
"Run names" below maps them to the report's terms. Code comments refer to internal design notes that are not part
of this release.

## Requirements

- Linux (tested on Ubuntu under WSL2) with Python 3.12, and [uv](https://docs.astral.sh/uv/) (recommended) or pip.
- For `make figures` and `make report`: a TeX Live installation with `pdflatex`, `latexmk`, the `acmart` class,
  `pgfplots`, `libertine` and `newtx`. The full TeX Live scheme has all of them. Without TeX, upload `report/final/`
  to Overleaf: `main.tex` and `figures/` build there as they are.
- For `make traces` (optional): `curl` and network access to raw.githubusercontent.com.
- No GPU for anything in "CPU reproduction". The GPU part has its own section.

## Setup

```
git clone https://github.com/thedhruvrawat/himyslos.git
cd himyslos
make setup        # uv sync --locked (or a venv from requirements.txt when uv is missing)
```

`uv.lock` and `requirements.txt` pin every Python dependency (numpy, pandas, pyarrow, scipy, pyyaml, aiohttp,
tabulate, pytest, ruff). All commands below use `.venv/bin/python`.

## CPU reproduction, step by step

Times are wall-clock times measured on a 4-core laptop.

| Step | Command | Time | Expected output |
|---|---|---|---|
| 1 | `make test` | about 2.5 min | `584 passed, 8 skipped`. The skips need an SGLang checkout (`HIMYSLOS_SGLANG_1B38828`) or raw GPU logs. |
| 2 | `make lint` | seconds | `All checks passed!` |
| 3 | `make sim-small` | 5 to 8 s | The heavier-load table: one row per order with mean utility (`V k=1`) and worst lateness (`late max s`); for example `hf ... 0.914 ... 31.5`. Writes nothing. |
| 4 | `make sim` | about 15 s (it runs one process per core) | Both loads; writes `results/report_sim/<UTC time>/cells.csv` (140 rows). |
| 5 | `make figures` | about 20 s | Figure data from the shipped summaries, then the 12 report figures in `build/figures/*.pdf`. Ends with `figure data regenerated unchanged`. |
| 6 | `make report` | about 5 s | `build/report/main.pdf`, 6 pages, with the figures from step 5. |
| 7 | `make check` | about 5 s | Every number of the report recomputed and compared with the text of `report/final/main.tex`; ends with `all checks passed`. |

Optional, with network access:

| Step | Command | Time | Expected output |
|---|---|---|---|
| 8 | `make traces` | a few seconds on a fast link (about 10 MB) | Downloads the Mooncake conversation and tool-agent traces at the pinned commit, checks their SHA-256 (`ok` per file) and writes `traces/processed/*.parquet`. |
| 9 | `make slices-check` | about 10 s | Re-cuts the 10 conversation-trace windows the simulator and the A100 runs use; prints `same c0.1_w0` to `same c0.1_w9`. |

`make all` runs steps 1 to 7 (with `sim-small` in place of `sim`). `make check` reads the newest
`results/report_sim/<time>/cells.csv` when `make sim` has run, compares it cell by cell with the shipped reference
run, and otherwise reads the reference run.

### Where each figure and number comes from

Labels: **simulation** (flow-level simulator), **hardware** (SGLang on real GPUs). `check` means
`make check` recomputes the number; `summary` means it reads a shipped summary line of a GPU run.

| Report item | Label | Regenerated by | Data |
|---|---|---|---|
| Fig. 1 pipeline, Fig. 2 head-of-line blocking, Fig. 5 utility, Fig. 6 tiers, Fig. 7 system | illustrations, no data | `make figures` | none |
| Fig. 3 and text: 4.47 s against 0.14 s, 1.25 s wait | hardware, A100, stock | `make figures`; summary | `results/engine_e0/diag/pairs_summary.txt` |
| Fig. 4 and text: 72.9% of missed TTFT, 303 missed | hardware, A100, stock | `make figures`; summary | `results/engine_e0/diag/buckets_diag.txt` |
| Median wait 8.8 s (missed) and 0.34 s (met) | hardware, A100, stock | `analysis/report/fig_sendwait.py`; check | `results/engine_e0/diag/L0_stock_c0.1/c0.1.join.json` |
| Fig. 8 and text: demotion 1.082 [1.055, 1.110] (8.2%), SRPT 1.042 [1.020, 1.064], EDF 1.007 [1.000, 1.014], SRPT's -5.0 points on the longest class, FIFO met 58%, nothing dropped, 34% demoted | hardware, A100 | `analysis/report/fig_e9.py` (in `make figures`); check | `results/engine_e5/v3/score/{e9s,e5_primary}.json` |
| Fig. 9 and text: dead work covers 99 of 143 rescued (69%) against 154 of 1,008 (15%) | hardware, A100, analysis after the runs | `analysis/report/fig_mech.py`; check | `results/exploratory/e9_mech/e9_mech.json` |
| Fig. 10 and text: srpt-cap's p99 lateness below least-late-first in 31 of 36 segments, median ratio 0.62 over 30 | hardware, A30 | `report/final/build/make_tail_data.py` (in `make figures`); check | `results/engine_e13/score/e13.json` |
| 63% of 2,262 send decisions had two or more ready requests | hardware, A30 | summary | `results/engine_e13/calib/binding_share.json` |
| Fig. 11, Fig. 12 and text: utilities 0.764 to 0.930, worst lateness 23.1 to 140.7 s, hot-first/demotion 1.035 (9 of 10) and 1.037 (10 of 10), hot-first/FIFO 1.201 and 1.094, hot-first/srpt-cap 1.002 and 1.007, cap price 1.019 and 1.001, 4.5x, SRPT's 0.9% | simulation | `make sim`; check | `results/report_sim/` |
| Patch size: 27 lines in the connector (one changed), 11 in the prefill scheduler, an 871-line module; 130 unit tests | code | check | `proto/deadline/patches_1b38828_e13/` |
| 2.68 GB of KV for an 8K-token prompt; utilities 0.61, 0.007 and 0.135 | arithmetic | check | none |

Four numbers need the raw GPU logs, which this repository does not ship, so `make check` lists them as not checked:
948 of 1,366 cross-class pairs (69.4%, `analysis/exploratory/e9_decay_rescore.py` on the A100 demotion logs); 66%
against 10% for requests 0 to 1 s late (a count over the same logs); the send worker busy with other requests' transfers
84% of the wait (a one-off analysis of the stock run's per-chunk log, not kept); and about 90% of TTFT waiting for
decode memory against 2.5% in the send queue (one exploratory run with prefill and decode on separate hosts, not
part of this release).

### Run names

| Report | Runner arm or file name |
|---|---|
| FIFO (stock order) | `fifo` |
| EDF, SRPT | `edf`, `srpt` |
| Demotion (predicted misses to a low-priority queue, served oldest first) | `mh_reorder` on the A100 (module order `mh_scav` with `SGLANG_TRANSFER_ORDER_SCAV_G=inf`); `demote_arr` in the simulator |
| Least-late first (the low-priority queue in Cascade's order) | `cascade` on the A30 (`mh_scav` with `SCAV_ORDER=least_late`) |
| srpt-cap | `srpt_cap` |
| hot-first; hot-first without the cap | `hf` (module order `hot_first`); `hf_nocap` |
| A100 runs (stock diagnosis; SRPT and EDF; demotion) | `engine_e0`; `engine_e5/v3` and `e5_*`; `e9s` and `e9_*` |
| A30 runs | `engine_e13` and `e13_*` |

## GPU reproduction

Once you have secured a GPU (we used one A100 80 GB PCIe, and two hosts with one A30 24 GB each), follow these
steps. Each GPU run ends with the same small summaries that this repository ships, so `make figures` and
`make check` work on your own runs.

The setup we ran: Ubuntu 24.04, NVIDIA driver 580, CUDA 13 wheels, Python 3.12, prefill and decode co-located on
one GPU, KV over Mooncake's TCP transport on loopback. A100: Qwen2.5-7B-Instruct. A30: Qwen2.5-3B-Instruct.

### 1. Directory layout on the GPU host

The run scripts use two directories in your home: `~/himyslos-g0m` (SGLang source, the venv, models, a flat copy of
the scripts in `src/`) and `~/himyslos-gpu` (an `env.sh`, the patched engine trees, the runs).

```
git clone https://github.com/thedhruvrawat/himyslos.git ~/himyslos-gpu/code
mkdir -p ~/himyslos-g0m/src ~/himyslos-gpu/engine ~/himyslos-gpu/runs ~/himyslos-gpu/cache
cp ~/himyslos-gpu/code/proto/engine_shed/*.{sh,py,patch,txt} ~/himyslos-gpu/code/proto/deadline/{replay.py,score.py,make_slice.py} \
   ~/himyslos-g0m/src/
git -C ~/himyslos-gpu/code rev-parse HEAD > ~/himyslos-g0m/src/PROVENANCE   # copied into every run root
cat > ~/himyslos-gpu/env.sh <<'EOF'
C=$HOME/himyslos-gpu/cache
export PIP_CACHE_DIR=$C/pip UV_CACHE_DIR=$C/uv XDG_CACHE_HOME=$C/xdg HF_HOME=$C/hf TRITON_CACHE_DIR=$C/triton
export TORCHINDUCTOR_CACHE_DIR=$C/inductor FLASHINFER_WORKSPACE_BASE=$C/flashinfer HF_HUB_DISABLE_TELEMETRY=1
export SGLANG_BUILD_RUST_EXTS=none
EOF
```

### 2. Install SGLang at the pinned commit

```
. ~/himyslos-gpu/env.sh
SGLANG_COMMIT=1b38828feaae401bf1efeca6bf920cb609b7d009 bash ~/himyslos-g0m/src/install_engine.sh   # 15 to 40 min
. ~/himyslos-g0m/.venv/bin/activate
pip install -r ~/himyslos-g0m/src/gpu_constraints.txt    # pin the environment to the one the runs used
sglang_commit=$(git -C ~/himyslos-g0m/sglang rev-parse HEAD); echo "sglang_commit $sglang_commit" > ~/himyslos-g0m/versions.txt
```

`install_engine.sh` builds SGLang from source into `~/himyslos-g0m/.venv`, installs the CUDA 13 Mooncake wheel,
downloads a small smoke-test model (Qwen2.5-0.5B-Instruct) and checks that every server flag the runs use exists. `gpu_constraints.txt` is the full pip freeze of the environment
the A100 runs used (torch 2.14.1, sglang-kernel 0.4.11, flashinfer-python 0.7.4, transformers 5.19.0).

### 3. Models

```
hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/himyslos-g0m/qwen7b    # A100 runs
hf download Qwen/Qwen2.5-3B-Instruct --local-dir ~/himyslos-g0m/qwen3b    # A30 runs
```

### 4. Build the patched engine trees

A tree is a copy of the installed `sglang` package with the patches applied; servers load it through `PYTHONPATH`.
Build the trees before step 6, which patches the installed package itself.

```
cd ~/himyslos-gpu/code
scripts/stage_patches.sh a100-srpt-edf ~/himyslos-gpu/engine/p_srpt_edf
scripts/stage_patches.sh a100-demotion ~/himyslos-gpu/engine/p_demotion
scripts/stage_patches.sh a30           ~/himyslos-gpu/engine/p_a30
B=proto/engine_shed/e5_build_tree.sh
bash $B ~/himyslos-gpu/engine/p_srpt_edf ~/himyslos-gpu/engine/sglang_e5
bash $B ~/himyslos-gpu/engine/p_demotion ~/himyslos-gpu/engine/sglang_e9
bash $B ~/himyslos-gpu/engine/p_a30      ~/himyslos-gpu/engine/sglang_e13
bash $B --stock-diag proto/engine_shed/diag_0001_xfer_log.patch ~/himyslos-gpu/engine/sglang_stock_diag
```

Each tree gets a `BUILD_INFO` with the SGLang commit and the sha256 of each patch. The A100 runs recorded
`40608113...` (0001), `61a4cc85...` (0005) and `dd537e5b...` (SRPT and EDF) or `702e46cc...` (demotion); the A30
runs recorded module sha256 `d13fb50a...` (`proto/deadline/src/transfer_order_e13.py`). The stock-diag tree is
stock SGLang plus one log line per KV chunk (`diag_0001_xfer_log.patch`, enabled by `HIMYSLOS_XFER_LOG=1`).

### 5. Trace slices

```
cd ~/himyslos-gpu/code && make setup traces
mkdir -p ~/himyslos-g0m/src/e5 ~/himyslos-g0m/src/slices
cp -r results/engine_e5/v3/slices/v3 ~/himyslos-g0m/src/e5/v3      # A100 windows w0 to w9
.venv/bin/python proto/engine_shed/e9_plan.py slices ~/himyslos-g0m/src/e5   # checks w0 to w9, cuts d0 to d3
.venv/bin/python -I proto/deadline/make_slice.py --trace mooncake_conversation --start-s 0 --wall-s 1800 \
   --compress 0.1 --seed 0 --max-prompt 30000 --out ~/himyslos-g0m/src/slices/conv_t0_c0.1.jsonl   # stock replay
```

Run the plan scripts from the checkout, as here: they find `make_slice.py` through the repository root. The d0 to d3
slices this cuts match, byte for byte, the sha256 the demotion runs recorded. `e9_plan.py slices` also writes `e9s/run_order.json`, which the demotion scorer checks the runs against. The A30
slices (tool-agent trace, segments e0 to e35 starting at trace second 600 + 60k) are cut on each host by the
calibration driver in step 8.

### 6. Stock SGLang on the A100: the two-request experiment, the TTFT buckets, the wait medians

`run_diag.sh` runs the installed package, so apply the per-chunk log to it for these runs and remove it afterwards:

```
P=~/himyslos-g0m/.venv/lib/python3.12/site-packages/sglang/srt/disaggregation/mooncake
(cd $P && patch -p0 < ~/himyslos-g0m/src/diag_0001_xfer_log.patch)
cd ~/himyslos-g0m/src
bash run_diag.sh s0_stock                       # the 3 request pairs, 5 repeats each
REPLAY=c0.1 bash run_diag.sh L0_stock_c0.1      # one trace replay at 10x compression (30 min)
python diag_summary.py ~/himyslos-gpu/runs/diag > pairs_summary.txt
python diag_buckets.py diag ~/himyslos-gpu/runs/diag/L0_stock_c0.1 > buckets_diag.txt
(cd $P && patch -R -p0 < ~/himyslos-g0m/src/diag_0001_xfer_log.patch)
```

`launch.sh` starts one prefill and one decode server on GPU 0: `--disaggregation-mode prefill` or `decode`,
`--disaggregation-transfer-backend mooncake`, `--mem-fraction-static` 0.40 (prefill) and 0.80 (decode),
`--enable-metrics`, `--enable-request-time-stats-logging`, Mooncake TCP on loopback (`MOONCAKE_PROTOCOL=tcp`,
`MC_FORCE_TCP=1`), ports 31000 (prefill), 31100 (decode) and 32000 (bootstrap). The client is `replay_direct.py`.
`~/himyslos-gpu/runs/diag/L0_stock_c0.1/c0.1.join.json` (from `diag_join.py`, run by `run_diag.sh`) holds the per-request stamps for the wait
medians.

### 7. A100 order runs: SRPT and EDF, then demotion

```
cd ~/himyslos-g0m/src
export TREE=~/himyslos-gpu/engine/sglang_e5
bash run_e5.sh v3_aa      $(python e5_v3_plan.py items aa)        # stock and patched FIFO on w0 to w2 (6 runs)
bash run_e5.sh v3_primary $(python e5_v3_plan.py items primary)   # 5 orders on w0 to w9 (50 runs)
bash run_e5.sh v3_repeats $(python e5_v3_plan.py items repeats)   # 5 runs
export TREE=~/himyslos-gpu/engine/sglang_e9 SCAV_ORDER=arrival SCAV_G=2 R_OPT=2160000000.0
bash run_e9.sh v3_e9s $(python e9_plan.py items primary)          # 6 orders on w0 to w9 (60 runs)
bash run_e9.sh v3_e9s $(python e9_plan.py items desc)             # 6 orders on d0 to d3 (24 runs)
```

Every run is one fresh server pair and one replay of 660 s (`preflight.sh` stops everything if another process uses
the GPU). The order is a server setting (`SGLANG_TRANSFER_ORDER`); the client sends each request's deadline and
class. Decode step 10 ms, Mooncake TCP slice 64 MiB. The lists also hold orders the report does not use. Score on
any machine that has the run directories (each scorer's docstring lists its options):

```
python proto/engine_shed/e5_score.py RUNS/v3_aa RUNS/v3_primary RUNS/v3_repeats --slices SLICES/v3 --json e5_primary.json
python proto/engine_shed/e9s_score.py RUNS/v3_e9s --slices SLICES --plan SLICES/e9s/run_order.json --json e9s.json
python analysis/exploratory/e9_mech/e9_mech.py      # dead work
python analysis/exploratory/e9_decay_rescore.py     # 948 of 1,366
```

The last two read the demotion runs from `results/engine_e5/v3/runs/v3_e9s/` and the full `e9s.json` from
`results/engine_e5/v3/score/` in this repository, so copy them there first (and run them before step 9, which
replaces `e9s.json` with its trimmed form).

### 8. A30 runs: srpt-cap and the least-late-first tier

Two hosts named `himyslos-e13-host2` and `himyslos-e13-host1` (the calibration driver checks the name), each with
one A30, the A30 tree from step 4 and Qwen2.5-3B-Instruct.

1. Calibrate on host2, then on host1 at host2's rung. The driver cuts the tool-agent slices, picks the compression
   (0.0772 in our runs) and the decode step (0.0108 s), and logs `calib_log.jsonl` (the 63% binding share):
   `HOST=host2 MODULE_SHA256=$(sha256sum proto/deadline/src/transfer_order_e13.py | cut -c1-64) bash ~/himyslos-g0m/src/e13_calib.sh`.
2. Write the run list: `python e13_arm_list.py --host host2:<start>:<share> --host host1:<start>:<share>
   --settings settings.json --out armed.json` (`settings.json` holds the calibrated values of each host).
3. Run each host's items with `run_e13.sh` (arms `fifo`, `srpt_cap`, `hf`, `demote`, `cascade` and the others in the
   list). After each item, `e13_audit.py` replays every pick from the log and stops the runner on a mismatch.
4. Score both hosts' runs from the checkout: `python proto/engine_shed/e13_score.py ROOT... --calib-summary <host2 calib_summary.json>
   --armed armed.json --json e13.json`.

### 9. From full outputs to the shipped summaries

```
python scripts/trim_scores.py --e9s e9s.json --e5 e5_primary.json --mech results/exploratory/e9_mech/e9_mech.json \
   --e13 e13.json --join ~/himyslos-gpu/runs/diag/L0_stock_c0.1/c0.1.join.json --pairs pairs_summary.txt \
   --buckets buckets_diag.txt --calib <host2 calib_log.jsonl> --out results
make figures check
```

## Limits

- The A100 results come from one GPU shared by prefill and decode, KV over loopback TCP, and the Mooncake
  conversation trace. The A30 results use the tool-agent trace. All concern the order of the engine's serial send
  worker, not networks or NICs.
- The SRPT and EDF runs are an earlier 10-window run, not paired with the 13-window demotion run.
- The simulator implements the same order rules in its own code, not the engine module, and every order reads the
  exact send rate.
- The A30 tail comparison was chosen after the runs. The dead-work analysis is an association, measured after the
  runs.
- Four numbers need the raw GPU logs (listed above). The raw logs are not in this repository.
- The GPU steps are assembled from the scripts and settings the runs recorded. We have not re-run them from this
  repository on a fresh GPU host.

## Source pins

| What | Pin |
|---|---|
| SGLang | `1b38828feaae401bf1efeca6bf920cb609b7d009` (github.com/sgl-project/sglang) |
| Mooncake transfer engine | `mooncake-transfer-engine-cuda13==0.3.14` (PyPI) |
| Traces | Mooncake FAST'25 release, `kvcache-ai/Mooncake` commit `5474d9b2374ffb1092c6ba5a9bd6bb4865d0ac1f`: `FAST25-release/traces/conversation_trace.jsonl` (sha256 `b8cbb061...`) and `toolagent_trace.jsonl` (sha256 `48a2db1a...`); `traces/SHA256SUMS` holds the full hashes. Apache-2.0. |
| Models | `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` (Hugging Face) |
| Python packages (CPU) | `uv.lock`, `requirements.txt` |
| Python packages (GPU) | `proto/engine_shed/gpu_constraints.txt` |

## Authors

Dhruv Rawat, Yuchen Wang and Jordan Hernandez-Mares, University of Michigan, Ann Arbor.
