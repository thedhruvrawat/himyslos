#!/usr/bin/env python3
"""E13 calibration ladder, one host (docs/explore/E13_PLAN.md v0.5 FROZEN, sections 2 to 4; amendment A1, D498).
Hardware runs through run_e13.sh only; this file sequences them and makes the plan's calibration decisions.
Started by e13_calib.sh on the node. Review: docs/review/CODE_REVIEW_E13_CALIBDRIVER_2026-12-08.md (D502 fixes in).

Per rung (S1 to S4, section 2), in this order (D502 B1 puts run A before run R: R's rows need A's chunk size):
  2a. alone run A (calib, 18 rows of c1: per class the 3 shortest and 3 longest by served_tokens): model check (i)
     both engines launch and each pool holds at least 60,000 tokens; alone TTFT per class; theta = median over the 18
     of served_tokens / (prefill_finished - forward_entry); the decode step (N1, below). very_long's median alone TTFT
     must be at most 7 s, else the next rung that changes the model (S1, S2 -> S3; S3, S4 -> stop).
  1/2b. alone run R (E9's D270 procedure, D502 B1): 25 synthetic rows (e5c_plan's shape: distinct rids, 16 output
     tokens, min(6909, chunk) prompt tokens, chunk = chunked_prefill_size from run A's p0.log server_args, logged with
     its source and rechecked against R's p0.log), --alone 25; R_opt = e5c_calib.calibrate with MIN_VALID = 20 (max
     of the first 20 valid, rounded up to 3 significant figures; D500 Q4).
  4a. the grid, {0.06, 0.07, 0.08, 0.09} x theta / 13,430 at 3 significant figures; model check (ii): FIFO on c1 at
     the first grid compress with no out-of-memory line and no engine error (this run is also the grid's c1 run there).
  3. six smokes (hf, srpt_cap, cascade, demote_arr, demote_ropt, capdrop), 20 requests of c1 at the first grid
     compress; any failure halts the host.
  4b. FIFO on c1 and c2 at the other grid values; pick the value whose mean FIFO on-time share is closest to 0.586
     inside [0.45, 0.70]; else extend by one step (0.01 x theta / 13,430) on the needed side, at most twice; else the
     next rung. compress_L = the value of the four-value grid closest to 0.75 (N6: never an extension or midpoint).
  5. FIFO on c3 twice at the chosen compress: pool and error check, ln M of the pair, binding (a) the pick-weighted
     share of FIFO picks with nready >= 2 over c1, c2 and both c3 runs at that compress (>= 0.30), binding (b) the
     mean over those runs of e13_replay.py's |V srpt_cap - V FIFO| (>= 0.01). A failure moves to the next rung.
  7. EWMA prior = the median busy send rate of those FIFO runs; L = their median wall time, restart included.
  6. host2 only: demote_ropt and demote_arr on c3 and c4 at the chosen compress; the higher pooled mean V (k = 1)
     wins, ties within 0.005 go to demote_ropt.

Readings, as ruled in D500 (Q1 to Q9) and D502:
  Q1 step 1's c1 run needs the grid, which needs theta: the pool part runs on run A's launch, the c1 part after it.
  Q2/N1 runs A and R (fifo, alone) use STEP0 (E9's 0.0100), which fifo only logs. Then DECODE_STEP = the median over
     run A's d0 "Decode batch" lines of #running-req / gen throughput; line count, min, p25 and median are logged; a
     median outside [0.002, 0.05] s halts.
  Q3 smokes need a rate before step 7: EWMA_INIT = R_opt and DEMOTE_RATE = ropt, for the smokes only.
  Q4 20 valid alone transfers (run R sends 25); fewer than 20 valid halts.
  Q5 a model-check failure on host2 halts for the PI.
  Q6 a grid with values above 0.70 and below 0.45 and none inside: one midpoint (3 significant figures) of the lowest
     adjacent pair whose shares bracket the band, counted as one of the two extensions; one midpoint only.
  Q7 host1 runs the rung it is given (host2's); a failure of its steps 2, 4 or 5 halts for the PI.
  Q8 the capdrop smoke: a cap counts as passed when a pick line has key_now + step > d + 2B; if none did, the drop
     path is logged as not exercised (the smoke still passes on its other checks).
  Q9 step 6 runs in the fixed order c3 demote_ropt, c3 demote_arr, c4 demote_ropt, c4 demote_arr. V counts a request
     as served by e9s_score.served (e13_score.py's function). calib_summary.json's demote_rate is run_e13.sh's
     DEMOTE_RATE value: "ropt" (demote_ropt won) or "ewma" (demote_arr won); null on host1.
  B2 every run must carry run_e13.sh's e13_pass.txt (D501); run items also need e13_nokey.txt = 0, and audited arms
     an e13_audit.json with mismatches 0 and audited > 0; otherwise the host halts (a resume never passes a halted
     run). e13_calib.sh refuses to start while the run root's STOPPED exists.
  N2 a runner exit 1 at the model check's launch is a model failure only when a server log shows out-of-memory or
     SGLang's "Not enough memory"; any other fault halts. Only a model failure moves down the ladder or triggers
     host1's lowered-memory retry.
  N3 arming: python e13_calib.py --check-rungs HOST2_SUMMARY HOST1_SUMMARY exits 0 only when host1's rung
     (S<n> or S<n>lo) is host2's final rung S<n>.

What each decision reads (section 2: never a measured arm's on-time share or value, except step 6's two forms):
pool sizes, memory-error lines, request error fields, alone TTFT and prefill times, FIFO on-time shares, FIFO pick
lines (nready), e13_replay.py on FIFO logs, FIFO send lines (rate) and timing files; smokes: health only.
Exit: 0 calibrated; 3 halted (any runner exit other than 0 outside N2, a client crash, a failed B2 check, a smoke
failure, an exception here: a crash never selects a branch, D271); 4 stopped by the ladder.

usage: python e13_calib.py   (all inputs from the environment; see e13_calib.sh)
       python e13_calib.py --check-rungs HOST2_SUMMARY HOST1_SUMMARY   (N3, at arming)
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e13_replay  # noqa: E402  (binding check (b), plan section 4)
from e5_pilot import met  # noqa: E402  (E5's on-time rule, as e13_score.py's k = 0)

THETA_REF = 13430.0
GRID_X = (0.06, 0.07, 0.08, 0.09)
STEP_X = 0.01
BAND = (0.45, 0.70)
TARGET, TARGET_L = 0.586, 0.75
POOL_MIN = 60000
VL_MAX_S = 7.0
NREADY_MIN, DV_MIN = 0.30, 0.01
TIE = 0.005
MAX_EXT = 2
ALONE_N = 20  # valid repeats kept (D500 Q4)
ALONE_SENT = 25  # rows sent: 5 spares (D502 B1)
WARM_TRACE_S = 6.0
WINDOWS = {"c1": 180, "c2": 300, "c3": 420, "c4": 540}
RUNGS = {"S1": ("qwen3b", 0.40, 0.80), "S2": ("qwen3b", 0.45, 0.85),
         "S3": ("qwen15b", 0.40, 0.80), "S4": ("qwen15b", 0.45, 0.85)}
NEXT = {"S1": "S2", "S2": "S3", "S3": "S4", "S4": None}
NEXT_MODEL = {"S1": "S3", "S2": "S3", "S3": None, "S4": None}
SMOKES = ("hf", "srpt_cap", "cascade", "demote_arr", "demote_ropt", "capdrop")
RANK_BUDGET = {0: 2.0, 1: 6.0, 2: 10.0}
OOM = re.compile(r"out of memory|OutOfMemoryError|CUDA error", re.I)
MEMFAIL = re.compile(r"out of memory|OutOfMemoryError|Not enough memory", re.I)  # N2: a model failure at launch
AUDITED = {"hf", "srpt_cap", "cascade", "niyama", "capdrop", "demote", "demote_arr", "demote_ropt"}
CALIB_TOKENS, CALIB_OUTPUT = 6909, 16  # e5c_plan.py's synthetic calibration row (D254 item 2)
STEP_RANGE = (0.002, 0.05)
POOL = re.compile(r"max_total_num_tokens=(\d+)")
DECODE = re.compile(r"Decode batch, #running-req: (\d+),.*gen throughput \(token/s\): ([\d.]+)")
KV = re.compile(r"(\w+)=(\S+)")
MHFAIL = re.compile(r"TRANSFER_ORDER mh_fail shard=\S+ room=(-?\d+)")

ENV = os.environ
HOST = ENV.get("HOST", "")  # empty only for --check-rungs
G = Path.home() / "himyslos-g0m"
CODE = Path(ENV.get("CODE", str(Path.home() / "himyslos-gpu/code")))
ROOT = Path.home() / "himyslos-gpu/runs/e13" / f"calib_{HOST}"
SLICES = G / "slices_e13" / HOST
LOG = ROOT / "calib_log.jsonl"
END = datetime.fromisoformat(ENV.get("END_UTC", "2026-12-10T02:30:00+00:00")).timestamp()


class Halt(Exception):
    """Stop the host; the PI decides from the log."""


def log(step: str, **kw) -> dict:
    rec = {"t": datetime.now(UTC).isoformat(timespec="seconds"), "host": HOST, "step": step} | kw
    with LOG.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(f"== calib {step}: " + json.dumps(kw, sort_keys=True), flush=True)
    return rec


def sig3(x: float) -> float:
    return float(f"{x:.3g}")


# ---- slices (data preparation, on the node, from the checked parquet)

def cut(win: str, c: float) -> Path:
    """c<compress>_<win>.jsonl: trace [start, start + 36) at compress c (6 s warm-up plus 30 s scored, section 3)."""
    SLICES.mkdir(parents=True, exist_ok=True)
    p = SLICES / f"c{c:g}_{win}.jsonl"
    if not p.exists():
        subprocess.run([sys.executable, str(CODE / "proto/deadline/make_slice.py"), "--trace", "mooncake_toolagent",
                        "--start-s", f"{WINDOWS[win]:g}", "--wall-s", f"{36.0 / c:g}", "--compress", f"{c:g}",
                        "--seed", "0", "--max-prompt", "30000", "--out", str(p)], check=True,
                       stdout=subprocess.DEVNULL)
    log("slice", slice=p.name, sha256=sha(p))
    return p


def alone18(src: Path) -> Path:
    """Per class the 3 shortest and 3 longest rows by served_tokens (ties by rid); fewer than 6 in a class: halt."""
    rows = rows_of(src)
    out = []
    for k in ("short", "long", "very_long"):
        cl = sorted((r for r in rows if r["klass"] == k), key=lambda r: (r["served_tokens"], r["rid"]))
        if len(cl) < 6:
            raise Halt(f"{src.name} has {len(cl)} {k} rows, fewer than 6 (plan section 4 step 2)")
        out += cl[:3] + cl[-3:]
    p = src.with_name(src.stem + "_alone18.jsonl")
    p.write_text("".join(json.dumps(r) + "\n" for r in out))
    log("slice", slice=p.name, sha256=sha(p), rids=[r["rid"] for r in out])
    return p


def sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows_of(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ---- runs (run_e13.sh only)

class Rung:
    def __init__(self, name: str, mem_delta: float = 0.0):
        model, pf, df = RUNGS[name]
        self.name, self.model = name, str(G / model)
        self.pf, self.df = round(pf + mem_delta, 2), round(df + mem_delta, 2)
        self.tag = name + ("" if mem_delta == 0 else "lo")  # run_e13.sh names allow [A-Za-z0-9._]
        self.step = ENV.get("STEP0", "0.0100")
        self.ewma = self.r_opt = self.demote_rate = ""
        self.theta = self.L = None

    def env(self) -> dict:
        e = dict(ENV, HOST=HOST, RUNG=self.name, MODEL=self.model, PF_MEM=f"{self.pf:.2f}", DF_MEM=f"{self.df:.2f}",
                 DECODE_STEP=self.step, MODULE_SHA256=ENV["MODULE_SHA256"])
        for k, v in (("EWMA_INIT", self.ewma), ("R_OPT", self.r_opt), ("DEMOTE_RATE", self.demote_rate)):
            e.pop(k, None)
            if v:
                e[k] = v
        return e

    def run(self, item: str, name: str, launch_is_check: bool = False) -> Path | None:
        """One run_e13.sh item; returns the run dir, or None when the launch failed and launch_is_check is set."""
        if time.time() > END - 1800:
            raise Halt(f"{name}: within 30 min of the run end {ENV.get('END_UTC', '2026-12-10T02:30Z')}")
        rc = subprocess.run(["bash", str(HERE / "run_e13.sh"), f"calib_{HOST}", item], env=self.env()).returncode
        d = ROOT / name
        if rc == 1 and launch_is_check and not (d / "replay_exit.txt").exists():
            mem = [s for s in ("p0", "d0") if (d / f"{s}.log").exists()
                   and MEMFAIL.search((d / f"{s}.log").read_text(errors="replace"))]
            if mem:  # N2: only a memory failure at launch is a model failure
                log("launch_memory_failure", run=name, logs=mem)
                return None
            raise Halt(f"run_e13.sh exit 1 at the model check's launch of {name} without a memory error (N2)")
        if rc != 0:
            raise Halt(f"run_e13.sh exit {rc} on {item}")
        ex = (d / "replay_exit.txt").read_text().strip() if (d / "replay_exit.txt").exists() else "missing"
        if ex != "0":
            raise Halt(f"{name}: client exit {ex} (infrastructure, plan section 9)")
        passed_checks(d, item)
        return d

    def fifo(self, win: str, c: float, rep: str = "", check: bool = False) -> Path | None:
        name = f"e13_cal_{self.tag}_{win}_c{c:g}_fifo{rep}"
        return self.run(f"run:fifo:{name}:{cut(win, c)}", name, launch_is_check=check)


def passed_checks(d: Path, item: str) -> None:
    """B2 (D502): e13_pass.txt always; for run items nokey 0, and for audited arms 0 mismatches over > 0 picks."""
    if not (d / "e13_pass.txt").exists():
        raise Halt(f"{d.name}: no e13_pass.txt (run_e13.sh's post-run checks did not pass, D501)")
    kind, arm = item.split(":")[:2]
    if kind != "run":
        return
    nk = (d / "e13_nokey.txt").read_text().strip() if (d / "e13_nokey.txt").exists() else "missing"
    if nk != "0":
        raise Halt(f"{d.name}: nokey {nk}")
    if arm in AUDITED:
        a = json.loads((d / "e13_audit.json").read_text()) if (d / "e13_audit.json").exists() else {}
        if a.get("mismatches") != 0 or not a.get("audited"):
            raise Halt(f"{d.name}: audit {a.get('mismatches', 'missing')} mismatches over {a.get('audited')} picks")


# ---- readers (only what the plan allows)

def pools(d: Path) -> dict:
    out = {}
    for s in ("p0", "d0"):
        m = POOL.findall((d / f"{s}.log").read_text(errors="replace")) if (d / f"{s}.log").exists() else []
        out[s] = int(m[-1]) if m else None
    return out


def health(d: Path) -> dict:
    """Out-of-memory lines in either server log and request errors (closed legs are not errors, A1). A request whose
    room has a p0.log mh_fail line is a module drop, not an engine error; an mh_fail on any arm but capdrop (the
    never-drop arms) halts (D507 follow-up)."""
    oom = sum(len(OOM.findall((d / f"{s}.log").read_text(errors="replace"))) for s in ("p0", "d0")
              if (d / f"{s}.log").exists())
    p0 = (d / "p0.log").read_text(errors="replace") if (d / "p0.log").exists() else ""
    dropped = set(MHFAIL.findall(p0))
    arm = json.loads((d / "e13_arm.json").read_text()).get("arm") if (d / "e13_arm.json").exists() else None
    if dropped and arm != "capdrop":
        raise Halt(f"{d.name}: {len(dropped)} mh_fail rooms on the never-drop arm {arm}")
    recs = rows_of(d / "replay/requests.jsonl")
    err = [r for r in recs if r.get("error") is not None]
    drops = sum(str(r.get("room")) in dropped for r in err)
    return {"oom_lines": oom, "engine_errors": len(err) - drops, "module_drops": drops, "requests": len(recs)}


def on_time(d: Path, c: float) -> float:
    sc = [r for r in rows_of(d / "replay/requests.jsonl") if r["arrival_s"] >= WARM_TRACE_S / c]
    return sum(map(met, sc)) / len(sc)


def ttft_scored(d: Path, c: float) -> dict:
    return {r["rid"]: r["first_token_s"] - r["arrival_s"] for r in rows_of(d / "replay/requests.jsonl")
            if r["arrival_s"] >= WARM_TRACE_S / c and r.get("first_token_s") is not None and r.get("error") is None}


def picks(d: Path) -> list[dict]:
    out = []
    for x in (d / "p0.log").read_text(errors="replace").splitlines():
        i = x.find("TRANSFER_ORDER pick ")
        if i >= 0:
            out.append(dict(KV.findall(x[i:])))
    return out


def decode_step(d: Path) -> dict:
    """N1: run A's d0 Decode batch lines only; median of #running-req / gen throughput, guarded."""
    s = sorted(int(n) / float(g) for n, g in DECODE.findall((d / "d0.log").read_text(errors="replace"))
               if int(n) > 0 and float(g) > 0)
    if not s:
        raise Halt("no Decode batch lines in run A: no decode step")
    out = {"lines": len(s), "min": s[0], "p25": s[(len(s) - 1) // 4], "median": statistics.median(s)}
    if not STEP_RANGE[0] <= out["median"] <= STEP_RANGE[1]:
        log("decode_step", ok=False, **out)
        raise Halt(f"decode step median {out['median']:.4f} s outside {STEP_RANGE} (N1)")
    return out


def wall_s(d: Path) -> float:
    up = json.loads((d / "timing_up.json").read_text())
    down = json.loads((d / "timing_down.json").read_text())
    return down["down_end"] - up["launch_start"]


def mean_v1(dirs: list[Path], c: float) -> float:
    """Pooled mean V at k = 1 over the scored requests of the runs (step 6 only). Served is e9s_score.served, the
    function e13_score.py uses (D502 follow-up), so the scorer's recomputed winner cannot disagree."""
    from e9s_score import served  # imported here: only step 6 needs it
    vs = []
    for d in dirs:
        for r in rows_of(d / "replay/requests.jsonl"):
            if r["arrival_s"] < WARM_TRACE_S / c:
                continue
            vs.append(e13_replay.value(r["first_token_s"] - r["arrival_s"] if served(r) else None, r["slo"]))
    return sum(vs) / len(vs)


# ---- the ladder

def alone_steps(R: Rung) -> str | None:
    """Steps 1 (pool part) and 2. Returns 'model' (model check failed), 'budget' (very_long check failed) or None."""
    c1 = cut("c1", 1.0)  # alone runs ignore arrival times
    a = R.run(f"calib:e13_cal_{R.tag}_alone18:{alone18(c1)}:18", f"e13_cal_{R.tag}_alone18", launch_is_check=True)
    if a is None:
        log("model_check", rung=R.tag, ok=False, reason="launch failed with a memory error")
        return "model"
    pl = pools(a)
    ok = all(v is not None and v >= POOL_MIN for v in pl.values())
    log("model_check_pool", rung=R.tag, pools=pl, ok=ok, pf_mem=R.pf, df_mem=R.df)
    if not ok:
        return "model"
    recs = rows_of(a / "replay/requests.jsonl")
    ok_recs = [r for r in recs if r.get("first_token_s") is not None and r.get("error") is None]
    per = {}
    for k, b in (("short", 2.0), ("long", 6.0), ("very_long", 10.0)):
        t = [r["first_token_s"] - r["arrival_s"] for r in ok_recs if r["klass"] == k]
        per[k] = {"n": len(t), "median_s": statistics.median(t) if t else None, "at_most_0.7B":
                  bool(t) and statistics.median(t) <= 0.7 * b}
    th = [r["served_tokens"] / (r["prefill_prefill_finished_time"] - r["prefill_forward_entry_time"])
          for r in ok_recs if r.get("prefill_forward_entry_time") and r.get("prefill_prefill_finished_time")
          and r["prefill_prefill_finished_time"] > r["prefill_forward_entry_time"]]
    if len(th) < 18:
        raise Halt(f"theta from {len(th)} of 18 alone requests (missing forward times or failed requests)")
    R.theta = statistics.median(th)
    st = decode_step(a)
    R.step = f"{st['median']:.4f}"
    log("alone", rung=R.tag, per_class=per, theta_tok_s=R.theta, decode_step_s=R.step, decode_step_lines=st,
        alone_requests=len(recs))
    vl = per["very_long"]["median_s"]
    if vl is None or vl > VL_MAX_S:
        return "budget"
    import e5c_calib  # E9's validity checks and rule (D253, D254)
    chunk = e5c_calib.chunk_size((a / "p0.log").read_text(errors="replace"))
    if chunk is None:
        raise Halt(f"no chunked_prefill_size in {a / 'p0.log'} (D502 B1)")
    tokens = CALIB_TOKENS if chunk <= 0 else min(CALIB_TOKENS, chunk)
    src = SLICES / f"calib_alone_{R.tag}.jsonl"
    src.write_text("".join(json.dumps({"rid": f"calib_alone_{i}", "arrival_s": 0.0, "tokens": tokens,
                                       "served_tokens": tokens, "output": CALIB_OUTPUT, "klass": "short",
                                       "slo": 2.0}) + "\n" for i in range(ALONE_SENT)))
    notes = {"chunked_prefill_size": chunk, "source": str(a / "p0.log"), "tokens": tokens, "rows": ALONE_SENT,
             "rule": "e5c_plan calib_rows shape (D254 item 2; D502 B1)"}
    src.with_name(src.name + ".notes.json").write_text(json.dumps(notes, indent=1) + "\n")
    log("slice", slice=src.name, sha256=sha(src), notes=notes)
    d = R.run(f"calib:e13_cal_{R.tag}_alone_ropt:{src}:{ALONE_SENT}", f"e13_cal_{R.tag}_alone_ropt")
    e5c_calib.MIN_VALID = ALONE_N  # D500 Q4: 20 valid, not 10
    r_opt = e5c_calib.calibrate(d)
    r_opt["rule"] = (f"max of the first {ALONE_N} valid of {ALONE_SENT} alone repeats, rounded up to 3 sig. figures "
                     "(D253; D500 Q4; D502 B1)")
    (d / "r_opt.json").write_text(json.dumps(r_opt, indent=1) + "\n")
    if r_opt.get("chunked_prefill_size") != chunk:
        raise Halt(f"run R's chunked_prefill_size {r_opt.get('chunked_prefill_size')} != run A's {chunk}")
    if not r_opt.get("ok"):
        raise Halt(f"R_opt calibration not ok: {r_opt.get('verdict')}")
    R.r_opt = f"{float(r_opt['r_opt_bps']):g}"
    log("r_opt", rung=R.tag, r_opt_bps=R.r_opt, valid=r_opt["valid"], attempts=r_opt["attempts"],
        spread_max_over_min=r_opt.get("spread_max_over_min"))
    return None


def grid_step(R: Rung) -> tuple[float | None, float | None, list[float]]:
    """Steps 1 (c1 part), 3 and 4. Returns (chosen compress, compress_L, grid) or (None, None, grid) on a band miss.
    Raises Halt on a smoke failure; returns (None, ...) with grid [] when the model check's c1 run fails."""
    s = R.theta / THETA_REF
    grid = [sig3(x * s) for x in GRID_X]
    step = STEP_X * s
    log("grid", rung=R.tag, grid=grid, ext_step=sig3(step))
    d0 = R.fifo("c1", grid[0], check=True)
    h = None if d0 is None else health(d0)
    ok = d0 is not None and h["oom_lines"] == 0 and h["engine_errors"] == 0
    log("model_check_c1", rung=R.tag, compress=grid[0], ok=ok, health=h)
    if not ok:
        return None, None, []
    smokes(R, grid[0])
    share: dict[float, float] = {}

    def run_value(c):
        ot = []
        for w in ("c1", "c2"):
            d = d0 if (w == "c1" and c == grid[0]) else R.fifo(w, c)
            ot.append(on_time(d, c))
        share[c] = sum(ot) / 2
        log("load", rung=R.tag, compress=c, fifo_on_time_c1_c2=ot, mean=share[c])

    for c in grid:
        run_value(c)
    mid_used = False
    for ext in range(MAX_EXT + 1):
        inside = [c for c in share if BAND[0] <= share[c] <= BAND[1]]
        if inside:
            pick = min(inside, key=lambda c: (abs(share[c] - TARGET), c))
            light = min(grid, key=lambda c: (abs(share[c] - TARGET_L), c))  # N6: a grid value
            log("load_choice", rung=R.tag, compress=pick, compress_L=light, shares=share, extensions=ext)
            return pick, light, sorted(share)
        if ext == MAX_EXT:
            break
        if max(share.values()) < BAND[0]:
            nxt = sig3(min(share) - step)  # too little on time: lighter load
        elif min(share.values()) > BAND[1]:
            nxt = sig3(max(share) + step)  # too much on time: heavier load
        else:  # D500 Q6: the grid straddles the band; one midpoint, counted as an extension
            cs = sorted(share)
            pairs = [(a, b) for a, b in zip(cs, cs[1:], strict=False)
                     if min(share[a], share[b]) < BAND[0] and max(share[a], share[b]) > BAND[1]]
            if mid_used:  # one midpoint only (D500); a second straddle fails the rung
                break
            mid_used = True
            nxt = sig3((pairs[0][0] + pairs[0][1]) / 2) if pairs else None
            log("load_straddle", rung=R.tag, pair=pairs[0] if pairs else None, midpoint=nxt)
            if nxt is None or nxt in share:
                break
        if nxt <= 0:
            break
        run_value(nxt)
    log("load_choice", rung=R.tag, ok=False, reason="no grid value in the band", shares=share)
    return None, None, sorted(share)


def smokes(R: Rung, c: float) -> None:
    """Step 3: 20 requests of c1 per arm; health only. run_e13.sh halts on nokey or an audit mismatch (exit 3)."""
    R.ewma, R.demote_rate = R.r_opt, "ropt"  # Q3: smokes only
    src = cut("c1", c)
    for arm in SMOKES:
        name = f"e13_cal_{R.tag}_smoke_c{c:g}_{arm}"
        d = R.run(f"run:{arm}:{name}:{src}:20", name)
        h = health(d)
        res = {"arm": arm, "health": h, "nokey": (d / "e13_nokey.txt").read_text().strip(),
               "audit": (d / "e13_audit.json").exists()}
        if arm == "capdrop":
            step = float(R.step)
            capped = [p for p in picks(d) if p.get("failed") != "1" and p.get("class") not in (None, "none")
                      and float(p["key_now"]) + step > float(p["d"]) + 2 * RANK_BUDGET[int(float(p["class"]))]]
            drops = len(re.findall(r"TRANSFER_ORDER mh_fail .*kind=cap", (d / "p0.log").read_text(errors="replace")))
            res |= {"drop_lines": drops, "unfailed_picks_past_cap": len(capped),
                    "drop_path": "exercised" if drops else "not exercised (Q8)"}
            if capped and not drops:
                log("smoke", rung=R.tag, ok=False, **res)
                raise Halt(f"smoke {arm}: picks past the cap without a drop line")
        if h["engine_errors"] or h["oom_lines"]:
            log("smoke", rung=R.tag, ok=False, **res)
            raise Halt(f"smoke {arm} failed: {h}")
        log("smoke", rung=R.tag, ok=True, **res)
    R.ewma, R.demote_rate = "", ""


def binding_step(R: Rung, c: float) -> tuple[bool, list[Path]]:
    """Step 5 at the chosen compress, then step 7's rates. Returns (passed, the FIFO runs at c)."""
    a, b = R.fifo("c3", c), R.fifo("c3", c, rep="_r1")
    runs = [ROOT / f"e13_cal_{R.tag}_{w}_c{c:g}_fifo" for w in ("c1", "c2")] + [a, b]
    hs = {d.name: health(d) | {"pools": pools(d)} for d in (a, b)}
    pool_ok = all(h["oom_lines"] == 0 and h["engine_errors"] == 0 and
                  all(v is not None and v >= POOL_MIN for v in h["pools"].values()) for h in hs.values())
    ta, tb = ttft_scored(a, c), ttft_scored(b, c)
    ratios = [tb[i] / ta[i] for i in ta if i in tb and ta[i] > 0 and tb[i] > 0]
    ln_m = math.log(statistics.median(ratios)) if ratios else None
    pk = [p for d in runs for p in picks(d)]
    nready = [int(p["nready"]) for p in pk if p.get("nready") not in (None, "none")]
    if len(nready) != len(pk):
        raise Halt(f"{len(pk) - len(nready)} FIFO pick lines without nready=")
    share2 = sum(n >= 2 for n in nready) / len(nready) if nready else 0.0
    rep = [e13_replay.run(d, float(R.step), WARM_TRACE_S / c) for d in runs]
    dv = statistics.mean(r["gate_abs_dV_srpt_cap_vs_fifo"] for r in rep)
    ok_a, ok_b = share2 >= NREADY_MIN, dv >= DV_MIN
    log("binding", rung=R.tag, compress=c, pool_and_errors=hs, pool_ok=pool_ok, ln_m=ln_m, ln_m_matched=len(ratios),
        nready_share_ge2=share2, picks=len(nready), binding_a=ok_a, replay=rep, mean_abs_dV=dv, binding_b=ok_b)
    if not pool_ok:
        raise Halt("pool or error check failed at the chosen compress (Q5: model check at step 5)")
    R.ewma = f"{statistics.median(r['rate_bps'] for r in rep):.4g}"
    L = statistics.median(wall_s(d) for d in runs) / 3600
    log("rates", rung=R.tag, ewma_init_bps=R.ewma, L_hours=L, wall_s=[wall_s(d) for d in runs])
    R.L = L
    return ok_a and ok_b, runs


def demote_step(R: Rung, c: float) -> str:
    """Step 6 (host2): returns the winner in run_e13.sh's DEMOTE_RATE vocabulary, 'ropt' or 'ewma'."""
    dirs = {"demote_ropt": [], "demote_arr": []}
    for w in ("c3", "c4"):
        src = cut(w, c)
        for arm in ("demote_ropt", "demote_arr"):  # Q9: fixed order
            name = f"e13_cal_{R.tag}_tune_{w}_c{c:g}_{arm}"
            dirs[arm].append(R.run(f"run:{arm}:{name}:{src}", name))
    v = {arm: mean_v1(ds, c) for arm, ds in dirs.items()}
    win = "ropt" if v["demote_ropt"] >= v["demote_arr"] - TIE else "ewma"  # demote_arr runs on the EWMA
    log("demote_choice", rung=R.tag, compress=c, pooled_mean_V_k1=v, choice=win,
        runs={a: [d.name for d in ds] for a, ds in dirs.items()})
    return win


def ladder() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    rung = ENV.get("RUNG_START", "S1")
    follower = HOST == "host1"
    tried_low = False
    log("start", rung=rung, module_sha256=ENV["MODULE_SHA256"], step0=ENV.get("STEP0", "0.0100"),
        run_e13_sha256=sha(HERE / "run_e13.sh"), calib_py_sha256=sha(Path(__file__)), code_source=ENV.get("CODE_SRC"))
    delta = 0.0
    while rung:
        R = Rung(rung, delta)
        log("rung", rung=R.tag, model=R.model, pf_mem=R.pf, df_mem=R.df)
        fail = alone_steps(R)
        c = light = None
        if fail is None:
            c, light, grid = grid_step(R)
            if c is None and not grid:
                fail = "model"
            elif c is None:
                fail = "load"
        if fail is None:
            ok, runs = binding_step(R, c)
            fail = None if ok else "binding"
        if fail == "model":
            if follower and not tried_low:
                tried_low, delta = True, -0.05
                log("model_check_fallback", rung=rung, delta=delta)
                continue
            log("stop", reason=f"model check failed at {R.tag}" + (": host1 dropped as a stratum" if follower
                                                                    else " (Q5)"))
            return 4
        if fail:
            nxt = NEXT_MODEL[rung] if fail == "budget" else NEXT[rung]
            if follower:
                log("stop", reason=f"{fail} check failed at {R.tag}; host1 follows host2's rung (Q7)")
                return 4
            log("rung_fail", rung=R.tag, check=fail, next=nxt)
            if nxt is None:
                log("stop", reason="ladder exhausted below S4: tell the PI")
                return 4
            rung, delta = nxt, 0.0
            continue
        choice = demote_step(R, c) if not follower else None
        summary = {"host": HOST, "rung": R.tag, "model": R.model, "pf_mem": R.pf, "df_mem": R.df, "compress": c,
                   "compress_L": light, "L_hours": R.L, "ewma_init_bps": R.ewma, "r_opt_bps": R.r_opt,
                   "decode_step_s": R.step, "theta_tok_s": R.theta, "demote_rate": choice,
                   "slices": {p.name: sha(p) for p in sorted(SLICES.glob("*.jsonl"))}}
        (ROOT / "calib_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        log("done", **summary)
        return 0
    return 4


def check_rungs(s02: str, s01: str) -> int:
    """N3, at arming: host1's rung (S<n> or S<n>lo) must be host2's final rung S<n>."""
    r02, r01 = (json.loads(Path(p).read_text())["rung"] for p in (s02, s01))
    ok = r01.removesuffix("lo") == r02 and "lo" not in r02
    print(json.dumps({"host2": r02, "host1": r01, "match": ok}))
    return 0 if ok else 1


if __name__ == "__main__" and sys.argv[1:2] == ["--check-rungs"]:
    sys.exit(check_rungs(*sys.argv[2:4]))
if __name__ == "__main__":
    try:
        sys.exit(ladder())
    except Halt as e:
        log("halt", reason=str(e))
        sys.exit(3)
    except Exception as e:  # a crash never selects a branch (D271): halt for the PI (N4: exit 3)
        import traceback
        log("halt", reason=f"crash: {type(e).__name__}: {e}", traceback=traceback.format_exc())
        sys.exit(3)
