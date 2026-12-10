"""run_e13.sh (proto/engine_shed/run_e13.sh; E13_PLAN v0.4) on the stub lab (tests/stub_lab.py): stub launch.sh
records the server environment, a stub replay_direct.py records its argv. Checked: every arm's server environment,
client order and e13_arm.json; that the module's Config accepts each arm's recorded environment and gives the
intended setting; the refusals before any launch (nothing is created under runs/)."""

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from stub_lab import lab  # noqa: E402,F401  (run_e5.sh's stub lab)

SRC_E13 = ROOT / "proto" / "deadline" / "src" / "transfer_order_e13.py"
spec = importlib.util.spec_from_file_location("transfer_order_e13_run", SRC_E13)
e13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e13)
SHA = __import__("hashlib").sha256(SRC_E13.read_bytes()).hexdigest()
BASE = {"HOST": "host2", "DECODE_STEP": "0.0120", "MODULE_SHA256": SHA, "EWMA_INIT": "3.1e8", "R_OPT": "1.23e9",
        "RUNG": "S1", "PF_MEM": "0.40", "DF_MEM": "0.80", "SGLANG_TIMEOUT_KEEP_ALIVE": "60"}


LAUNCH_STUB = """#!/bin/bash
# stub launch.sh: `up DIR` records the server environment (and the memory fractions) and logs the config line and one
# window line (nokey from $STUB_NOKEY, default 0); `down DIR` does nothing
[ "$1" = up ] || exit 0
env | grep '^SGLANG_TRANSFER_ORDER' | sort > "$2/server_env.txt"
echo "PF_MEM=$PF_MEM DF_MEM=$DF_MEM" > "$2/mem.txt"
echo "[t PID1] TRANSFER_ORDER config Config(order='$SGLANG_TRANSFER_ORDER')" > "$2/p0.log"
echo "[t PID1] TRANSFER_ORDER window shard=0 wall_s=1 sends=0 nokey=${STUB_NOKEY:-0} now=1" >> "$2/p0.log"
"""
REPLAY_STUB = """import sys, pathlib
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
(out / "argv.txt").write_text(" ".join(sys.argv[1:]))
(out / "requests.jsonl").write_text("")
_fail = __import__("os").environ.get("STUB_REPLAY_FAIL", "")  # names whose replay exits 1
sys.exit(1 if out.parent.name in _fail.split(",") else int(__import__("os").environ.get("STUB_REPLAY_EXIT", "0")))
"""
AUDIT_STUB = """import json, os, sys
a = sys.argv[1:]
open(os.environ["STUB_AUDIT_LOG"], "a").write(" ".join(a) + "\\n") if os.environ.get("STUB_AUDIT_LOG") else None
mode = os.environ.get("STUB_AUDIT", "ok")
if mode != "nofile":
    json.dump({"audited": int(mode != "zero"), "mismatches": int(mode == "bad")}, open(a[a.index("--json") + 1], "w"))
sys.exit(1 if mode in ("bad", "nofile") else 0)
"""


def _setup(lb, real_audit=False):
    (lb.src / "launch.sh").write_text(LAUNCH_STUB)
    (lb.src / "replay_direct.py").write_text(REPLAY_STUB)
    if real_audit:
        shutil.copy(ROOT / "proto" / "engine_shed" / "e13_audit.py", lb.src)
    else:
        (lb.src / "e13_audit.py").write_text(AUDIT_STUB)
    tree = lb.home / "himyslos-gpu" / "engine" / "sglang_e13"
    (tree / "sglang" / "srt" / "disaggregation").mkdir(parents=True)
    (tree / "sglang" / "__init__.py").write_text("")
    (tree / "sglang" / "srt" / "disaggregation" / "transfer_order.py").write_text(SRC_E13.read_text())
    shutil.copy(ROOT / "proto" / "engine_shed" / "run_e13.sh", lb.src)
    (lb.src / "e13").mkdir()
    (lb.src / "e13" / "w.jsonl").write_text("{}\n")
    (lb.home / "himyslos-g0m" / "qwen3b").mkdir()
    return lb.home / "himyslos-gpu" / "runs" / "e13" / "dry"


def _run(lb, *items, **env):
    e = {"HOME": str(lb.home), "PATH": lb.path} | env
    return subprocess.run(["bash", str(lb.src / "run_e13.sh"), "dry", *items], env=e, capture_output=True,
                          text=True, timeout=60)


def _server_env(d):
    return dict(x.split("=", 1) for x in (d / "server_env.txt").read_text().splitlines())


# arm -> (order, scav_order, scav_g, ewma_init, mh_rate, client) under DEMOTE_RATE
WANT = {
    "fifo": ("fifo", None, None, 3.1e8, None, "fifo"),
    "srpt_cap": ("srpt_cap", None, None, 3.1e8, None, "edf"),
    "hf": ("hot_first", None, None, 3.1e8, None, "edf"),
    "demote_arr": ("mh_scav", "arrival", math.inf, 3.1e8, None, "mh"),
    "demote_ropt": ("mh_scav", "arrival", math.inf, 3.1e8, 1.23e9, "mh"),  # EWMA_INIT as in E9 (D498)
}
TUNED = {"demote": ("arrival", math.inf), "cascade": ("least_late", math.inf), "niyama": ("edf", math.inf),
         "capdrop": ("arrival", 2.0)}


@pytest.mark.parametrize("demote_rate", ("ewma", "ropt"))
def test_every_arm_environment_client_and_record(lab, demote_rate):  # noqa: F811
    runs = _setup(lab)
    arms = list(WANT) + list(TUNED)
    items = [f"run:{a}:e13_h2_e0_{a}:w.jsonl" for a in arms] + ["calib:e13_h2_alone:w.jsonl:20"]
    r = _run(lab, *items, **BASE, DEMOTE_RATE=demote_rate, SGLANG_TRANSFER_ORDER_MH_RATE_BPS="7")  # must not leak
    assert r.returncode == 0, r.stdout + r.stderr
    want = dict(WANT)
    for a, (so, g) in TUNED.items():
        want[a] = ("mh_scav", so, g) + ((3.1e8, None) if demote_rate == "ewma" else (3.1e8, 1.23e9)) + ("mh",)
    for a in arms:
        d = runs / f"e13_h2_e0_{a}"
        env = _server_env(d)
        c = e13.Config.from_env(env)  # the module accepts the harness's environment for every arm
        order, so, g, ewma, mhr, client = want[a]
        assert (c.order, c.scav_order, c.scav_g, c.ewma_init_bps, c.mh_rate_bps) == (order, so, g, ewma, mhr), a
        assert c.decode_step_s == 0.012 and c.throttle_bps is None
        argv = (d / "replay" / "argv.txt").read_text()
        assert f"--transfer-order {client}" in argv and "--order-keys" in argv, a  # every arm, fifo too (D498 B1)
        assert "--close-budgets 4" in argv, a  # amendment A1 (D498 B2)
        assert (d / "mem.txt").read_text() == "PF_MEM=0.40 DF_MEM=0.80\n"
        assert (d / "e13_nokey.txt").read_text() == "0\n"
        assert (d / "e13_audit.json").exists() == (order in ("hot_first", "srpt_cap", "mh_scav")), a
        rec = json.loads((d / "e13_arm.json").read_text())
        assert rec["arm"] == a and rec["host"] == "host2" and rec["order"] == order and rec["module_sha256"] == SHA
        assert rec["scav_order"] == (so or "") and rec["decode_step_s"] == "0.0120"
        assert len(rec["slice_sha256"]) == 64
        if a in TUNED:
            assert rec["rate_source"] == demote_rate
        prov = (d / "provenance.txt").read_text()
        assert f"E13 ARM={a} HOST=host2" in prov
    argv = (runs / "e13_h2_alone" / "replay" / "argv.txt").read_text()
    assert "--alone 20 --alone-idle-s 5" in argv and "--transfer-order fifo" in argv
    assert "--order-keys" not in argv and "--close-budgets" not in argv  # replay_direct refuses both with --alone
    assert _server_env(runs / "e13_h2_alone")["SGLANG_TRANSFER_ORDER"] == "fifo"


@pytest.mark.parametrize("env,item,msg", [
    ({"HOST": ""}, "run:hf:e13_x_e0_hf:w.jsonl", "HOST must be"),
    ({"HOST": "host4"}, "run:hf:e13_x_e0_hf:w.jsonl", "HOST must be"),
    ({"DECODE_STEP": ""}, "run:hf:e13_x_e0_hf:w.jsonl", "DECODE_STEP"),
    ({"THR": "3e8"}, "run:hf:e13_x_e0_hf:w.jsonl", "without a throttle"),
    ({"SGLANG_TIMEOUT_KEEP_ALIVE": ""}, "run:hf:e13_x_e0_hf:w.jsonl", "SGLANG_TIMEOUT_KEEP_ALIVE must be 60"),
    ({"SGLANG_TIMEOUT_KEEP_ALIVE": "5"}, "run:hf:e13_x_e0_hf:w.jsonl", "SGLANG_TIMEOUT_KEEP_ALIVE must be 60"),
    ({"SGLANG_TIMEOUT_KEEP_ALIVE": "600"}, "calib:e13_x_alone:w.jsonl:5", "SGLANG_TIMEOUT_KEEP_ALIVE must be 60"),
    ({"MODULE_SHA256": ""}, "run:hf:e13_x_e0_hf:w.jsonl", "MODULE_SHA256"),
    ({"MODULE_SHA256": "0" * 64}, "run:hf:e13_x_e0_hf:w.jsonl", "not the armed"),
    ({}, "run:srpt:e13_x_e0_srpt:w.jsonl", "unknown arm"),
    ({}, "run:fifo_late:e13_x_e0_fifo_late:w.jsonl", "unknown arm"),
    ({}, "run:hf:e13_x_e0_srpt_cap:w.jsonl", "NAME must be"),
    ({"EWMA_INIT": ""}, "run:hf:e13_x_e0_hf:w.jsonl", "needs EWMA_INIT"),
    ({"EWMA_INIT": ""}, "run:demote_arr:e13_x_e0_demote_arr:w.jsonl", "needs EWMA_INIT"),
    ({"R_OPT": ""}, "run:demote_ropt:e13_x_e0_demote_ropt:w.jsonl", "needs R_OPT"),
    ({}, "run:cascade:e13_x_e0_cascade:w.jsonl", "needs DEMOTE_RATE"),
    ({"DEMOTE_RATE": "fixed"}, "run:capdrop:e13_x_e0_capdrop:w.jsonl", "needs DEMOTE_RATE"),
    ({"DEMOTE_RATE": "ropt", "R_OPT": ""}, "run:niyama:e13_x_e0_niyama:w.jsonl", "needs R_OPT"),
    ({}, "calib:e13_x_alone:w.jsonl", "calib needs"),
    ({"RUNG": ""}, "run:hf:e13_x_e0_hf:w.jsonl", "RUNG must be"),
    ({"RUNG": "S5"}, "run:hf:e13_x_e0_hf:w.jsonl", "RUNG must be"),
    ({"PF_MEM": ""}, "run:hf:e13_x_e0_hf:w.jsonl", "PF_MEM must be"),
    ({"DF_MEM": "1.2"}, "run:hf:e13_x_e0_hf:w.jsonl", "DF_MEM must be"),
    ({}, "stock:e13_x", "unknown kind"),
])
def test_refusals_before_any_launch(lab, env, item, msg):  # noqa: F811
    runs = _setup(lab)
    ok = "run:fifo:e13_x_e0_fifo:w.jsonl"  # a valid item first: nothing may run before the refusal
    r = _run(lab, ok, item, **(BASE | env))
    assert r.returncode == 2 and msg in r.stdout, r.stdout + r.stderr
    assert not runs.exists()


def test_a_tree_without_the_e13_module_is_refused(lab):  # noqa: F811
    runs = _setup(lab)
    to = lab.home / "himyslos-gpu" / "engine" / "sglang_e13" / "sglang" / "srt" / "disaggregation" / "transfer_order.py"
    to.write_text((ROOT / "proto" / "deadline" / "src" / "transfer_order_e9.py").read_text())
    r = _run(lab, "run:fifo:e13_x_e0_fifo:w.jsonl", **BASE)
    assert r.returncode == 2 and "not the armed" in r.stdout and not runs.exists()


def test_no_auditor_is_refused(lab):  # noqa: F811
    runs = _setup(lab)
    (lab.src / "e13_audit.py").unlink()
    r = _run(lab, "run:hf:e13_x_e0_hf:w.jsonl", **BASE)
    assert r.returncode == 2 and "e13_audit.py" in r.stdout and not runs.exists()


@pytest.mark.parametrize("mode,msg", [("bad", "order audit mismatch"), ("nofile", "no e13_audit.json"),
                                      ("zero", "the audit checked no picks")])
def test_audit_fails_closed(lab, mode, msg):  # noqa: F811
    """D498: an audit mismatch or a missing audit file stops the runner after that run; later items never launch.
    D501 D2: so does an audit with zero picks on an audited arm. A halted run gets no pass marker (D501 D1)."""
    runs = _setup(lab)
    r = _run(lab, "run:hf:e13_x_e0_hf:w.jsonl", "run:fifo:e13_x_e0_fifo:w.jsonl", **BASE, STUB_AUDIT=mode)
    assert r.returncode == 3 and msg in r.stdout and msg in (runs / "STOPPED").read_text()
    assert (runs / "e13_x_e0_hf" / "replay_exit.txt").exists() and not (runs / "e13_x_e0_fifo").exists()
    assert not (runs / "e13_x_e0_hf" / "e13_pass.txt").exists()


def test_audit_runs_with_the_arms_scav_settings(lab, tmp_path):  # noqa: F811
    _setup(lab)
    log = tmp_path / "audit_argv.txt"
    r = _run(lab, "run:capdrop:e13_x_e0_capdrop:w.jsonl", "run:srpt_cap:e13_x_e0_srpt_cap:w.jsonl", **BASE,
             DEMOTE_RATE="ewma", STUB_AUDIT_LOG=str(log))
    assert r.returncode == 0, r.stdout
    calls = log.read_text().splitlines()
    assert "--step 0.0120 --scav-order arrival --scav-g 2 --json" in calls[0] and "--scav-order" not in calls[1]


def test_the_real_auditor_halts_a_run_without_picks(lab):  # noqa: F811
    """D501 D2 (replaces the D498 expectation that a run without picks passes): the real auditor finds no picks in the
    stub's log, so the runner halts and writes no pass marker."""
    runs = _setup(lab, real_audit=True)
    r = _run(lab, "run:cascade:e13_x_e0_cascade:w.jsonl", **BASE, DEMOTE_RATE="ewma")
    assert r.returncode == 3 and "the audit checked no picks (audited=0" in r.stdout, r.stdout + r.stderr
    assert json.loads((runs / "e13_x_e0_cascade" / "e13_audit.json").read_text())["audited"] == 0
    assert not (runs / "e13_x_e0_cascade" / "e13_pass.txt").exists()


def test_nokey_above_zero_halts(lab):  # noqa: F811
    runs = _setup(lab)
    r = _run(lab, "run:fifo:e13_x_e0_fifo:w.jsonl", "run:hf:e13_x_e0_hf:w.jsonl", **BASE, STUB_NOKEY="2")
    assert r.returncode == 3 and "nokey 2 > 0" in r.stdout and not (runs / "e13_x_e0_hf").exists()


def test_reentry_skips_complete_runs_and_refuses_partial_ones(lab):  # noqa: F811
    """D496: after a K update the runner is started again on the same RUN; finished items are skipped, keyed on a
    complete run dir; a partial run dir is refused before any launch and left as it is."""
    runs = _setup(lab)
    items = ["run:fifo:e13_x_e0_fifo:w.jsonl", "run:hf:e13_x_e0_hf:w.jsonl"]
    assert _run(lab, *items, **BASE).returncode == 0
    first = (runs / "e13_x_e0_fifo" / "timing_up.json").read_text()
    r = _run(lab, *items, "run:srpt_cap:e13_x_e0_srpt_cap:w.jsonl", **BASE)
    assert r.returncode == 0, r.stdout
    assert "skip e13_x_e0_fifo" in r.stdout and "skip e13_x_e0_hf" in r.stdout
    assert (runs / "e13_x_e0_fifo" / "timing_up.json").read_text() == first  # not relaunched
    assert (runs / "e13_x_e0_srpt_cap" / "replay_exit.txt").exists()
    assert all((runs / n / "e13_pass.txt").exists() for n in ("e13_x_e0_fifo", "e13_x_e0_hf", "e13_x_e0_srpt_cap"))
    partial = runs / "e13_x_e1_hf"
    partial.mkdir()
    (partial / "e13_arm.json").write_text(json.dumps({"arm": "hf"}))  # crashed before its replay ended
    r = _run(lab, "run:fifo:e13_x_e1_fifo:w.jsonl", "run:hf:e13_x_e1_hf:w.jsonl", **BASE)
    assert r.returncode == 2 and "not a complete hf run" in r.stdout
    assert not (runs / "e13_x_e1_fifo").exists() and sorted(p.name for p in partial.iterdir()) == ["e13_arm.json"]
    wrong = runs / "e13_x_e2_hf"
    wrong.mkdir()
    for f in ("replay_exit.txt", "e13_arm.json", "e13_pass.txt"):
        (wrong / f).write_text(json.dumps({"arm": "srpt_cap"}) if f == "e13_arm.json" else "0\n")
    (wrong / "replay").mkdir()
    (wrong / "replay" / "requests.jsonl").write_text("")
    r = _run(lab, "run:hf:e13_x_e2_hf:w.jsonl", **BASE)
    assert r.returncode == 2 and "not a complete hf run" in r.stdout  # a complete dir of another arm is not a skip


def test_reentry_refuses_a_run_halted_after_its_replay(lab):  # noqa: F811
    """D501 D1: a run halted by its post-run checks has every replay file but no pass marker. Re-entry refuses it
    (the PI decides) instead of skipping it as done, and leaves it as it is."""
    runs = _setup(lab)
    r = _run(lab, "run:hf:e13_x_e0_hf:w.jsonl", **BASE, STUB_AUDIT="bad")
    assert r.returncode == 3
    halted = runs / "e13_x_e0_hf"
    before = sorted(p.name for p in halted.iterdir())
    assert {"e13_arm.json", "replay_exit.txt", "replay"} <= set(before) and "e13_pass.txt" not in before
    r = _run(lab, "run:hf:e13_x_e0_hf:w.jsonl", "run:fifo:e13_x_e0_fifo:w.jsonl", **BASE)
    assert r.returncode == 2 and "not a complete hf run" in r.stdout and "skip" not in r.stdout
    assert sorted(p.name for p in halted.iterdir()) == before and not (runs / "e13_x_e0_fifo").exists()


def test_calib_writes_the_pass_marker_and_is_skipped_on_reentry(lab):  # noqa: F811
    runs = _setup(lab)
    assert _run(lab, "calib:e13_x_alone:w.jsonl:5", **BASE).returncode == 0
    assert (runs / "e13_x_alone" / "e13_pass.txt").exists()
    r = _run(lab, "calib:e13_x_alone:w.jsonl:5", **BASE)
    assert r.returncode == 0 and "skip e13_x_alone" in r.stdout


@pytest.mark.parametrize("item,name", [("run:fifo:e13_x_e0_fifo:w.jsonl", "e13_x_e0_fifo"),
                                       ("run:hf:e13_x_e0_hf:w.jsonl", "e13_x_e0_hf"),
                                       ("calib:e13_x_alone:w.jsonl:5", "e13_x_alone")])
def test_no_pass_marker_after_a_failed_replay(lab, item, name):  # noqa: F811
    """SD3 (ops, 2026-12-08): a replay that exits non-zero leaves no pass marker, for run and calib items alike, so
    re-entry refuses the dir instead of skipping it."""
    runs = _setup(lab)
    r = _run(lab, item, **BASE, STUB_REPLAY_EXIT="1")
    d = runs / name
    assert (d / "replay_exit.txt").read_text().strip() == "1" and not (d / "e13_pass.txt").exists(), r.stdout
    assert "no pass marker" in r.stdout
    r = _run(lab, item, **BASE)
    assert r.returncode == 2 and "not a complete" in r.stdout and not (d / "e13_pass.txt").exists()


def test_two_consecutive_replay_failures_halt(lab):  # noqa: F811
    """Plan halt rule (ruling 2026-12-08): one replay exit other than 0 moves on; two items in a row halt the host
    (exit 3, STOPPED) before the next item launches. A success in between resets the count."""
    runs = _setup(lab)
    items = [f"run:fifo:e13_x_e{k}_fifo:w.jsonl" for k in range(5)]
    r = _run(lab, *items, **BASE, STUB_REPLAY_FAIL="e13_x_e0_fifo,e13_x_e2_fifo")
    assert r.returncode == 0, r.stdout  # fail, pass, fail, pass, pass: never two in a row
    assert [(runs / f"e13_x_e{k}_fifo" / "e13_pass.txt").exists() for k in range(5)] == [False, True, False, True, True]
    assert not (runs / "STOPPED").exists()
    items = [f"run:fifo:e13_x_e{k}_fifo:w.jsonl" for k in range(5, 9)]
    r = _run(lab, *items, **BASE, STUB_REPLAY_FAIL="e13_x_e6_fifo,e13_x_e7_fifo")
    assert r.returncode == 3 and "second consecutive replay exit" in (runs / "STOPPED").read_text()
    assert (runs / "e13_x_e5_fifo" / "e13_pass.txt").exists() and not (runs / "e13_x_e8_fifo").exists()


def test_keep_alive_is_recorded_and_unset_is_refused(lab):  # noqa: F811
    """D506 addendum 2: every run dir records SGLANG_TIMEOUT_KEEP_ALIVE=60; with the variable unset nothing starts."""
    runs = _setup(lab)
    assert _run(lab, "run:fifo:e13_x_e0_fifo:w.jsonl", "calib:e13_x_alone:w.jsonl:5", **BASE).returncode == 0
    for n in ("e13_x_e0_fifo", "e13_x_alone"):
        assert json.loads((runs / n / "e13_arm.json").read_text())["keep_alive_s"] == "60"
        assert "SGLANG_TIMEOUT_KEEP_ALIVE=60" in (runs / n / "provenance.txt").read_text().splitlines()
    env = {k: v for k, v in BASE.items() if k != "SGLANG_TIMEOUT_KEEP_ALIVE"}
    r = _run(lab, "run:fifo:e13_x_e1_fifo:w.jsonl", **env)
    assert r.returncode == 2 and "got 'unset'" in r.stdout and not (runs / "e13_x_e1_fifo").exists()


def test_repeat_and_rerun_suffixes(lab):  # noqa: F811
    """D501 SN4: _rep<k> names a repeat, _r<k> a rerun; any other suffix is refused before any launch."""
    runs = _setup(lab)
    assert _run(lab, "run:fifo:e13_x_e0_fifo_rep1:w.jsonl", "run:fifo:e13_x_e0_fifo_r1:w.jsonl",
                **BASE).returncode == 0
    r = _run(lab, "run:fifo:e13_x_e0_fifo_repx:w.jsonl", **BASE)
    assert r.returncode == 2 and "_rep<k>" in r.stdout and not (runs / "e13_x_e0_fifo_repx").exists()


# ---- replay_direct.py --close-budgets (amendment A1, D498 B2)

def _replay_direct():
    from stub_lab import _replay_direct as load  # it puts proto/deadline/replay.py in sys.modules first
    return load()


def test_client_close_time_default_unchanged_and_e13_flag():
    rd = _replay_direct()
    rows = [{"arrival_s": 3.0, "slo": 2.0}, {"arrival_s": 30.0, "slo": 10.0}, {"arrival_s": 12.0, "slo": 6.0}]
    assert rd.close_after_s(rows) == 30.0 + 10.0 + rd.GRACE_S == 45.0  # E5 to E9: last arrival + max budget + 5 s
    assert rd.close_after_s(rows, 4.0) == 70.0  # E13: last arrival + 4 x max budget (40 s)


@pytest.mark.parametrize("extra", (["--close-budgets", "0"], ["--close-budgets", "nan"],
                                   ["--close-budgets", "4", "--alone", "3"]))
def test_client_close_flag_refusals(tmp_path, extra):
    rd = _replay_direct()
    sl = tmp_path / "s.jsonl"
    sl.write_text("{}\n")
    with pytest.raises(SystemExit):
        rd.main(["--slice", str(sl), "--arm", "fifo", "--out", str(tmp_path / "o")] + extra)
