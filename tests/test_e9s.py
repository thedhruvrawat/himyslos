"""E9 alternative S scorer v1.0 (proto/engine_shed/e9s_score.py; DESIGN_ENGINE_SHED S.3, S.4, S.8; D336, D337,
D339). Synthetic run directories only (run_e5.sh's layout, as tests/test_e5_score.py builds them), no engine."""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ES = ROOT / "proto" / "engine_shed"
sys.path.insert(0, str(ES))
spec = importlib.util.spec_from_file_location("e9s_score", ES / "e9s_score.py")
E = importlib.util.module_from_spec(spec)
sys.modules["e9s_score"] = E
spec.loader.exec_module(E)
import e9_plan as PL  # noqa: E402

CLASSES = (("short", 2.0, 0), ("long", 6.0, 1), ("very_long", 10.0, 2))
BASE = "throttle_bps=None, alpha=0.2, poll_s=0.001, period_s=10.0, decode_step_s=0.01, ewma_init_bps=477000000.0"
CFG = {
    "fifo": f"order='fifo', {BASE}, mh_rate_bps=None, scav_order=None, scav_g=None",
    "mh_opt": f"order='mh', {BASE}, mh_rate_bps=2160000000.0, scav_order=None, scav_g=None",
    "mh_scav": f"order='mh_scav', {BASE}, mh_rate_bps=2160000000.0, scav_order='arrival', scav_g=2.0",
    "mh_reorder": f"order='mh_scav', {BASE}, mh_rate_bps=2160000000.0, scav_order='arrival', scav_g=inf",
    "fifo_late": f"order='fifo_late', {BASE}, mh_rate_bps=None, scav_order=None, scav_g=None",
    "fifo_mh": f"order='fifo_mh', {BASE}, mh_rate_bps=2160000000.0, scav_order=None, scav_g=None",
}
PIDS = itertools.count(10**6, 2)
CLOCK = itertools.count(1000)
N = 30


def arm_of(name: str) -> str:
    return next(a for a in ("mh_reorder", "mh_scav", "mh_opt", "fifo_late", "fifo_mh", "fifo") if name.endswith(a))


def run(root: Path, name: str, met: int, late=0, late_scav=0, cap_scav=0, cap_kept=0, walk=0, late_fail=0, cfg=None,
        extra=(),
        n=N, start=None, pid=None, sha=None, late_s=3.0, tags=True, deadline="100.000000", klass=None,
        bgwait=(), window_nokey=0, send_s=0.2):
    """n scored requests (classes cycling short, long, very_long) by role, in this order: `met` on time, `late` served
    late and kept, `late_scav` served late from the background (a scav line), `cap_scav` scav then failed at the
    cap, `cap_kept` failed at the cap without a scav line, `walk` failed by the walk (no kind=), `late_fail` failed by
    the late scan (kind=late). Plus a warm-up row.
    bgwait: (index, wait_ub_s) pairs logged for those rooms."""
    arm = arm_of(name)
    roles = (["met"] * met + ["late"] * late + ["late_scav"] * late_scav + ["cap_scav"] * cap_scav
             + ["cap_kept"] * cap_kept + ["walk"] * walk + ["late_fail"] * late_fail)
    assert len(roles) == n, (name, len(roles))
    d = root / name
    (d / "replay").mkdir(parents=True)
    p = next(PIDS) if pid is None else pid
    lines = [f"[t PID{p}] start", f"[t PID{p}] TRANSFER_ORDER config Config({cfg if cfg is not None else CFG[arm]})"]
    recs = []
    scav_arm = arm in ("mh_scav", "mh_reorder")
    for i, role in enumerate(roles):
        cl, slo, rank = CLASSES[i % 3]
        a, room = 61.0 + i, 1000 + i
        r = {"rid": i, "room": room, "klass": cl, "slo": slo, "arrival_s": a, "served_tokens": 1000,
             "first_token_s": a + 0.5, "end_s": a + 1.5, "completion_tokens": 11, "finish": "length", "error": None,
             "http_status": 200, "prefill_forward_entry_time": 1.0, "prefill_prefill_finished_time": 2.0}
        if role in ("late", "late_scav"):
            r["first_token_s"], r["end_s"] = a + slo + late_s, a + slo + late_s + 1.0
        failed = role in ("cap_scav", "cap_kept", "walk", "late_fail")
        if failed:
            r.update(first_token_s=None, end_s=a + 9.0, completion_tokens=0, finish="abort",
                     error="deadline_exceeded: transfer order mh x")
        if role in ("late_scav", "cap_scav"):
            lines.append(f"[t PID{p}] TRANSFER_ORDER scav shard=0 room={room} remaining=1 deadline=1 rate=1 now=1 "
                         f"late_room={room} t_late=1 bg=arrival")
        if role in ("cap_scav", "cap_kept"):
            lines.append(f"[t PID{p}] TRANSFER_ORDER mh_fail shard=0 room={room} order=mh_scav remaining=1 "
                         f"deadline=1 cap=2 g=2.0 step=0.01 now=3 kind=cap")
        if role == "late_fail":
            lines.append(f"[t PID{p}] TRANSFER_ORDER mh_fail shard=0 room={room} order={arm} remaining=1 "
                         f"deadline=1 cap=1 g=0.000000 step=0.01 now=3 kind=late")
        if role == "walk":
            lines.append(f"[t PID{p}] TRANSFER_ORDER mh_fail shard=0 room={room} remaining=1 deadline=1 rate=1 "
                         f"step=0.01 now=1 late_room={room} t_late=1")
        for j, w in bgwait:
            if j == i:
                lines.append(f"[t PID{p}] TRANSFER_ORDER bgwait shard=0 room={room} seq=1 bg_room=7 bg_t0=1 bg_t1=2 "
                             f"head=1 wait_ub_s={w} now=2")
        tag = ""
        if scav_arm and tags:
            tag = " bg=1 kept_ready=0" if role == "late_scav" else " bg=0 kept_ready=0"
        k = rank if klass is None else klass
        lines.append(f"[t PID{p}] TRANSFER_ORDER pick shard=0 order=x room={room} seq={i} bytes=1 remaining=1 "
                     f"deadline={deadline} class={k} rate=nan rooms=1 ready=1 last=1 now=1 thread=t{tag}")
        if not failed:
            lines.append(f"[t PID{p}] TRANSFER_ORDER send shard=0 room={room} last=1 bytes=100000000 t0=1 t1=2 "
                         f"send_s={send_s}")
        recs.append(r)
    recs.append({"rid": n, "room": 1000 + n, "klass": "short", "slo": 2.0, "arrival_s": 1.0, "served_tokens": 10,
                 "first_token_s": 1.5, "end_s": 2.0, "completion_tokens": 2, "finish": "length", "error": None})
    lines.append(f"[t PID{p}] TRANSFER_ORDER window shard=0 wall_s=1 sends=1 nokey={window_nokey} now=1")
    lines += list(extra)
    win = name.split("_")[2]
    (d / "replay" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "replay" / "run.json").write_text(json.dumps({"slice_sha256": sha or f"sha_{win}"}))
    (d / "replay_exit.txt").write_text("0\n")
    (d / "p0.log").write_text("\n".join(lines) + "\n")
    (d / "d0.log").write_text(f"[t PID{p + 1}] y\n")
    (d / "pids.txt").write_text(f"p0 {p}\nd0 {p + 1}\n")
    (d / "timing_replay.json").write_text(json.dumps({"replay_start": float(next(CLOCK) if start is None else start),
                                                      "replay_end": 0.0}))
    return d


def default_spec(kind, k, arm):
    f = 14 + k % 2  # fifo on time
    return {"fifo": dict(met=f, late=N - f),
            "mh_opt": dict(met=20, walk=10),
            "mh_scav": dict(met=20, late_scav=6, cap_scav=4),
            "mh_reorder": dict(met=19, late_scav=11),
            "fifo_late": dict(met=16, late_fail=14),
            "fifo_mh": dict(met=18, walk=12)}[arm]


def windows(root, kind="w", ks=None, spec=default_spec, arms=E.ARMS):
    for k in (K for K in (ks if ks is not None else E.K_RANGE[kind])):
        for arm in PL.rotated(k):
            if arm in arms:
                kw = spec(kind, k, arm)
                if kw is not None:
                    run(root, f"e9s_c0.1_{kind}{k}_{arm}", **kw)


def plan(kinds=("w", "d")):
    return {f"{kind}{k}": {"slice": PL.slice_name(kind, k), "sha256": f"sha_{kind}{k}", "arms": PL.rotated(k)}
            for kind in kinds for k in E.K_RANGE[kind]}


def score(root, **kw):
    runs, _ = E.collect([root], kw.pop("rerun", []))
    order = E.order_check(runs, kw.pop("plan", plan()), kw.pop("cut", 0))
    fam = E.family(runs, kw.pop("slices", None), order)
    return runs, order, fam


# ---- constants and pins

def test_v1_settings_and_budget_table():
    assert (E.V1_ORDER, E.V1_G, E.REORDER_ORDER) == ("arrival", 2.0, "arrival")
    assert E.WANT["mh_reorder"]["scav_g"] == math.inf and E.WANT["mh_scav"]["scav_g"] == 2.0
    ms = importlib.util.spec_from_file_location("make_slice_e9s", ROOT / "proto" / "deadline" / "make_slice.py")
    m = importlib.util.module_from_spec(ms)
    ms.loader.exec_module(m)
    assert E.BUDGET == {name: b for name, b, _ in m.CLASSES}


def test_v1_settings_match_the_screen_result():
    js = ROOT / "results" / "e5twin_scav" / "results" / "e5twin_scav" / "20261128-082441" / "scav_score.json"
    if not js.exists():
        pytest.skip(f"{js} is git-ignored and absent here: V1_ORDER and V1_G not checked against the screen (D339)")
    got = json.loads(js.read_text())
    assert (got["order"], float(got["G"])) == (E.V1_ORDER, E.V1_G)


def test_e5_score_hash_check(monkeypatch):
    E.check_e5_score()
    monkeypatch.setattr(E, "E5_SCORE_PIN", "0" * 64)
    with pytest.raises(SystemExit):
        E.check_e5_score()


def test_name_pattern_and_k_ranges():
    assert E.key_of("e9s_c0.1_w9_mh_reorder") == ("w", 9, "mh_reorder")
    assert E.key_of("e9s_c0.1_d3_fifo") == ("d", 3, "fifo")
    assert E.key_of("e9s_c0.1_w0_edf_late") is None and E.key_of("c0.1_w0_fifo") is None
    for bad in ("e9s_c0.1_w10_fifo", "e9s_c0.1_d4_fifo"):
        with pytest.raises(ValueError):
            E.key_of(bad)


def test_pct_equals_numpy_on_finite_and_handles_inf():
    rng = np.random.default_rng(1)
    for n in (1, 2, 7, 50):
        xs = list(rng.normal(size=n))
        for q in (50, 90, 99):
            assert E.pct(xs, q) == pytest.approx(float(np.percentile(xs, q)))
    assert E.pct([1.0, math.inf], 50) == math.inf and E.pct([1.0, 2.0, math.inf], 50) == 2.0
    assert E.pct([1.0, math.inf, math.inf], 25) == math.inf and E.pct([], 50) is None


# ---- reruns, config and plumbing refusals

def test_rerun_rule(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    run(a, "e9s_c0.1_w0_fifo", 10, late=20)
    run(a, "e9s_c0.1_w0_mh_opt", 10, walk=20, cfg=CFG["fifo"])  # refused: wrong config
    run(b, "e9s_c0.1_w0_mh_opt", 10, walk=20)
    runs, rep = E.collect([a], [b])
    assert runs[("w", 0, "mh_opt")]["refuse"] == [] and rep[0]["old_refused_for"]
    run(c, "e9s_c0.1_w0_fifo", 10, late=20)
    with pytest.raises(ValueError, match="replaces a scorable run"):
        E.collect([a], [c])
    with pytest.raises(ValueError, match="duplicate run"):
        E.collect([a, c])


@pytest.mark.parametrize("arm,cfg,want", [
    ("fifo", CFG["mh_opt"], "order"), ("mh_opt", CFG["mh_opt"].replace("2160000000.0", "2000000000.0"), "mh_rate"),
    ("mh_scav", CFG["mh_scav"].replace("scav_g=2.0", "scav_g=1.0"), "scav_g"),
    ("mh_scav", CFG["mh_scav"].replace("'arrival'", "'cap'"), "scav_order"),
    ("mh_reorder", CFG["mh_reorder"].replace("scav_g=inf", "scav_g=2.0"), "scav_g"),
    ("mh_reorder", CFG["mh_reorder"].replace("'arrival'", "'srpt'"), "scav_order"),
    ("fifo", CFG["fifo"].replace("scav_g=None", "scav_g=2.0"), "scav_g"), ("fifo", "", "order")])
def test_config_refusals(tmp_path, arm, cfg, want):
    kw = {"fifo": dict(met=10, late=20), "mh_opt": dict(met=10, walk=20), "mh_scav": dict(met=10, late_scav=20),
          "mh_reorder": dict(met=10, late_scav=20)}[arm]
    d = run(tmp_path, f"e9s_c0.1_w0_{arm}", cfg=cfg, **kw)
    assert any(want in x for x in E.load(d, arm)["refuse"])
    assert E.load(run(tmp_path / "ok", f"e9s_c0.1_w0_{arm}", **kw), arm)["refuse"] == []
    (d / "p0.log").write_text((d / "p0.log").read_text().replace("TRANSFER_ORDER config", "x"))
    assert "no TRANSFER_ORDER config line in p0.log" in E.load(d, arm)["refuse"]


SCAV = "[t PID1] TRANSFER_ORDER scav shard=0 room=1000 remaining=1"
CAP = "[t PID1] TRANSFER_ORDER mh_fail shard=0 room=1000 remaining=1 kind=cap"
WALK = "[t PID1] TRANSFER_ORDER mh_fail shard=0 room=1000 remaining=1"
BGW = "[t PID1] TRANSFER_ORDER bgwait shard=0 room=1000 seq=1 wait_ub_s=0.1"


@pytest.mark.parametrize("arm,kw,want", [
    ("fifo", dict(met=10, late=20, extra=[SCAV]), "fifo with a scav, mh_fail or bgwait line"),
    ("fifo", dict(met=10, late=20, extra=[BGW]), "fifo with a scav, mh_fail or bgwait line"),
    ("mh_opt", dict(met=10, walk=20, extra=[SCAV]), "mh_opt with a scav, kind= or bgwait line"),
    ("mh_opt", dict(met=10, walk=19, cap_kept=1), "mh_opt with a scav, kind= or bgwait line"),
    ("mh_opt", dict(met=10, walk=20, extra=[BGW]), "mh_opt with a scav, kind= or bgwait line"),
    ("mh_scav", dict(met=10, late_scav=19, walk=1), "mh_scav with a walk failure"),
    ("mh_reorder", dict(met=10, late_scav=19, cap_scav=1), "mh_reorder with an mh_fail line"),
    ("mh_scav", dict(met=10, late_scav=20, tags=False), "pick lines without bg= or kept_ready="),
    ("mh_scav", dict(met=10, late_scav=20, extra=[CAP]), "a cap or late abort of a met room"),
    ("mh_scav", dict(met=10, late_scav=20, deadline="nan"), "no deadline, no class rank"),
    ("mh_opt", dict(met=10, walk=20, klass="inf"), "no deadline, no class rank"),
    ("fifo", dict(met=10, late=20, klass=3), "no deadline, no class rank"),
    ("mh_scav", dict(met=10, late_scav=20, window_nokey=2), "module nokey count 2"),
])
def test_plumbing_refusals(tmp_path, arm, kw, want):
    assert any(want in x for x in E.load(run(tmp_path, f"e9s_c0.1_w0_{arm}", **kw), arm)["refuse"]), want


def test_pick_refusals_background_while_kept_ready_return_to_kept_and_drain_exempt(tmp_path):
    p = 7
    bad_bg = [f"[t PID{p}] TRANSFER_ORDER scav shard=0 room=1029 remaining=1",
              f"[t PID{p}] TRANSFER_ORDER pick shard=0 order=x room=1029 seq=1 deadline=1.0 class=2 last=0 bg=1 "
              f"kept_ready=2"]
    r = E.load(run(tmp_path / "a", "e9s_c0.1_w0_mh_scav", 29, late_scav=1, extra=bad_bg, pid=p), "mh_scav")
    assert any("background picks while a kept head was ready" in x for x in r["refuse"])
    back = [f"[t PID{p}] TRANSFER_ORDER pick shard=0 order=x room=1029 seq=2 deadline=1.0 class=2 last=0 bg=0 "
            f"kept_ready=0"]  # room 1029 had its scav line: bg=0 is a return to kept
    r = E.load(run(tmp_path / "b", "e9s_c0.1_w0_mh_scav", 29, late_scav=1, extra=back, pid=p), "mh_scav")
    assert any("returning to kept" in x for x in r["refuse"])
    drain = [f"[t PID{p}] TRANSFER_ORDER pick shard=0 order=x room=1029 seq=3 deadline=1.0 class=2 last=0 bg=1 "
             f"kept_ready=3"]  # after the room's mh_fail line: a Failed drain, exempt from both
    r = E.load(run(tmp_path / "c", "e9s_c0.1_w0_mh_scav", 29, cap_scav=1, extra=drain, pid=p), "mh_scav")
    assert r["refuse"] == []


def test_no_scav_lines_is_flagged_not_refused(tmp_path):
    r = E.load(run(tmp_path, "e9s_c0.1_w0_mh_scav", 30), "mh_scav")
    assert r["refuse"] == [] and r["no_scav_lines"] is True


def test_shared_pid_refuses_both_runs(tmp_path):
    run(tmp_path, "e9s_c0.1_w0_fifo", 10, late=20, pid=5000)
    run(tmp_path, "e9s_c0.1_w1_fifo", 10, late=20, pid=5001)  # its p0 PID is the first run's d0 PID
    run(tmp_path, "e9s_c0.1_w2_fifo", 10, late=20)
    runs, _ = E.collect([tmp_path])
    for k in (0, 1):
        assert any("shares server PID 5001" in x for x in runs[("w", k, "fifo")]["refuse"])
    assert runs[("w", 2, "fifo")]["refuse"] == []


# ---- run order

def test_order_check_in_order_out_of_order_windows_and_no_plan(tmp_path):
    windows(tmp_path / "ok", "w")
    runs, _ = E.collect([tmp_path / "ok"])
    oc = E.order_check(runs, plan(("w",)))
    assert (oc["checked"], oc["ok"], oc["problems"], oc["cut_runs"]) == (True, True, [], [])
    assert E.order_check(runs, None)["ok"] is False
    p = plan(("w",))
    p["w3"]["arms"] = list(reversed(p["w3"]["arms"]))
    assert any("not the k mod 6 rotation" in x for x in E.order_check(runs, p)["problems"])
    first, second = PL.rotated(2)[:2]  # make w2's second run start before its first
    runs[("w", 2, second)]["replay_start"] = runs[("w", 2, first)]["replay_start"] - 0.5
    probs = E.order_check(runs, plan(("w",)))["problems"]
    assert any(x.startswith("w2: runs started out of the stored order") for x in probs), probs
    runs2, _ = E.collect([tmp_path / "ok"])
    runs2[("w", 5, "fifo")]["slice_sha256"] = "other"
    assert any("w5_fifo: slice sha256 other" in x for x in E.order_check(runs2, plan(("w",)))["problems"])


def test_windows_out_of_stored_order_and_reruns_after_originals(tmp_path):
    for i, k in enumerate((1, 0)):  # w1 runs before w0
        for j, arm in enumerate(PL.rotated(k)):
            run(tmp_path / "a", f"e9s_c0.1_w{k}_{arm}", **default_spec("w", k, arm), start=10 * i + j)
    runs, _ = E.collect([tmp_path / "a"])
    p = {w: plan(("w",))[w] for w in ("w0", "w1")}
    assert any("w1 started before w0" in x for x in E.order_check(runs, p)["problems"])
    run(tmp_path / "b", "e9s_c0.1_w0_mh_opt", 10, walk=20, cfg=CFG["fifo"], start=100)
    run(tmp_path / "r", "e9s_c0.1_w0_mh_opt", 10, walk=20, start=50)  # a rerun that started before w1's runs
    runs, _ = E.collect([tmp_path / "b"], [tmp_path / "r"])
    runs[("w", 1, "fifo")] = {"replay_start": 60.0, "refuse": [], "pids": set()}
    assert any("did not start after every original" in x for x in E.order_check(runs, {})["problems"])


def test_no_plan_makes_the_family_not_scorable(tmp_path):
    windows(tmp_path, "w")
    runs, order, fam = score(tmp_path, plan=None)
    assert fam["scorable"] is False and any("not checked" in x for x in fam["refused"])


# ---- family

def test_family_end_to_end_outcome_1_over_10_windows(tmp_path):
    windows(tmp_path, "w")
    runs, order, fam = score(tmp_path, plan=plan(("w",)))
    assert fam["scorable"], fam.get("refused")
    t = fam["tests"]
    a, n = t["H9a mh_scav/fifo"], t["H9n mh_scav/mh_opt"]
    assert t["n"] == 10 and a["p"] == pytest.approx(1 / 1024) and a["holm_p"] == pytest.approx(2 / 1024)
    assert n["p"] == pytest.approx(1 / 1024) and n["holm_p"] == pytest.approx(2 / 1024)  # Holm over two
    assert a["pass"] and n["pass"] and n["ci"] == pytest.approx([1.0, 1.0])
    assert fam["victims_served_share"] == pytest.approx(0.6)
    assert fam["outcome"].startswith("1: serving late keeps the gain")
    assert fam["outcome"].endswith("w0 to w9 same windows as E5, not fresh (10 windows); d0 to d3 fresh (0 windows)")
    assert set(fam["d_left_out"]) == {"d0", "d1", "d2", "d3"}
    assert fam["fifo_band"]["inside"]
    sens = E.sensitivities(runs, fam)
    assert sens["d only (fresh)"] == "no qualifying windows" and sens["w only (not fresh)"]["n"] == 10
    rep = E.reported(runs, fam, None)  # over 10 windows here; S.8 prices mh_reorder on its ten w runs
    assert rep["mh_reorder/fifo"]["gm"] == pytest.approx(math.exp(np.mean([math.log(19 / (14 + k % 2))
                                                                            for k in range(10)])))
    assert rep["per_window"]["w0"]["mh_scav/mh_opt"] == {"ratio": 1.0, "sign": 0}


def test_family_over_14_windows_with_d_left_out_and_sensitivities(tmp_path):
    windows(tmp_path, "w")
    windows(tmp_path, "d")
    runs, order, fam = score(tmp_path)
    assert fam["scorable"] and fam["tests"]["n"] == 14 and fam["d_left_out"] == {}
    assert "(10 windows); d0 to d3 fresh (4 windows)" in fam["outcome"]
    for k in range(4):  # mh_reorder's d runs cut (D340): its rows still come from its ten w runs
        shutil.rmtree(tmp_path / f"e9s_c0.1_d{k}_mh_reorder")
    runs = E.collect([tmp_path])[0]
    assert E.order_check(runs, plan())["ok"] is False  # cut runs without a declared cut
    assert E.reported(runs, E.family(runs, None, E.order_check(runs, plan(), 2)), None)["mh_reorder/fifo"]["gm"] > 1
    sens = E.sensitivities(runs, fam)
    d_only = sens["d only (fresh)"]
    assert d_only["n"] == 4 and d_only["H9a mh_scav/fifo"]["p"] == pytest.approx(1 / 16)
    assert sens["w only (not fresh)"]["n"] == 10 and sens["label"] == "sensitivity, not tested"


def test_d_windows_refused_missing_or_failing_their_check_are_left_out(tmp_path):
    def spec(kind, k, arm):
        if kind == "d" and k == 0 and arm == "mh_opt":
            return dict(met=20, walk=10, cfg=CFG["fifo"])  # refused
        if kind == "d" and k == 1 and arm == "mh_scav":
            return None  # missing
        if kind == "d" and k == 2 and arm == "fifo":
            return dict(met=14, late=N - 14, sha="other")  # window check: different slices
        return default_spec(kind, k, arm)
    windows(tmp_path, "w")
    windows(tmp_path, "d", spec=spec)
    runs, order, fam = score(tmp_path, plan=plan(("w",)))
    assert fam["scorable"] and fam["windows"][-1] == "d3" and fam["tests"]["n"] == 11
    lo = fam["d_left_out"]
    assert "mh_opt refused" in lo["d0"][0] and lo["d1"] == ["no mh_scav run"]
    assert lo["d2"] == ["runs of one window used different slices"]


def test_a_refused_w_run_makes_the_family_unscorable(tmp_path):
    windows(tmp_path, "w", spec=lambda kind, k, arm: dict(met=20, walk=10, cfg=CFG["fifo"])
            if (k, arm) == (4, "mh_opt") else default_spec(kind, k, arm))
    runs, order, fam = score(tmp_path, plan=plan(("w",)))
    assert fam["scorable"] is False and any("e9s_c0.1_w4_mh_opt" in x for x in fam["refused"])
    windows(tmp_path / "m", "w", arms=("fifo", "mh_opt"))
    assert score(tmp_path / "m")[2]["complete"] is False


def test_window_check_with_the_slice_scored_count(tmp_path):
    windows(tmp_path / "r", "w")
    sl = tmp_path / "slices"
    for k in range(10):
        f = sl / PL.slice_name("w", k)
        f.parent.mkdir(parents=True, exist_ok=True)
        n = N + (k == 6)
        f.write_text("".join(json.dumps({"arrival_s": 61.0 + i}) + "\n" for i in range(n)))
    fam = score(tmp_path / "r", plan=plan(("w",)), slices=sl)[2]
    assert fam["scorable"] is False and any(x == "w6: scored count differs from the slice's 31"
                                            for x in fam["refused"])


def _outcome(tmp_path, spec):
    windows(tmp_path, "w", spec=spec)
    return score(tmp_path, plan=plan(("w",)))[2]


def test_outcome_1b_when_most_victims_fail_at_the_cap(tmp_path):
    fam = _outcome(tmp_path, lambda kind, k, arm: dict(met=20, late_scav=3, cap_scav=7)
                   if arm == "mh_scav" else default_spec(kind, k, arm))
    assert fam["outcome"].startswith("1b: the gain holds, but the cap failed most victims at G = 2")
    assert fam["victims_served_share"] == pytest.approx(0.3)


def test_outcome_2_with_and_without_a_cost(tmp_path):
    fam = _outcome(tmp_path / "a", lambda kind, k, arm: dict(met=19 + k % 2, late_scav=6, cap_scav=5 - k % 2)
                   if arm == "mh_scav" else default_spec(kind, k, arm))  # mh_scav/mh_opt 0.95 or 1.0
    assert fam["outcome"].startswith("2: non-inferiority to mh_opt not shown")
    assert "not read as a cost" in fam["outcome"]
    fam = _outcome(tmp_path / "b", lambda kind, k, arm: dict(met=17, late_scav=6, cap_scav=7)
                   if arm == "mh_scav" else default_spec(kind, k, arm))
    assert "its CI's upper end is below 1, so it is read as a cost" in fam["outcome"]


def test_outcome_3_both_branches_and_the_null_rule(tmp_path):
    fam = _outcome(tmp_path / "a", lambda kind, k, arm: dict(met=15, late=15) if arm == "fifo"
                   else dict(met=15, walk=15) if arm == "mh_opt"
                   else dict(met=15, late_scav=10, cap_scav=5) if arm == "mh_scav" else default_spec(kind, k, arm))
    assert fam["outcome"].startswith("3: E5c's gain not replicated on these windows")
    assert "no gain above 3%" in fam["outcome"]
    fam = _outcome(tmp_path / "b", lambda kind, k, arm: dict(met=15 - k % 2, late_scav=10, cap_scav=5 + k % 2)
                   if arm == "mh_scav" else default_spec(kind, k, arm))
    assert fam["outcome"].startswith("3: E5c's gain does not survive serving late on these windows")


def test_h9n_hand_case_shift_and_ci_and_guard_against_mh_opt(tmp_path):
    num = [{"met": 97, "attainment": 0.97, "scored": 100, "per_class": {c: [97, 100] for c in E.S.CLASSES}}] * 10
    den = [{"met": 100, "attainment": 1.0, "scored": 100, "per_class": {c: [100, 100] for c in E.S.CLASSES}}] * 10
    h = E.non_inferiority(num, den)
    assert h["p"] == pytest.approx(1 / 1024) and h["ci"] == pytest.approx([0.97, 0.97])
    assert h["guard_ok"] is False  # 3 points below mh_opt in every class
    def spec(kind, k, arm):  # 90 per run: mh_scav 58 against mh_opt's 60 (0.967), one long request short of each
        return {"fifo": dict(met=42 + k % 2, late=48 - k % 2, n=90), "mh_opt": dict(met=60, walk=30, n=90),
                "mh_scav": dict(met=58, late_scav=20, cap_scav=12, n=90),
                "mh_reorder": dict(met=58, late_scav=32, n=90), "fifo_late": dict(met=48, late_fail=42, n=90),
                "fifo_mh": dict(met=54, walk=36, n=90)}[arm]
    fam = _outcome(tmp_path, spec)
    n = fam["tests"]["H9n mh_scav/mh_opt"]
    assert n["ci"][0] > 0.95 and n["holm_p"] < 0.05 and not n["pass"]
    assert n["label"].startswith("no pass, with the class loss stated")


def test_minimum_victim_rule(tmp_path):
    fam = _outcome(tmp_path, lambda kind, k, arm: dict(met=20, late=10) if arm == "mh_scav"
                   else default_spec(kind, k, arm))
    n = fam["tests"]["H9n mh_scav/mh_opt"]
    assert n["tested"] is False and n["p"] == 1.0 and n["label"].startswith("not tested (minimum-victim rule")
    assert fam["tests"]["H9a mh_scav/fifo"]["holm_p"] == pytest.approx(2 / 1024)  # Holm stays over two
    assert fam["outcome"].startswith("2:")


def test_victims_include_cap_failures_without_a_scav_line(tmp_path):
    r = E.load(run(tmp_path, "e9s_c0.1_w0_mh_scav", 20, late_scav=4, cap_scav=2, cap_kept=4), "mh_scav")
    assert r["refuse"] == [] and (r["victims_n"], r["victims_served_n"]) == (10, 4)
    assert (r["lines"]["cap_kept"]["scored"], r["lines"]["cap_bg"]["scored"]) == (4, 2)
    assert r["cap_kept_share"] == pytest.approx(4 / 30) and r["failed_module"] == pytest.approx(6 / 30)


def test_metrics_on_hand_records(tmp_path):
    r = E.load(run(tmp_path, "e9s_c0.1_w0_mh_scav", 26, late_scav=3, cap_scav=1, late_s=7.0), "mh_scav")
    # late_scav rooms 26, 27, 28 are very_long, short and long; each TTFT is its budget + 7 s
    assert sorted(r["lateness"]) == pytest.approx([7.0, 7.0, 7.0])
    assert r["late_tail_with_failures"]["max"] == math.inf and r["late_tail_with_failures"]["p99"] == math.inf
    assert r["late_tail_with_failures"]["p50"] == pytest.approx(7.0)  # [7, 7, 7, inf]
    assert r["late_tail"] == {"n": 3, "p50": 7.0, "p90": 7.0, "p99": 7.0, "max": 7.0}
    # against the cap (1 + 2) x budget only the short one is beyond: 9 > 6 (long 13 < 18, very_long 17 < 30)
    assert r["cap_excess"]["n"] == 1 and r["cap_excess"]["max"] == pytest.approx(3.0) and r["beyond_cap_n"] == 1
    assert r["tpot_median"] == pytest.approx(0.1) and r["served"] == pytest.approx(29 / 30)
    f = E.load(run(tmp_path / "f", "e9s_c0.1_w0_fifo", 20, late=10, late_s=20.0), "fifo")
    assert f["beyond_cap_n"] == 6  # budget + 20 > 3 x budget for short and long; very_long's 30 is not above 30
    fam = _outcome(tmp_path / "fam", lambda kind, k, arm: dict(met=14, late=16, late_s=20.0) if arm == "fifo"
                   else default_spec(kind, k, arm))
    rows = [E.collect([tmp_path / "fam"])[0][("w", k, "fifo")] for k in (0,)]
    assert fam["pooled"]["fifo"]["beyond_cap_share"] == pytest.approx(rows[0]["beyond_cap_n"] / 30)


def test_bgwait_statistics_and_the_inversion_reading(tmp_path):
    waits = [(0, 0.8), (1, 0.6), (2, 0.1)]
    r = E.load(run(tmp_path / "r", "e9s_c0.1_w0_mh_scav", 20, late_scav=6, cap_scav=4, bgwait=waits), "mh_scav")
    assert r["bgwait"] == {"n": 3, "sum": pytest.approx(1.5), "p50": pytest.approx(0.6), "p99": pytest.approx(0.796),
                           "max": 0.8}
    assert (r["kept_n"], r["kept_hi_n"], r["kept_hi_on_time_n"]) == (20, 2, 2)
    cost = lambda kind, k, arm: (dict(met=17, late_scav=6, cap_scav=7, bgwait=waits) if arm == "mh_scav"  # noqa: E731
                                 else default_spec(kind, k, arm))
    fam = _outcome(tmp_path / "a", cost)
    b = fam["bgwait_reading"]
    assert b["kept_hi_share_mh_scav"] == pytest.approx(2 / 17) and b["kept_hi_on_time_mh_scav"] == 1.0
    assert b["sentence"] == "priority inversion is a likely contributor (descriptive, not tested)"
    fam = _outcome(tmp_path / "b", lambda kind, k, arm: dict(met=20, late_scav=6, cap_scav=4, bgwait=waits)
                   if arm == "mh_scav" else default_spec(kind, k, arm))
    assert fam["tests"]["H9n mh_scav/mh_opt"]["pass"] and fam["bgwait_reading"]["sentence"] == "not named"


def test_confound_label_fifo_band_and_mh_reorder_status(tmp_path):
    fam = _outcome(tmp_path / "a", lambda kind, k, arm: dict(met=20, late_scav=6, cap_scav=4, send_s=0.25)
                   if arm == "mh_scav" else default_spec(kind, k, arm))
    a = fam["tests"]["H9a mh_scav/fifo"]
    assert a["confounded"] and a["rate_ratio"] == pytest.approx(0.8) and "rate-confounded" in a["label"]
    fam = _outcome(tmp_path / "b", lambda kind, k, arm: dict(met=5, late=25) if arm == "fifo"
                   else default_spec(kind, k, arm))
    assert not fam["fifo_band"]["inside"] and fam["tests"]["H9a mh_scav/fifo"]["label"].endswith("(outside band)")
    windows(tmp_path / "c", "w", arms=E.FAMILY_ARMS)
    runs, order, fam = score(tmp_path / "c", plan=None)
    runs[("w", 0, "mh_reorder")] = None
    order = {"ok": True, "problems": []}
    runs = E.collect([tmp_path / "c"])[0]
    fam = E.family(runs, None, order)
    rep = E.reported(runs, fam, None)
    assert rep["mh_reorder/fifo"] == "void: mh_reorder's w runs cut (D344 step 6)"
    assert rep["fifo_mh/fifo_late"] == "void: fifo_mh's w runs cut (D344 step 5)"
    assert rep["fifo_late/fifo"] == "not run: no fifo_late w runs"
    assert fam["tests"]["H9s mh_opt/fifo_late"]["computed"] is False


def test_drift_check_against_e5s_fifo(tmp_path):
    windows(tmp_path / "e9", "w")
    for k in range(10):
        run(tmp_path / "e5", f"c0.1_w{k}_fifo", 20 if k == 3 else 14, late=N - (20 if k == 3 else 14))
    runs = E.collect([tmp_path / "e9"])[0]
    e5 = E.S.collect([tmp_path / "e5"])[0]
    d = E.drift(runs, e5)
    assert d["label"] == "drift check, not a gate" and d["outside"] == ["w3"]
    w3 = d["windows"][3]
    assert (w3["diff"], w3["bar"]) == (15 - 20, pytest.approx(E.S.AA_BAR_MIN))
    assert E.drift(runs, None)["checked"] is False


# S.4's planning figures (two decimals) and this procedure's exact values, at seed 0
S4 = {(10, 0.090, "H9a", 1.10): (0.85, None), (10, 0.090, "H9a", 1.05): (0.33, None),
      (10, 0.061, "H9a", 1.05): (0.62, None), (10, 0.090, "H9n", 1.00): (0.37, 0.52),
      (10, 0.061, "H9n", 1.00): (0.66, 0.80), (10, 0.090, "H9n", 0.98): (None, 0.26),
      (10, 0.061, "H9n", 0.98): (None, 0.44), (14, 0.090, "H9a", 1.05): (0.47, None),
      (14, 0.090, "H9n", 1.00): (0.52, 0.65), (14, 0.061, "H9a", 1.05): (0.80, None),
      (14, 0.061, "H9n", 1.00): (0.84, 0.92)}
THREE = {(10, 0.090, "H9a", 1.10): (0.8485, 0.921), (10, 0.090, "H9n", 1.00): (0.367, 0.517),
         (14, 0.061, "H9n", 1.00): (0.835, 0.919), (14, 0.090, "H9a", 1.05): (0.4695, 0.6185)}  # exact (of 2,000)


def test_power_figures_reproduce_s4():
    got = {(r["n"], r["sd"], r["test"], r["true_ratio"]): (r["power_p025"], r["power_p05"])
           for r in E.power_figures(10) + E.power_figures(14)}
    for key, (a, b) in S4.items():  # S.4 rounds half up (0.835 -> 0.84), so compare within half a unit
        if a is not None:
            assert abs(got[key][0] - a) <= 0.005 + 1e-9, key
        if b is not None:
            assert abs(got[key][1] - b) <= 0.005 + 1e-9, key
    for key, v in THREE.items():
        assert got[key] == pytest.approx(v, abs=1e-9), key


def test_score_output_is_json_with_the_spec_keys(tmp_path, monkeypatch):
    windows(tmp_path / "r", "w")
    for k in range(10):
        run(tmp_path / "e5", f"c0.1_w{k}_fifo", 14, late=N - 14)
    monkeypatch.setattr(E, "power_figures", lambda n: [{"n": n}])  # the figures have their own test
    res = E.score([tmp_path / "r"], plan=plan(("w",)), e5_roots=[tmp_path / "e5"])
    assert list(res) == ["amendment", "label", "reruns", "order_check", "family", "sensitivities", "reported", "runs"]
    assert res["amendment"] == "E9 S v1.0" and res["label"] == "hardware" and res["family"]["scorable"]
    assert res["family"]["expected_config"]["mh_reorder"] == {"scav_order": "arrival", "scav_g": "inf"}
    json.dumps(res)
    out = tmp_path / "o" / "e9s.json"
    monkeypatch.setattr(sys, "argv", ["e9s_score.py", str(tmp_path / "r"), "--json", str(out)])
    E.main()  # no --plan: not scorable, still written
    assert json.loads(out.read_text())["family"]["scorable"] is False
    assert (tmp_path / "o" / "e9s.txt").read_text().startswith("E9 S v1.0 family: not scorable")


# ---- review fixes (docs/review/REVIEW_E9S_CODE_2026-11-28.md; D342)

def test_engine_failed_rooms_drain_is_exempt_from_the_pick_refusals(tmp_path):
    """The review's repro case 1: a scav line, a bg=1 pick, then a bg=0 drain pick of a room the engine failed."""
    p = 7
    drain = [f"[t PID{p}] TRANSFER_ORDER pick shard=0 order=x room=1029 seq=2 deadline=1.0 class=2 last=0 bg=0 "
             f"kept_ready=0",
             f"[t PID{p}] TRANSFER_ORDER pick shard=0 order=x room=1029 seq=3 deadline=1.0 class=2 last=0 bg=1 "
             f"kept_ready=2"]
    d = run(tmp_path, "e9s_c0.1_w0_mh_scav", 29, late_scav=1, extra=drain, pid=p)
    f = d / "replay" / "requests.jsonl"
    recs = [json.loads(x) for x in f.read_text().splitlines()]
    recs[29].update(first_token_s=None, finish="abort", error="Decode transfer failed for request x")
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    r = E.load(d, "mh_scav")
    assert r["refuse"] == [] and r["errors"]["engine_abort"] == 1


def test_a_deadline_that_is_not_finite_is_no_key(tmp_path):
    r = E.load(run(tmp_path, "e9s_c0.1_w0_mh_scav", 10, late_scav=20, deadline="inf"), "mh_scav")
    assert any("no deadline, no class rank" in x for x in r["refuse"])


def test_sensitivities_carry_the_victims_share(tmp_path):
    windows(tmp_path, "w")
    windows(tmp_path, "d")
    runs, order, fam = score(tmp_path)
    sens = E.sensitivities(runs, fam)
    for name in ("w only (not fresh)", "d only (fresh)"):
        assert sens[name]["victims"]["served_share"] == pytest.approx(0.6)


def test_no_silent_skips_in_the_order_and_count_checks(tmp_path):
    windows(tmp_path / "r", "w")
    f = tmp_path / "r" / "e9s_c0.1_w2_fifo" / "replay" / "run.json"
    f.write_text("{}")
    runs = E.collect([tmp_path / "r"])[0]
    probs = E.order_check(runs, plan(("w",)))["problems"]
    assert probs == ["w2_fifo: no slice sha256 in run.json, so its slice is not checked (D342 M4)"]
    f.write_text(json.dumps({"slice_sha256": "sha_w2"}))
    sl = tmp_path / "slices"
    sl.mkdir()
    fam = score(tmp_path / "r", plan=plan(("w",)), slices=sl)[2]
    assert fam["scorable"] is False and "w0: no slice file v3/c0.1_w0.jsonl: scored count not checked" in fam["refused"]
    fam = score(tmp_path / "r", plan=plan(("w",)))[2]
    assert fam["scorable"] and fam["scored_count_check"] == "not checked (no --slices)"
    res = {"family": fam, "order_check": {"checked": False, "ok": False, "problems": []}}
    txt = E.summary(res)
    assert "run order: not checked (no --plan)" in txt and "scored counts: not checked (no --slices)" in txt


# ---- amendment A1 (D343, D344): fifo_late, fifo_mh, H9s and the new metrics

@pytest.mark.parametrize("arm,kw,want", [
    ("fifo_late", dict(met=10, late_fail=20, extra=[SCAV]), "fifo_late with a scav or bgwait line"),
    ("fifo_late", dict(met=10, late_fail=19, walk=1), "an mh_fail line other than kind=late"),
    ("fifo_late", dict(met=10, late_fail=19, cap_kept=1), "an mh_fail line other than kind=late"),
    ("fifo_late", dict(met=10, late_fail=20, extra=[BGW]), "fifo_late with a scav or bgwait line"),
    ("fifo_late", dict(met=10, late_fail=20, extra=[WALK.replace("remaining=1", "remaining=1 kind=late")]),
     "a cap or late abort of a met room"),
    ("fifo_mh", dict(met=10, walk=19, late_fail=1), "fifo_mh with a scav, kind= or bgwait line"),
    ("fifo_mh", dict(met=10, walk=19, cap_kept=1), "fifo_mh with a scav, kind= or bgwait line"),
    ("fifo_mh", dict(met=10, walk=20, extra=[SCAV]), "fifo_mh with a scav, kind= or bgwait line"),
    ("mh_opt", dict(met=10, walk=19, late_fail=1), "mh_opt with a scav, kind= or bgwait line"),
    ("mh_scav", dict(met=10, late_scav=19, late_fail=1), "mh_scav with a walk failure"),
    ("fifo", dict(met=10, late=19, late_fail=1), "fifo with a scav, mh_fail or bgwait line"),
    ("fifo_mh", dict(met=10, walk=20, cfg=CFG["fifo_mh"].replace("2160000000.0", "None")), "mh_rate_bps"),
    ("fifo_late", dict(met=10, late_fail=20, cfg=CFG["fifo"]), "order"),
])
def test_a1_refusals(tmp_path, arm, kw, want):
    assert any(want in x for x in E.load(run(tmp_path, f"e9s_c0.1_w0_{arm}", **kw), arm)["refuse"]), want


def test_a1_arms_load_clean_with_their_victims(tmp_path):
    r = E.load(run(tmp_path / "a", "e9s_c0.1_w0_fifo_late", 16, late_fail=14), "fifo_late")
    assert r["refuse"] == [] and r["victims_n"] == 14 and r["failed_module"] == pytest.approx(14 / 30)
    r = E.load(run(tmp_path / "b", "e9s_c0.1_w0_fifo_mh", 18, walk=12), "fifo_mh")
    assert r["refuse"] == [] and r["victims_n"] == 12


def test_h9s_pass_fail_guard_and_the_outcome_text(tmp_path):
    fam = _outcome(tmp_path / "a", default_spec)  # mh_opt 20 against fifo_late 16 in every window
    s9 = fam["tests"]["H9s mh_opt/fifo_late"]
    assert s9["p"] == pytest.approx(1 / 1024) and s9["gm"] == pytest.approx(1.25) and s9["pass"]
    assert s9["reading"] == "order and predictive drop add beyond late shedding" and s9["n"] == 10
    assert "holm_p" not in s9  # its own family, outside Holm
    assert fam["tests"]["H9a mh_scav/fifo"]["holm_p"] == pytest.approx(2 / 1024)  # Holm stays over two
    assert "E9 runs three tests: H9a and H9n under Holm, and H9s on its own; H9s: mh_opt/fifo_late 1.250" in \
        fam["outcome"]
    fam = _outcome(tmp_path / "b", lambda kind, k, arm: dict(met=20, late_fail=10) if arm == "fifo_late"
                   else default_spec(kind, k, arm))
    s9 = fam["tests"]["H9s mh_opt/fifo_late"]
    assert not s9["pass"] and s9["label"] == "no pass"
    assert s9["reading"] == "mh_opt's gain over late shedding is not shown"


def test_h9s_class_guard(tmp_path):
    def spec(kind, k, arm):  # 90 per run; mh_opt 60 against fifo_late 57, with long one short of each window
        d = {"fifo": dict(met=42 + k % 2, late=48 - k % 2, n=90), "mh_opt": dict(met=60, walk=30, n=90),
             "mh_scav": dict(met=60, late_scav=20, cap_scav=10, n=90), "mh_reorder": dict(met=58, late_scav=32, n=90),
             "fifo_late": dict(met=40, late_fail=50, n=90), "fifo_mh": dict(met=54, walk=36, n=90)}
        return d[arm]
    fam = _outcome(tmp_path, spec)
    s9 = fam["tests"]["H9s mh_opt/fifo_late"]
    assert s9["pass"] and s9["guard_ok"]
    # a class loss: fifo_late beats mh_opt on very_long by serving its rooms first (hand rows)
    rows_n = [{"met": 60, "attainment": 60 / 90, "scored": 90,
               "per_class": {"short": [30, 30], "long": [30, 30], "very_long": [0, 30]}}] * 10
    rows_d = [{"met": 50, "attainment": 50 / 90, "scored": 90,
               "per_class": {"short": [20, 30], "long": [20, 30], "very_long": [10, 30]}}] * 10
    hand = {("w", k, "mh_opt"): rows_n[k] | {"refuse": []} for k in range(10)}
    hand |= {("w", k, "fifo_late"): rows_d[k] | {"refuse": []} for k in range(10)}
    s9 = E.h9s(hand, [("w", k) for k in range(10)])
    assert s9["gm"] >= 1.05 and s9["p"] < 0.05 and not s9["guard_ok"] and not s9["pass"]
    assert s9["label"].startswith("no pass, with the class loss stated")


def test_a1_reported_contrasts_tolerate_cut_d_runs_and_void_cut_w_runs(tmp_path):
    windows(tmp_path, "w")
    windows(tmp_path, "d")
    for k in range(4):  # D344 steps 1 to 3: fifo_mh, mh_reorder and fifo_late d runs cut
        for a in ("fifo_mh", "mh_reorder", "fifo_late"):
            shutil.rmtree(tmp_path / f"e9s_c0.1_d{k}_{a}")
    runs, order, fam = score(tmp_path, cut=3)
    assert order["ok"] and fam["scorable"] and fam["tests"]["n"] == 14  # the order check tolerates declared cuts
    assert len(order["cut_runs"]) == 12
    rep = E.reported(runs, fam, None)
    for key, gm in (("fifo_late/fifo", [16 / (14 + k % 2) for k in range(10)]),
                    ("mh_reorder/fifo", [19 / (14 + k % 2) for k in range(10)]),
                    ("mh_opt/mh_reorder", [20 / 19] * 10), ("mh_opt/fifo_mh", [20 / 18] * 10),
                    ("fifo_mh/fifo_late", [18 / 16] * 10)):
        assert rep[key]["n"] == 10 and rep[key]["gm"] == pytest.approx(math.exp(np.mean(np.log(gm)))), key
        assert rep[key]["ci"][0] is not None
    assert fam["tests"]["H9s mh_opt/fifo_late"]["n"] == 10
    for k in range(10):  # step 5: fifo_mh's w runs cut
        shutil.rmtree(tmp_path / f"e9s_c0.1_w{k}_fifo_mh")
    runs = E.collect([tmp_path])[0]
    fam = E.family(runs, None, E.order_check(runs, plan(), 5))
    rep = E.reported(runs, fam, None)
    assert rep["mh_opt/fifo_mh"] == rep["fifo_mh/fifo_late"] == "void: fifo_mh's w runs cut (D344 step 5)"
    assert isinstance(rep["fifo_late/fifo"], dict)
    shutil.rmtree(tmp_path / "e9s_c0.1_w3_mh_reorder")
    runs = E.collect([tmp_path])[0]
    assert E.pair(runs, [("w", k) for k in range(10)], "mh_reorder", "fifo").startswith("partial: mh_reorder")


def test_prompt_token_weighted_on_time_and_the_diagnostic_share(tmp_path):
    d = run(tmp_path / "a", "e9s_c0.1_w0_fifo_late", 10, late=6, late_fail=14)
    f = d / "replay" / "requests.jsonl"
    recs = [json.loads(x) for x in f.read_text().splitlines()]
    for r in recs[:10]:
        r["served_tokens"] = 2000  # the on-time ones are twice as long
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    r = E.load(d, "fifo_late")
    assert r["on_time"] == pytest.approx(10 / 30) and r["on_time_prompt_token_weighted"] == pytest.approx(0.5)
    assert r["on_time_among_not_module_failed_diagnostic"] == pytest.approx(10 / 16)
    assert "served_token_goodput" not in r
    p = E.pooled([r, r])
    assert p["on_time_prompt_token_weighted"] == pytest.approx(0.5)
    assert p["on_time_among_not_module_failed_diagnostic"] == pytest.approx(10 / 16)
    assert "diagnostic only, not comparable across arms" in p["diagnostic_note"]


# ---- re-check fixes (R1 to R3)

def test_h9s_has_w_only_and_d_only_sensitivities(tmp_path):
    windows(tmp_path, "w")
    windows(tmp_path, "d")
    runs, order, fam = score(tmp_path)
    sens = E.sensitivities(runs, fam)
    w, d = sens["w only (not fresh)"]["H9s mh_opt/fifo_late"], sens["d only (fresh)"]["H9s mh_opt/fifo_late"]
    assert (w["n"], d["n"]) == (10, 4) and w["p"] == pytest.approx(1 / 1024) and d["p"] == pytest.approx(1 / 16)
    assert w["gm"] == pytest.approx(1.25) and d["windows"] == ["d0", "d1", "d2", "d3"]
    for k in range(4):
        shutil.rmtree(tmp_path / f"e9s_c0.1_d{k}_fifo_late")
    runs, order, fam = score(tmp_path, cut=3)
    assert E.sensitivities(runs, fam)["d only (fresh)"]["H9s mh_opt/fifo_late"] == "no windows with both runs"


def _full(root, drop=()):
    windows(root, "w")
    windows(root, "d")
    for name in drop:
        shutil.rmtree(root / f"e9s_c0.1_{name}")
    return E.collect([root])[0]


def test_missing_runs_must_be_explained_by_the_declared_cut(tmp_path):
    runs = _full(tmp_path / "a", ["w4_fifo_late"])  # never cut
    for cut in (0, 3, 6):
        probs = E.order_check(runs, plan(), cut)["problems"]
        assert probs == [f"w4_fifo_late: missing, and no declared cut explains it (--cut {cut}; D344 item 6)"]
    runs = _full(tmp_path / "b", [f"d{k}_fifo_mh" for k in range(4)])
    assert len(E.order_check(runs, plan(), 0)["problems"]) == 4  # step 1 not declared
    oc = E.order_check(runs, plan(), 1)
    assert oc["ok"] and sorted(oc["cut_runs"]) == [f"d{k}_fifo_mh" for k in range(4)]
    d3 = [f"d{k}_fifo_mh" for k in range(4)] + [f"d3_{a}" for a in ("mh_reorder", "fifo_late", "fifo", "mh_opt",
                                                                     "mh_scav")]
    runs = _full(tmp_path / "c", d3)
    assert E.order_check(runs, plan(), 4)["ok"] and not E.order_check(runs, plan(), 3)["ok"]  # d3 needs step 4
    runs = _full(tmp_path / "d", d3 + ["d1_fifo"])  # a family d run gone while d2 remains: not step 4
    assert any(x.startswith("d1_fifo: missing") for x in E.order_check(runs, plan(), 4)["problems"])
    assert E.order_check(runs, plan(), 5)["ok"]  # from step 5 every d run may be missing
    runs = _full(tmp_path / "e", [f"w{k}_fifo_mh" for k in range(10)])
    assert not E.order_check(runs, plan(), 4)["ok"] and E.order_check(runs, plan(), 5)["ok"]
    assert E.order_check(_full(tmp_path / "f", ["w0_mh_reorder"]), plan(), 5)["ok"] is False
    assert E.order_check(_full(tmp_path / "g", ["w0_mh_reorder"]), plan(), 6)["ok"]
