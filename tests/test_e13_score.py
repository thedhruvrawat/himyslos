"""E13 scorer (proto/engine_shed/e13_score.py; docs/explore/E13_PLAN.md v0.4 sections 3, 6, 8 and 9). Synthetic run
directories in run_e13.sh's layout (e13_arm.json beside E9's files), no engine. Monte Carlo sizes and the CI grid are
kept small so the file runs in seconds."""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ES = ROOT / "proto" / "engine_shed"
sys.path.insert(0, str(ES))
spec = importlib.util.spec_from_file_location("e13_score", ES / "e13_score.py")
E = importlib.util.module_from_spec(spec)
sys.modules["e13_score"] = E
spec.loader.exec_module(E)
import e5_score as S  # noqa: E402

T0 = 1.8e9
CLASSES = (("short", 2.0, 0), ("long", 6.0, 1), ("very_long", 10.0, 2))
N = 30
PIDS = itertools.count(10**6, 2)
EWMA, ROPT = "310000000.0", "1230000000.0"


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(E, "GRID", 401)


def arm_record(arm: str, name: str, host: str, sha: str, demote_rate: str = "ewma") -> dict:
    order, so, sg, rate = E.WANT[arm]
    ew, mh, src = {"LOGGED": (EWMA, "", "-"), "EWMA": (EWMA, "", "ewma"), "MH_RATE": ("", ROPT, "ropt"),
                   "TUNED": (EWMA, "", "ewma") if demote_rate == "ewma" else ("", ROPT, "ropt")}[rate]
    return {"arm": arm, "host": host, "name": name, "slice": f"/s/{name}.jsonl", "slice_sha256": sha, "order": order,
            "scav_order": so, "scav_g": sg, "ewma_init_bps": ew, "mh_rate_bps": mh, "decode_step_s": "0.0120",
            "rate_source": src, "client_order": "edf", "model": "m", "pf_mem": "", "df_mem": "", "rung": "S1",
            "module_sha256": "0" * 64}


def config_line(a: dict) -> str:
    def opt(v):
        return "None" if v == "" else str(float(v))
    so = "None" if a["scav_order"] == "" else repr(a["scav_order"])
    return (f"TRANSFER_ORDER config Config(order={a['order']!r}, throttle_bps=None, alpha=0.2, poll_s=0.001, "
            f"period_s=10.0, decode_step_s=0.012, ewma_init_bps={opt(a['ewma_init_bps'])}, "
            f"mh_rate_bps={opt(a['mh_rate_bps'])}, scav_order={so}, scav_g={opt(a['scav_g'])})")


def run(root: Path, w: int, arm: str, met: int = 15, *, host: str = "host2", name: str | None = None,
        roles=None, late_s: float = 1.0, start: float | None = None, start_s: float | None = None,
        arm_over: dict | None = None, cfg: str | None = None, exit_code: str = "0", nokey: int = 0,
        drop_rooms=(), nready: int = 2, audit: dict | None | str = "ok", two_pids: bool = False, sha: str | None = None,
        bad_slo: bool = False, demote_rate: str = "ewma") -> Path:
    """One run of N scored requests (classes cycling). roles (default: `met` on time, the rest late by late_s):
    'met', 'late', 'drop' (an mh_fail line and an abort), 'timeout' (a client TimeoutError), 'engine' (an engine
    abort). Plus one warm-up request. One pick and one last=1 send line per served room, before its deadline."""
    name = name or f"e13_t_e{w}_{arm}"
    roles = roles or (["met"] * met + ["late"] * (N - met))
    assert len(roles) == N
    d = root / name
    (d / "replay").mkdir(parents=True)
    sha = sha or f"sha_e{w}"
    a = arm_record(arm, name, host, sha, demote_rate) | (arm_over or {})
    (d / "e13_arm.json").write_text(json.dumps(a))
    (d / "replay" / "run.json").write_text(json.dumps({"slice_sha256": sha, "slice_meta": {
        "start_s": 600.0 + 60 * w if start_s is None else start_s, "compress": 0.1}}))
    p = next(PIDS)
    lines = [f"[t PID{p}] start", f"[t PID{p}] {config_line(a) if cfg is None else cfg}"]
    recs = []
    for i, role in enumerate(roles):
        cl, slo, rank = CLASSES[i % 3]
        t, room = 61.0 + i, 1000 + i
        r = {"rid": i, "room": room, "klass": cl, "slo": slo + (1.0 if bad_slo else 0.0), "arrival_s": t,
             "served_tokens": 1000 * (rank + 1), "first_token_s": t + 0.5, "finish": "length", "error": None,
             "prefill_prefill_finished_time": T0 + t + 0.1}
        if role == "late":
            r["first_token_s"] = t + slo + late_s
        elif role in ("drop", "engine"):
            r.update(first_token_s=None, finish="abort", error="Decode transfer failed for request x")
        elif role == "timeout":
            r.update(first_token_s=None, finish=None, error="TimeoutError: ")
        elif role == "close":  # closed by the client at last arrival + 4 x max budget (D498 B2)
            r.update(first_token_s=None, finish=None, error=None, closed_at_end=True)
        dl = T0 + t + slo
        if role == "drop" or room in drop_rooms:
            lines.append(f"[t PID{p}] TRANSFER_ORDER mh_fail shard=0 room={room} order=mh_scav remaining=1 "
                         f"deadline={dl:.6f} cap=1 g=2.0 step=0.012 now=1 kind=cap")
        tag = {"fifo": f" nready={nready} pick_s=0.0001",
               "hot_first": f" tier=3 h=0.0 W=0.0 r=1e9 d={dl!r} B={slo!r} b=1000 Q=1000 key_now={dl - 1!r}"
                            f" key=3,{dl!r},{i} alt=none nready={nready} pick_s=0.0003",
               "srpt_cap": f" tier=2 d={dl!r} B={slo!r} b=1000 Q=1000 key_now={dl - 1!r} key=2,1000,{i} alt=none"
                           f" nready={nready} pick_s=0.0002",
               "mh_scav": f" bg=0 kept_ready=1 key_now={dl - 1!r} d={dl!r} failed=0 key=1,{dl!r},{i} alt=none"
                          f" nready={nready} pick_s=0.0004"}[a["order"]]
        lines.append(f"[t PID{p}] TRANSFER_ORDER pick shard=0 order={a['order']} room={room} seq={i} bytes=1000 "
                     f"remaining=1000 deadline={dl:.6f} class={rank}.000000 rate=nan rooms=1 ready={nready} last=1 "
                     f"now=1 thread=t{tag}")
        if role in ("met", "late"):
            lines.append(f"[t PID{p}] TRANSFER_ORDER send shard=0 room={room} last=1 bytes=1000 t0={dl - 0.9:.6f} "
                         f"t1={dl - 0.8:.6f} send_s=0.100000 paced_s=0.000000 thread=t")
        recs.append(r)
    recs.append({"rid": N, "room": 1000 + N, "klass": "short", "slo": 2.0, "arrival_s": 1.0, "served_tokens": 10,
                 "first_token_s": 1.5, "finish": "length", "error": None})
    lines.append(f"[t PID{p}] TRANSFER_ORDER window shard=0 wall_s=1 sends=1 nokey={nokey} now=1")
    if two_pids:
        lines.append(f"[t PID{p + 7}] restarted")
    (d / "replay" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "replay_exit.txt").write_text(exit_code + "\n")
    (d / "p0.log").write_text("\n".join(lines) + "\n")
    (d / "d0.log").write_text(f"[t PID{p + 1}] y\n")
    (d / "timing_replay.json").write_text(json.dumps({"replay_start": float(w * 100 if start is None else start)}))
    if audit == "ok":  # the auditor's verdict on an audited order (fail closed, D498): ok unless a test says otherwise
        audit = {"audited": N, "mismatches": 0} if a["order"] in ("hot_first", "srpt_cap", "mh_scav") else None
    if audit is not None:
        (d / "e13_audit.json").write_text(json.dumps(audit))
    return d


def score(roots, **kw):
    return E.score(roots, power_draws=kw.pop("power_draws", 40), **kw)


def v1(met: int, late_s: float = 1.0) -> float:
    """Mean V at k = 1 of `run`'s default roles."""
    return sum(1.0 if i < met else math.exp(-late_s / CLASSES[i % 3][1]) for i in range(N)) / N


K6 = ("fifo", "demote", "cascade", "srpt_cap", "hf")


def block(root, w, mets: dict, host=None, **kw):
    host = host or ("host2" if w % 2 == 0 else "host1")
    for j, a in enumerate(mets):
        run(root, w, a, mets[a], host=host, start=w * 100 + j, **kw)


def default_mets(w, srpt=3, hf=3, cascade=1, niyama=None, capdrop=None):
    b = 12 + (w * 7) % 5
    m = {"fifo": b, "demote": b + 1, "cascade": b + cascade, "srpt_cap": b + 1 + srpt, "hf": b + 1 + hf}
    if niyama is not None:
        m["niyama"] = b + niyama
    if capdrop is not None:
        m["capdrop"] = b + capdrop
    return m


# ---- the value function (freeze gate, section 10)

def rec(ft, slo=2.0, err=None, finish="length", arrival=100.0):
    return {"arrival_s": arrival, "first_token_s": ft, "slo": slo, "error": err, "finish": finish, "klass": "short",
            "served_tokens": 10}


def test_value_three_cases_clamp_timeout_and_k0():
    assert E.value(rec(101.0), 1.0) == 1.0  # on time
    assert E.value(rec(103.0), 1.0) == pytest.approx(math.exp(-1.0 / 2.0))  # 1 s late, tau = B
    assert E.value(rec(103.0), 0.5) == pytest.approx(math.exp(-1.0 / 1.0))  # tau = 0.5 B
    assert E.value(rec(None, err="TimeoutError: ", finish=None), 1.0) == 0.0  # a timeout scores 0
    assert E.value(rec(101.0, err="Decode transfer failed"), 1.0) == 0.0  # an engine error scores 0
    assert E.value(rec(99.0), 1.0) == 1.0  # first token before arrival: clamped at 1
    assert all(0.0 <= E.value(rec(100.0 + x), k) <= 1.0 for x in (-5, 0, 2, 2.0001, 50) for k in E.KS)
    rs = [rec(101.0), rec(103.0), rec(None, err="TimeoutError: ", finish=None), rec(102.0)]
    m = E.metrics(rs, 0.0, set())
    assert m["V"][0.0] == m["on_time"] == 0.5  # k = 0 is the on-time share (on time includes exactly at d)
    assert m["V"][1.0] == pytest.approx((2 + math.exp(-0.5)) / 4)


def test_token_weighting_on_a_fixture():
    rs = [rec(101.0) | {"served_tokens": 3000}, rec(None, err="TimeoutError: ", finish=None) | {"served_tokens": 1000}]
    m = E.metrics(rs, 0.0, set())
    assert m["v_tok1"] == pytest.approx(0.75) and m["V"][1.0] == pytest.approx(0.5)


def test_failure_split_and_lateness(tmp_path):
    roles = ["met"] * 20 + ["late"] * 4 + ["timeout"] * 2 + ["engine"] * 3 + ["drop"]
    r = E.load(run(tmp_path, 0, "capdrop", roles=roles, late_s=2.0))
    assert r["refuse"] == [] and r["failures"] == {"module_drop": 1, "client_close": 0, "client_timeout": 2,
                                                   "engine_error": 3}
    assert r["fail_share"] == pytest.approx(6 / 30) and r["late_tail"]["n"] == 4
    assert r["late_tail"]["p50"] == pytest.approx(2.0) and r["p99_with_failures"] == math.inf
    assert set(r["per_class"]) == {"short", "long", "very_long"}


# ---- sign-flip statistics (W10)

def test_signflip_exact_equals_e5_and_brute_force():
    rng = np.random.default_rng(3)
    for n in (1, 2, 5, 9, 12, 15):
        x = list(rng.normal(0.01, 0.03, n))
        assert E.signflip(x)["p"] == pytest.approx(S.signflip_p(x), abs=1e-12)
        assert E.signflip(x, "two")["p"] == pytest.approx(S.signflip_p_two(x), abs=1e-12)
        assert E.signflip(x, "less")["p"] == pytest.approx(S.signflip_p([-v for v in x]), abs=1e-12)
        if n > 1:
            lo, hi = E.signflip_ci(x, grid=4001)
            assert (math.exp(lo), math.exp(hi)) == pytest.approx(S.signflip_ci(x), abs=1e-12)
    assert E.EXACT_MAX == 26 and E.signflip([0.01] * 26)["method"] == "exact"
    assert E.signflip([0.01] * 26)["p"] == 2.0**-26


def test_signflip_monte_carlo_uses_b_plus_one(monkeypatch):
    monkeypatch.setattr(E, "EXACT_MAX", 4)
    x = np.array([0.02, -0.01, 0.03, 0.01, 0.015, -0.005, 0.02, 0.0])
    got = E.signflip(x, "greater", mc=3000)
    rng = np.random.default_rng(130)
    s = rng.integers(0, 2, size=(3000, 8), dtype=np.int8).astype(float) * 2 - 1
    b = int(np.sum(s @ x >= x.sum() - 1e-12))
    assert got["method"] == "monte carlo" and got["p"] == (b + 1) / 3001
    assert got["mc_se"] == pytest.approx(math.sqrt(got["p"] * (1 - got["p"]) / 3000))
    lo, hi = E.signflip_ci(x, mc=3000)
    assert lo < x.mean() < hi


def test_perm_two_sample_exact():
    a, b = [0.1, 0.2, 0.15], [0.0, -0.05]
    obs = abs(np.mean(a) - np.mean(b))
    z = a + b
    hits = [abs(np.mean([z[i] for i in c]) - np.mean([z[i] for i in range(5) if i not in c])) >= obs - 1e-12
            for c in itertools.combinations(range(5), 3)]
    assert E.perm_two_sample(a, b) == pytest.approx(sum(hits) / len(hits))


# ---- arm identity, configuration and refusals

def test_arm_comes_from_the_json_not_the_name(tmp_path):
    r = E.load(run(tmp_path, 0, "fifo", name="e13_t_e0_hf"))
    assert r["arm"] == "fifo" and r["refuse"] == [] and r["window"] == 0


@pytest.mark.parametrize("arm,cfg_from,want", [
    ("cascade", "demote", "scav_order"),  # cascade and demote both log order=mh_scav: the config tells them apart
    ("demote", "capdrop", "scav_g"), ("niyama", "cascade", "scav_order"), ("hf", "srpt_cap", "order"),
    ("srpt_cap", "fifo", "order")])
def test_config_line_disagreeing_with_e13_arm_json_refuses(tmp_path, arm, cfg_from, want):
    other = arm_record(cfg_from, "x", "host2", "s")
    r = E.load(run(tmp_path, 0, arm, cfg=config_line(other)))
    assert any(want in x for x in r["refuse"]), r["refuse"]


def test_e13_arm_json_disagreeing_with_the_arm_table_refuses(tmp_path):
    r = E.load(run(tmp_path, 0, "cascade", arm_over={"scav_order": "arrival"}))
    assert any("table" in x for x in r["refuse"])
    r = E.load(run(tmp_path, 1, "hf", arm_over={"ewma_init_bps": ""}))
    assert any("rate fields" in x for x in r["refuse"])


def test_ropt_runs_with_the_ewma_prior_logged_are_not_refused(tmp_path):
    # D514: run_e13.sh's rate_of ropt passes ${EWMA_INIT} and $R_OPT, so every ropt run carries both fields; with
    # mh_rate set the module uses the fixed rate and only logs the EWMA. Such runs must load without a rate refusal.
    for i, arm in enumerate(("demote", "cascade", "niyama", "capdrop")):
        r = E.load(run(tmp_path, i, arm, demote_rate="ropt", arm_over={"ewma_init_bps": EWMA}))
        assert r["refuse"] == [], (arm, r["refuse"])
    r = E.load(run(tmp_path, 5, "demote_ropt", start_s=420.0, arm_over={"ewma_init_bps": EWMA}))
    assert r["refuse"] == [], r["refuse"]
    r = E.load(run(tmp_path, 6, "demote", demote_rate="ewma", arm_over={"mh_rate_bps": ROPT}))
    assert any("rate fields" in x for x in r["refuse"])  # an ewma-tuned run must not carry a fixed rate
    for i, arm in enumerate(("fifo", "srpt_cap", "hf", "demote_arr")):  # both fields stay refused on these arms
        start = {"start_s": 420.0} if arm == "demote_arr" else {}
        r = E.load(run(tmp_path, 7 + i, arm, arm_over={"ewma_init_bps": EWMA, "mh_rate_bps": ROPT}, **start))
        assert any("rate fields" in x for x in r["refuse"]), arm


@pytest.mark.parametrize("kw,want", [
    (dict(exit_code="1"), "client crash"), (dict(nokey=2), "nokey"), (dict(drop_rooms=(1003,)), "never-drop"),
    (dict(sha="other"), "slice_sha256"), (dict(two_pids=True), "restarted"), (dict(bad_slo=True), "class budget"),
    (dict(start_s=181.0), "neither a design window"), (dict(cfg="nothing"), "no TRANSFER_ORDER config")])
def test_infrastructure_and_configuration_refusals(tmp_path, kw, want):
    d = run(tmp_path, 0, "demote", **kw)
    if kw.get("sha"):  # e13_arm.json says one slice, run.json another
        rj = json.loads((d / "replay" / "run.json").read_text())
        (d / "replay" / "run.json").write_text(json.dumps(rj | {"slice_sha256": "sha_e0"}))
    assert any(want in x for x in E.load(d)["refuse"])


def test_capdrop_drops_stay_in_and_tuning_arms_live_in_c3_c4(tmp_path):
    r = E.load(run(tmp_path, 0, "capdrop", roles=["met"] * 25 + ["drop"] * 5))
    assert r["refuse"] == [] and r["failures"]["module_drop"] == 5 and r["V"][1.0] == pytest.approx(25 / 30)
    assert any("tuning arm" in x for x in E.load(run(tmp_path, 1, "demote_arr"))["refuse"])
    t = E.load(run(tmp_path, 0, "demote_ropt", start_s=420.0, name="e13_t_c3_demote_ropt"))
    assert t["refuse"] == [] and t["tuning_window"] == "c3" and t["window"] is None


def test_audit_hook(tmp_path):
    ok = E.load(run(tmp_path, 0, "hf", audit={"audited": 30, "mismatches": 0}))
    bad = E.load(run(tmp_path, 1, "hf", audit={"audited": 30, "mismatches": 1}))
    none = E.load(run(tmp_path, 2, "srpt_cap", audit=None))
    assert ok["audit"] is True and ok["refuse"] == []
    assert any("order audit" in x for x in bad["refuse"])
    assert none["audit"] is None and any("no verdict" in x for x in none["refuse"])  # fail closed (D498)
    d = run(tmp_path, 3, "cascade", audit=None)
    assert any("no verdict" in x for x in E.load(d, audit={})["refuse"])
    assert E.load(d, audit={d.name: True})["audit"] is True
    assert E.load(run(tmp_path, 4, "fifo"), audit={})["refuse"] == []  # fifo is not audited
    assert E.load(run(tmp_path, 5, "fifo", audit=None))["refuse"] == []


def test_ready_depth_and_pick_s(tmp_path):
    r = E.load(run(tmp_path, 0, "fifo", nready=1))
    assert r["ready_depth"] == {"picks": N, "share_ge2": 0.0, "mean": 1}
    r = E.load(run(tmp_path, 1, "hf", nready=3))
    assert r["ready_depth"]["share_ge2"] == 1.0 and r["pick_s"]["median"] == pytest.approx(0.0003)
    assert r["tier_shares"] == {"3": 1.0}


def test_rerun_rule(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    run(a, 0, "hf", exit_code="1")
    run(b, 0, "hf")
    runs, _, rep, _ = E.collect([a], [b])
    assert runs[(0, "hf")]["refuse"] == [] and rep[0]["old_refused_for"]
    run(c, 0, "hf")
    with pytest.raises(ValueError, match="replaces a scorable run"):
        E.collect([b], [c])
    with pytest.raises(ValueError, match="duplicate run"):
        E.collect([b, c])


# ---- the bound check (tail criterion (c), HOT_FIRST_DESIGN 2.3)

def test_bound_check_hand_computed():
    picks = [{"room": "1", "d": "100.0", "B": "2.0", "remaining": "1000", "shard": "0"},
             {"room": "2", "d": "99.0", "B": "2.0", "remaining": "2000", "shard": "0"}]

    def send(room, b, t0, t1):
        return {"room": str(room), "shard": "0", "bytes": str(b), "t0": str(t0), "t1": str(t1),
                "send_s": str(t1 - t0), "last": "1"}
    recs = [{"room": 1, "arrival_s": 100.0}, {"room": 2, "arrival_s": 100.0}]
    # room 2: cap 103, bound 103 + (1 x 2000 + 0 + 2000) / 1000 = 107. Room 1: cap 104, Q_cap = room 2's 2000 unsent
    # bytes, bound 104 + (2000 + 2000 + 1000) / 1000 = 109.
    out = E.bound_check(picks, [send(2, 2000, 105.0, 107.0), send(1, 1000, 107.9, 108.9)], recs, 0.0)
    assert (out["capped"], out["within"]) == (2, 2)
    out = E.bound_check(picks, [send(2, 2000, 105.0, 107.0), send(1, 1000, 109.0, 110.0)], recs, 0.0)
    assert (out["capped"], out["within"]) == (2, 1) and out["violations"][0]["room"] == 1
    assert out["violations"][0]["bound"] == pytest.approx(109.0)
    out = E.bound_check(picks, [send(2, 2000, 101.0, 102.0)], recs, 0.0)  # room 1 never ends: a violation
    assert out["capped"] == 1 and out["violations"][0]["why"].startswith("capped")


# ---- families on a synthetic design

@pytest.fixture(scope="module")
def design(tmp_path_factory):
    root = tmp_path_factory.mktemp("e13")
    for w in range(14):
        block(root, w, default_mets(w))
    # host2's c3 pair (ln M about 0.02) and a drifted repeat of its first window (TTFTs much longer)
    run(root, 0, "fifo", 10, host="host2", start=-20, start_s=420.0, name="e13_t_c3_fifo_a")
    run(root, 0, "fifo", 10, host="host2", start=-10, start_s=420.0, name="e13_t_c3_fifo_b", late_s=1.1)
    run(root, 0, "fifo", 2, host="host2", start=450, name="e13_t_e0_fifo_rep1", late_s=5.0)
    return root


def test_family_p_gain_robust_and_tau(design):
    res = score([design], config="K8")
    p = res["P"]["contrasts"]
    # K update (section 8): e12 and e13 ran beyond K8's N = 12 and stay in; the realized n is reported
    assert res["windows"] == list(range(14)) and res["arms"] == list(E.TIER_A)
    assert res["realized_n"] == 14 and res["beyond_armed_n"] == [12, 13] and res["armed_n"] == 12
    for name in ("P1", "P2", "P3", "P4"):
        c = p[name]
        assert c["n"] == 14 and c["reading"] == "gain" and c["robust"] == "robust gain", name
        assert c["holm_p"] < 0.05
        assert c["claim"] == "value gain" and set(c["per_host"]) == {"host1", "host2"}
        assert c["host_difference"]["perm_p"] is not None and c["host_demeaned"]["gm"] == pytest.approx(c["gm"])
    x = [math.log(v1(default_mets(w)["srpt_cap"]) / v1(default_mets(w)["demote"])) for w in range(14)]
    assert p["P1"]["gm"] == pytest.approx(math.exp(np.mean(x)))
    assert res["P"]["beats_prior_order"] == ["srpt_cap", "hf"]
    assert res["S"]["size"] == 3 and res["S"]["contrasts"]["S2"]["reading"] == "better"
    assert res["E"]["gm"] == pytest.approx(1.0) and res["E"]["reading"].startswith("equivalent at 1%")
    assert res["T"]["hf"]["c_bound"]["capped"] == 0 and res["T"]["hf"]["pass"]
    assert res["N"]["N1"]["non_inferior"] and res["N"]["N1"]["reading"] == "non-inferior"


def test_drift_flag_trimmed_sensitivity_and_robustness(design):
    res = score([design], config="K8")
    dr = res["reported"]["drift"]
    assert set(dr["c3_pairs"]) == {"host2"} and 0 < dr["c3_pairs"]["host2"]["ln_m"] < 0.1
    h = dr["hosts"]["host2"]
    r0 = h["repeats"][0]
    # D496: warm-up excluded from ln M (was N + 1 before the ruling)
    assert h["flagged"] and r0["flag"] and h["cut_after"] == 0.0 and r0["matched"] == N
    assert r0["s_h"] == pytest.approx(dr["c3_pairs"]["host2"]["ln_m"]) and abs(r0["ln_m"]) > 2.5 * r0["s_h"]
    assert res["drift_trimmed"]["left_out"] == list(range(2, 14, 2))  # host2's blocks after its original FIFO
    assert all(c["drift"]["robust"] for c in res["P"]["contrasts"].values())
    assert res["P"]["contrasts"]["P1"]["drift"]["trimmed_n"] == 8
    assert res["runs"]["e0_fifo"]["dir"].endswith("e13_t_e0_fifo")  # the original is the cell
    assert not any(r["dir"].endswith("_rep1") for r in res["runs"].values())  # the repeat never enters a contrast


def test_stratified_statistic_is_the_plain_mean_and_per_host(design):
    runs, _, _, _ = E.collect([design])
    host_of = {w: runs[(w, "fifo")]["host"] for w in range(14)}
    cells = {k: r for k, r in runs.items()}
    c = E.contrast(cells, host_of, "srpt_cap", "fifo", list(range(14)), mc=1000)
    xs = {h: [x for w, x in zip(c["windows"], c["x"], strict=True) if host_of[w] == h]
          for h in ("host1", "host2")}
    t = sum(len(v) / 14 * np.mean(v) for v in xs.values())
    assert math.log(c["gm"]) == pytest.approx(t) == pytest.approx(np.mean(c["x"]))
    assert {h: v["n"] for h, v in c["per_host"].items()} == {"host1": 7, "host2": 7}
    assert c["host_difference"]["host2_minus_host1"] == pytest.approx(np.mean(xs["host2"])
                                                                            - np.mean(xs["host1"]))


def test_loss_no_gain_and_small_n(tmp_path):
    for w in range(12):
        m = default_mets(w, srpt=0, hf=-4)
        m["srpt_cap"] = m["demote"]
        block(tmp_path, w, m)
    p = score([tmp_path])["P"]["contrasts"]
    assert p["P2"]["reading"] == "loss" and p["P2"]["ci"]["0.95"][1] < 1
    assert p["P1"]["reading"] == "no gain above 1%" and p["P1"]["gm"] == pytest.approx(1.0)
    small = tmp_path / "small"
    for w in range(10):
        block(small, w, default_mets(w))
    res = score([small])
    assert all("inconclusive (paired n below 12" in c["reading"] for c in res["P"]["contrasts"].values())
    assert res["E"]["reading"].startswith("inconclusive")


def test_missing_cell_complete_case_and_worst_case(tmp_path):
    for w in range(13):
        m = default_mets(w)
        if w == 5:
            m.pop("hf")
        block(tmp_path, w, m)
    res = score([tmp_path])
    p2 = res["P"]["contrasts"]["P2"]
    assert p2["n"] == 12 and p2["missing_windows"] == [5] and "e5_hf" in res["missing_cells"]
    wc = p2["worst_case"]
    lo_hf = min(v1(default_mets(w)["hf"]) for w in range(13) if w != 5)
    assert wc["computed"] and wc["n"] == 13
    xw = math.log(lo_hf / v1(default_mets(5)["demote"]))
    x = [math.log(v1(default_mets(w)["hf"]) / v1(default_mets(w)["demote"])) for w in range(13) if w != 5]
    assert wc["gm"] == pytest.approx(math.exp((sum(x) + xw) / 13))
    assert "worst_case" not in res["P"]["contrasts"]["P1"]


def test_host_with_one_complete_block_is_dropped(tmp_path):
    for w in range(14):
        block(tmp_path, w, default_mets(w), host="host2")
    block(tmp_path, 14, default_mets(14), host="host1")
    res = score([tmp_path])
    assert res["dropped_hosts"] == ["host1"] and 14 not in res["windows"] and len(res["windows"]) == 14
    assert set(res["P"]["contrasts"]["P1"]["per_host"]) == {"host2"}
    assert res["P"]["contrasts"]["P1"]["robust"] == "one host stratum only"


def test_rate_source_must_match_demote(tmp_path):
    for w in range(12):
        block(tmp_path, w, default_mets(w))
    d = run(tmp_path, 12, "cascade", 14, demote_rate="ropt")
    res = score([tmp_path])
    assert any("rate_source" in x for x in res["refused"]["e12_cascade"]), d


def test_tost_readings_and_family_n_cost(tmp_path):
    for w in range(12):  # hf 2 met above srpt_cap: about 2 to 3% better in V; on time below demote by 5 points
        m = {"fifo": 15, "demote": 18, "cascade": 15, "srpt_cap": 16 + (w % 2), "hf": 18 + (w % 2)}
        block(tmp_path, w, m)
    res = score([tmp_path])
    assert not res["E"]["equivalent"]["1%"] and res["E"]["reading"].startswith(("hf better", "inconclusive"))
    n1 = res["N"]["N1"]
    assert not n1["non_inferior"] and "at a cost of" in n1["reading"]
    assert n1["on_time_points"]["mean"] == pytest.approx(100 * np.mean([(16 + w % 2 - 18) / 30 for w in range(12)]))


def test_family_s_with_niyama_and_reported_contrasts(tmp_path):
    for w in range(12):
        block(tmp_path, w, default_mets(w, niyama=1, capdrop=2))
    res = score([tmp_path], config="K8")
    assert res["S"]["size"] == 3  # K8 has no niyama: the arm set comes from the config
    assert res["cut_arms"] == ["niyama", "capdrop"]  # cut at the update: descriptive only, out of family S
    assert set(res["reported"]["cut_arms_descriptive"]) == {"niyama", "capdrop"}
    res = score([tmp_path], config="K1")
    assert res["S"]["size"] == 5 and set(res["reported"]["contrasts"]) == {
        "capdrop/demote", "hf/capdrop", "cascade/demote", "niyama/demote"}
    assert res["reported"]["trend"]["P1"]["n"] == 12 and "0.25" in res["reported"]["tau_sweep"]["hf/demote"]
    assert res["reported"]["per_arm"]["fifo"]["ready_depth"]["share_ge2"] == 1.0
    assert set(res["reported"]["inversion"]) == {"demote", "cascade", "niyama"}


def _fake(rid_ttft: dict, start: float, host="host2", tuning=None):
    return {"refuse": [], "ttft": rid_ttft, "replay_start": start, "dir": f"d{start}", "host": host, "arm": "fifo",
            "tuning_window": tuning}


def test_drift_ln_m_own_and_floor():
    base = {i: 1.0 for i in range(9)}
    assert E.ln_m(_fake(base, 0), _fake({i: 1.3 for i in range(9)} | {99: 5.0}, 1)) == (pytest.approx(math.log(1.3)), 9)
    c3 = [_fake(base, -9, "host2", "c3"), _fake({i: 1.01 for i in range(9)}, -8, "host2", "c3"),
          _fake(base, -9, "host1", "c3"), _fake({i: 1.1 for i in range(9)}, -8, "host1", "c3")]
    floor = math.sqrt((math.log(1.01) ** 2 + math.log(1.1) ** 2) / 2)  # pooled over both hosts' c3 pairs
    reps = [_fake({i: 1.3 for i in range(9)}, 5), _fake({i: 1.05 for i in range(9)}, 9)]
    dr = E.drift({(0, "fifo"): _fake(base, 0)}, {0: reps}, {0: "host2"}, c3)
    assert dr["floor"] == pytest.approx(floor)
    a, b = dr["hosts"]["host2"]["repeats"]
    assert a["s_h"] == pytest.approx(floor) and a["flag"]  # own (0.00995) is below the floor
    own = math.sqrt((math.log(1.01) ** 2 + math.log(1.3) ** 2) / 2)  # the c3 pair, then the first repeat
    assert b["own"] == pytest.approx(own) and b["s_h"] == pytest.approx(own) and not b["flag"]
    assert dr["hosts"]["host2"]["cut_after"] == 9  # the last unflagged repeat
    dr = E.drift({(0, "fifo"): _fake(base, 0)}, {0: reps[:1]}, {0: "host2"}, [])
    assert not dr["hosts"]["host2"]["checked"] and not dr["hosts"]["host2"]["flagged"]  # no c3 pair: no noise


def test_tail_falls_back_to_p95_then_failure_counts():
    def cell(lat, failed):
        return {"lateness_inf": lat + [math.inf] * failed, "failed": failed}
    cells = {(0, "a"): cell([1.0] * 200, 0), (0, "b"): cell([2.0] * 200, 0)}
    t = E.tail_compare(cells, "a", "b", [0])
    assert t["used"] == "p99" and t["le"] and t["relative_difference"] == pytest.approx(0.5)
    cells = {(0, "a"): cell([1.0] * 196, 4), (0, "b"): cell([2.0] * 197, 3)}  # p99 inf in both, p95 finite
    t = E.tail_compare(cells, "a", "b", [0])
    assert t["used"] == "p95 and failure counts" and not t["le"] and t["failures"] == {"a": 4, "b": 3}
    cells = {(0, "a"): cell([1.0] * 80, 20), (0, "b"): cell([2.0] * 70, 30)}  # p95 inf too
    t = E.tail_compare(cells, "a", "b", [0])
    assert t["used"] == "failure counts" and t["le"] and (t["a"], t["b"]) == (20, 30)


def test_host_demeaned_is_the_equal_weight_mean_of_host_means():
    x, hosts = [0.03, 0.01, -0.01, 0.0, 0.02, 0.01], ["h1", "h1", "h2", "h2", "h2", "h2"]
    out = E.host_demeaned(x, hosts, mc=1000)
    assert math.log(out["gm"]) == pytest.approx((0.02 + 0.005) / 2)
    y = [0.03 / 4, 0.01 / 4, -0.01 / 8, 0.0, 0.02 / 8, 0.01 / 8]
    assert out["p_greater"] == pytest.approx(S.signflip_p(y))


# ---- the three checks: run order, one module hash, the power table

def armed_list(root_mets: dict, host_of, order=None, repeats=()):
    blocks = [{"window": w, "host": host_of(w), "seed": 13 + w, "kind": "primary",
               "arms": list(order(w) if order else m)} for w, m in root_mets.items()]
    return {"blocks": blocks + [{"kind": "repeat", "host": h, "window": w, "after_block": a} for h, w, a in repeats]}


def test_run_order_against_the_armed_list(tmp_path):
    mets = {w: default_mets(w) for w in range(12)}
    for w, m in mets.items():
        block(tmp_path, w, m)
    run(tmp_path, 0, "fifo", 12, host="host2", start=450, name="e13_t_e0_fifo_rep1")

    def host(w):
        return "host2" if w % 2 == 0 else "host1"
    good = armed_list(mets, host, repeats=[("host2", 0, 4)])
    oc = E.order_check(*E.collect([tmp_path])[:2], good)
    assert oc["checked"] and oc["ok"], oc["problems"]
    assert oc["missing"] == []
    swapped = armed_list(mets, host, order=lambda w: list(mets[w])[::-1] if w == 3 else mets[w],
                         repeats=[("host2", 0, 4)])
    oc = E.order_check(*E.collect([tmp_path])[:2], swapped)
    assert not oc["ok"] and any("out of the armed order" in x for x in oc["problems"])
    wrong = armed_list(mets, lambda w: "host1" if w == 4 else host(w), repeats=[("host2", 0, 2)])
    wrong["blocks"][0]["seed"] = 99
    oc = E.order_check(*E.collect([tmp_path])[:2], wrong)
    assert any("e4 fifo is armed on host1, ran on host2" in x for x in oc["problems"]), oc["problems"]
    assert any("seed 99" in x for x in oc["problems"])
    late = armed_list(mets, host, repeats=[("host2", 0, 10)])  # the repeat ran after e4, armed after e10
    assert not E.order_check(*E.collect([tmp_path])[:2], late)["ok"]
    bigger = armed_list(mets | {12: default_mets(12)}, host, repeats=[("host2", 0, 4)])
    oc = E.order_check(*E.collect([tmp_path])[:2], bigger)
    assert oc["ok"] and len(oc["missing"]) == 5  # armed, not run: missing, not a problem
    assert E.order_check({}, {}, None)["checked"] is False


def test_rerun_must_start_after_every_original(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for w in range(3):
        block(a, w, {"fifo": 12, "hf": 13}, host="host2")
    (a / "e13_t_e1_hf" / "replay_exit.txt").write_text("1\n")
    run(b, 1, "hf", 13, host="host2", start=150)  # before e2's runs at 200
    armed = armed_list({w: {"fifo": 0, "hf": 0} for w in range(3)}, lambda w: "host2")
    oc = E.order_check(*E.collect([a], [b])[:2], armed)
    assert any("rerun started before the last original" in x for x in oc["problems"])


def test_one_module_sha256(tmp_path):
    for w in range(12):
        block(tmp_path, w, default_mets(w))
    assert score([tmp_path])["module_check"]["ok"]
    run(tmp_path, 12, "hf", 14, arm_over={"module_sha256": "1" * 64})
    mc = score([tmp_path])["module_check"]
    assert not mc["ok"] and mc["values"] == {"0" * 64: 60, "1" * 64: 1}


def test_power_table_exact_and_monte_carlo(monkeypatch):
    pt = E.power_table(12, s_size=3, draws=60)
    assert pt["method"] == "exact" and pt["n"] == 12
    fams = [r["family"] for r in pt["rows"]]
    assert fams.count("P1/P2") == 16 and fams.count("P3/P4") == 2 and fams.count("S (3)") == 3
    assert [r["margin"] for r in pt["rows"] if r["family"].startswith("E")] == [0.01, 0.02]
    p12 = {(r["sd"], r["gain"], r["alpha"]): r["power"] for r in pt["rows"] if r["family"] == "P1/P2"}
    assert all(0.0 <= v <= 1.0 for v in p12.values())
    assert p12[(0.024, 0.02, 0.025)] >= p12[(0.024, 0.02, 0.0125)]  # the looser alpha never has less power
    assert {r["alpha"] for r in pt["rows"] if r["family"] == "S (3)"} == {0.05 / 3}
    monkeypatch.setattr(E, "EXACT_MAX", 4)
    mc = E.power_table(6, draws=20, vectors=300)
    assert mc["method"].startswith("monte carlo") and len(mc["rows"]) == 23
    X = np.random.default_rng(1).normal(0.01, 0.02, size=(5, 6))
    s = np.random.default_rng(130).integers(0, 2, size=(300, 6), dtype=np.int8).astype(float) * 2 - 1
    want = [(np.sum(s @ x >= x.sum() - 1e-12) + 1) / 301 for x in X]
    assert E._power_p(X, "greater", 300) == pytest.approx(want)


def test_score_reports_power_at_armed_and_realized_n(design):
    res = score([design], config="K8")
    assert [p["n"] for p in res["power"]] == [12, 14]
    assert "power at n = 12" in E.summary(res)


def test_alone_ttft(tmp_path):
    d = run(tmp_path, 0, "fifo", N)
    out = E.alone_ttft(d)
    assert out["very_long"]["median"] == pytest.approx(0.5) and out["very_long_check"] is True


def test_window_of():
    assert E.window_of(600.0) == ("e", 0) and E.window_of(3420.0) == ("e", 47)
    assert E.window_of(420.0) == ("c", "c3") and E.window_of(540) == ("c", "c4")
    assert E.window_of(3480.0) is None and E.window_of(630.0) is None and E.window_of(180.0) is None


def test_drift_ttft_uses_scored_requests_only(tmp_path):
    """D496: ln M matches scored requests only; the fixture's warm-up request (arrival 1 s < 6 / 0.1) is left out."""
    r = E.load(run(tmp_path, 0, "fifo"))
    assert N not in r["ttft"] and set(r["ttft"]) == set(range(N))


def test_client_close_is_its_own_failure_class(tmp_path):
    """D498 B2: a request the client closed at the close time is client_close, not engine_error; it scores V = 0."""
    roles = ["met"] * 25 + ["close"] * 3 + ["engine"] * 2
    r = E.load(run(tmp_path, 0, "hf", roles=roles))
    assert r["refuse"] == [] and r["failures"] == {"module_drop": 0, "client_close": 3, "client_timeout": 0,
                                                   "engine_error": 2}
    assert r["fail_share"] == pytest.approx(5 / 30) and r["V"][1.0] == pytest.approx(25 / 30)


# ---- D501: SN1 to SN5

def _tuning(root, arr=(20, 1.0), ropt=(15, 1.0), host="host2"):
    for i, (form, (met, late)) in enumerate((("demote_arr", arr), ("demote_ropt", ropt))):
        for j, (tw, st) in enumerate((("c3", 420.0), ("c4", 540.0))):
            run(root, 0, form, met, host=host, start=-100 + 10 * i + j, start_s=st, late_s=late,
                name=f"e13_t_{tw}_{form}")


def test_demote_tuning_winner_and_tie(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    _tuning(a)
    _, _, _, other = E.collect([a])
    t = E.demote_winner(other, None)
    assert t["winner"] == "demote_arr" and t["rate"] == "ewma" and t["complete"]
    assert t["forms"]["demote_arr"]["V1_pooled"] == pytest.approx(v1(20))
    _tuning(b, arr=(15, 1.0), ropt=(15, 1.05))  # demote_arr ahead by less than 0.005: the tie goes to demote_ropt
    gap = v1(15, 1.0) - v1(15, 1.05)
    assert 0 < gap < 0.005
    assert E.demote_winner(E.collect([b])[3], None)["winner"] == "demote_ropt"
    _tuning(c, host="host1")  # tuning runs on host2 only (section 4 step 6)
    assert E.demote_winner(E.collect([c])[3], None)["winner"] is None
    t = E.demote_winner(other, {"hosts": {"host2": {"demote_rate": "ropt"}, "host1": {"demote_rate": "ewma"}}})
    assert t["armed_agrees"] is False


def test_calib_summary_choice_must_match_the_recomputation(tmp_path):
    """D501 ruling 1: the scorer reads the driver's demote choice (calib_summary.json, "ropt" or "arr") and refuses
    when it disagrees with the c3/c4 recomputation, when no winner can be recomputed, or when it is not host2's."""
    for w in range(12):
        block(tmp_path, w, default_mets(w))  # demote family on ewma
    _tuning(tmp_path)  # demote_arr (ewma) wins
    res = score([tmp_path], config="K8", calib={"host": "host2", "demote_rate": "ewma"})
    t = res["demote_tuning_choice"]
    assert t["calib_agrees"] and t["calib_choice"] == "ewma" and res["demote_rate"] == "ewma"
    for bad in ({"host": "host2", "demote_rate": "ropt"}, {"host": "host1", "demote_rate": "ewma"}):
        with pytest.raises(ValueError, match="disagrees with the c3/c4 recomputation"):
            score([tmp_path], config="K8", calib=bad)
    for bad in ("arr", None, "demote_arr"):  # only the runner's vocabulary (ruling, 2026-12-08)
        with pytest.raises(ValueError, match="is not 'ewma' or 'ropt'"):
            score([tmp_path], config="K8", calib={"host": "host2", "demote_rate": bad})
    e = tmp_path.parent / "notuning"
    for w in range(12):
        block(e, w, default_mets(w))
    with pytest.raises(ValueError, match="all four c3/c4 tuning runs"):
        score([e], config="K8", calib={"host": "host2", "demote_rate": "ewma"})


@pytest.mark.parametrize("drop", ["e13_t_c4_demote_ropt", "e13_t_c3_demote_arr"])
def test_calib_summary_needs_all_four_tuning_runs(tmp_path, drop):
    """SD1: with --calib-summary, a missing or refused c3/c4 tuning run is refused even when the other three would
    still give the driver's winner."""
    import shutil
    for w in range(12):
        block(tmp_path, w, default_mets(w))
    _tuning(tmp_path, arr=(20, 1.0), ropt=(10, 1.0))  # demote_arr wins clearly
    calib = {"host": "host2", "demote_rate": "ewma"}
    assert score([tmp_path], config="K8", calib=calib)["demote_tuning_choice"]["tuning_runs_complete"]
    gone = tmp_path.parent / "gone"
    gone.mkdir(exist_ok=True)
    shutil.move(str(tmp_path / drop), str(gone / drop))  # moved aside, never deleted
    with pytest.raises(ValueError, match="all four c3/c4 tuning runs"):
        score([tmp_path], config="K8", calib=calib)
    shutil.move(str(gone / drop), str(tmp_path / drop))
    (tmp_path / drop / "replay_exit.txt").write_text("1\n")  # present but refused
    with pytest.raises(ValueError, match="all four c3/c4 tuning runs"):
        score([tmp_path], config="K8", calib=calib)


def test_arms_cut_at_the_update_never_enter_family_s(tmp_path):
    """SD2: a begun block keeps its arms, so cut arms (here niyama and capdrop under K8) have runs. They are reported
    only: family S is the same as when those runs do not exist at all."""
    a, b = tmp_path / "a", tmp_path / "b"
    for w in range(12):
        block(a, w, default_mets(w, niyama=4, capdrop=2) if w < 3 else default_mets(w))  # e0 to e2 begun under K1
        block(b, w, default_mets(w))
    ra, rb = score([a], config="K8"), score([b], config="K8")
    assert ra["cut_arms"] == ["niyama", "capdrop"] and rb["cut_arms"] == []
    assert ra["S"]["size"] == rb["S"]["size"] == 3
    assert set(ra["S"]["contrasts"]) == {"S1", "S2", "S3"}
    for name, c in ra["S"]["contrasts"].items():
        d = rb["S"]["contrasts"][name]
        assert (c["n"], c["gm"], c["p_two"], c["holm_p"]) == (d["n"], d["gm"], d["p_two"], d["holm_p"]), name
    assert set(ra["reported"]["cut_arms_descriptive"]) == {"niyama", "capdrop"} and ra["realized_n"] == 12


def test_drift_uses_the_repeats_that_exist():
    """D501 ruling 3: a refused repeat stays missing; drift is checked on the repeats that exist."""
    base = {i: 1.0 for i in range(9)}
    c3 = [_fake(base, -9, "host2", "c3"), _fake({i: 1.01 for i in range(9)}, -8, "host2", "c3")]
    bad = _fake({i: 1.0 for i in range(9)}, 5) | {"refuse": ["replay_exit 1"]}
    dr = E.drift({(0, "fifo"): _fake(base, 0)}, {0: [bad, _fake({i: 1.02 for i in range(9)}, 9)]}, {0: "host2"}, c3)
    h = dr["hosts"]["host2"]
    assert h["checked"] and h["missing_repeats"] == ["d5"] and not h["flagged"]
    dr = E.drift({(0, "fifo"): _fake(base, 0)}, {0: [bad]}, {0: "host2"}, c3)
    assert not dr["hosts"]["host2"]["checked"]  # no repeat left: nothing checked


def test_demote_family_with_the_losing_rate_is_refused(tmp_path):
    for w in range(12):
        block(tmp_path, w, default_mets(w))  # demote family on ewma
    _tuning(tmp_path, arr=(10, 1.0), ropt=(20, 1.0))  # ropt wins
    res = score([tmp_path], config="K8")
    assert res["demote_rate"] == "ropt" and res["demote_tuning_choice"]["winner"] == "demote_ropt"
    assert all(any("tuned demote rate is 'ropt'" in x for x in res["refused"][f"e{w}_{a}"])
               for w in range(12) for a in ("demote", "cascade"))
    assert "demote tuning: winner demote_ropt" in E.summary(res)


def test_one_setting_per_host_is_enforced(tmp_path):
    for w in range(12):
        block(tmp_path, w, default_mets(w))
    run(tmp_path, 12, "hf", 14, arm_over={"ewma_init_bps": "320000000.0"})
    res = score([tmp_path], config="K8")
    assert res["parity"]["reference"]["host2 ewma_init_bps"] == float(EWMA)
    assert res["parity"]["refused"] == ["e13_t_e12_hf: ewma_init_bps 320000000.0 differs from host2's "
                                        "310000000.0 (D501 SN2: one value per host)"]
    assert "e12_hf" in res["refused"]
    armed = {"row": "K8", "hosts": {"host2": {"decode_step": 0.012, "ewma_init": 3.2e8, "r_opt": 1.23e9},
                                    "host1": {"decode_step": 0.012, "ewma_init": 3.1e8, "r_opt": 1.23e9}}}
    res = score([tmp_path], armed=armed)  # the armed host settings are the reference
    assert res["parity"]["reference"]["host2 ewma_init_bps"] == 3.2e8 and "e12_hf" not in res["refused"]
    assert "e0_hf" in res["refused"] and "e1_hf" not in res["refused"]


def test_config_is_required_for_the_confirmatory_score(tmp_path, monkeypatch):
    for w in range(12):
        block(tmp_path, w, default_mets(w))
    res = score([tmp_path])
    assert res["confirmatory"] is False and E.summary(res).startswith("NOT CONFIRMATORY")
    res = score([tmp_path], armed={"row": "K8", "blocks": []})
    assert res["confirmatory"] and res["config"] == "K8" and res["S"]["size"] == 3
    with pytest.raises(ValueError, match="differs from the armed list's row"):
        score([tmp_path], config="K1", armed={"row": "K8"})
    cs = tmp_path / "calib_summary.json"
    cs.write_text(json.dumps({"host": "host2", "demote_rate": "ropt"}))
    monkeypatch.setattr(sys, "argv", ["e13_score.py", str(tmp_path), "--json", str(tmp_path / "o.json"),
                                      "--calib-summary", str(cs)])  # only the K row is missing
    with pytest.raises(SystemExit):
        E.main()
    monkeypatch.setattr(sys, "argv", ["e13_score.py", str(tmp_path), "--config", "K8"])
    with pytest.raises(SystemExit):  # D501 ruling 1: --calib-summary is required
        E.main()


def test_repeat_role_comes_from_the_name(tmp_path):
    a = tmp_path / "a"
    block(a, 0, {"fifo": 12, "hf": 13})
    run(a, 0, "fifo", 12, start=900, name="e13_t_e0_fifo_rep2")
    run(a, 0, "fifo", 12, start=500, name="e13_t_e0_fifo_rep1")
    runs, reps, _, _ = E.collect([a])
    assert [r["name"] for r in reps[0]] == ["e13_t_e0_fifo_rep1", "e13_t_e0_fifo_rep2"]
    assert runs[(0, "fifo")]["name"] == "e13_t_e0_fifo"
    run(a, 0, "fifo", 12, start=50, name="e13_t_e0_fifo_r1")  # a rerun left in the main roots: an error
    with pytest.raises(ValueError, match="FIFO extra must be an armed repeat"):
        E.collect([a])
    b, c = tmp_path / "b", tmp_path / "c"  # D501 ruling 3 (replaces the earlier rep<k>_r<n> rerun): never rerun
    block(b, 0, {"fifo": 12})
    run(b, 0, "fifo", 12, start=500, name="e13_t_e0_fifo_rep1", exit_code="1")
    run(c, 0, "fifo", 12, start=600, name="e13_t_e0_fifo_rep1_r1")
    with pytest.raises(ValueError, match="repeat runs are never rerun"):
        E.collect([b], [c])
    d = tmp_path / "d"
    run(d, 0, "fifo", 12, start=600, name="e13_t_e0_fifo_rep1")
    with pytest.raises(ValueError, match="repeat runs are never rerun"):
        E.collect([b], [d])  # a repeat's name under --rerun
    runs, reps, _, _ = E.collect([b])
    assert reps[0][0]["refuse"] and runs[(0, "fifo")]["name"] == "e13_t_e0_fifo"  # the failed repeat stays missing


def test_failed_prefill_is_an_engine_error_before_the_close():
    closed = {"first_token_s": None, "finish": None, "error": None, "closed_at_end": True}
    rs = [rec(None) | closed | {"prefill_status": 503}, rec(None) | closed | {"prefill_status": "closed"},
          rec(None) | closed | {"prefill_status": 200}, rec(None) | closed]
    f = E.metrics(rs, 0.0, set())["failures"]
    assert f == {"module_drop": 0, "client_close": 3, "client_timeout": 0, "engine_error": 1}
    rs = [rec(None) | closed | {"prefill_status": None}, rec(None) | closed | {"prefill_status": "error ClientError"}]
    f = E.metrics(rs, 0.0, set())["failures"]  # D501 ruling 2: None goes by the close flag; an error string fails
    assert f == {"module_drop": 0, "client_close": 1, "client_timeout": 0, "engine_error": 1}


def test_a_prefill_leg_cancelled_before_it_ran_keeps_status_none():
    """D501 ruling 2: replay_direct can write prefill_status None on a client-closed request. A prefill leg cancelled
    at the close before its first step never enters its try block, so the record keeps its initial None."""
    import asyncio

    sys.path.insert(0, str(Path(__file__).parent))
    from stub_lab import _replay_direct
    RD = _replay_direct()
    rec = {"prefill_status": None}

    async def go():
        t = asyncio.ensure_future(RD.prefill_leg(None, {}, rec))
        t.cancel()  # before the loop ever ran it
        try:
            await t
        except asyncio.CancelledError:
            pass

    asyncio.run(go())
    assert rec["prefill_status"] is None
