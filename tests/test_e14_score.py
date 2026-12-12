"""e14_score.py (E14_PLAN v0.4 sections 6 and 9) on synthetic run directories: the primary statistic, the three tests
and their reading, failure causes, client crashes, slice and armed-list checks, the worst case, the two-sided FIFO
references and the headline. No hardware data."""

import itertools
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proto" / "engine_shed"))
import e14_score as E  # noqa: E402

PIDS = itertools.count(10**6, 2)
EWMA, ROPT = "310000000.0", "1230000000.0"
MC = 2000
SLICE_META = {"trace": "azure2023_conv", "class_cuts": [1314, 4090], "max_prompt": 30000, "seed": 0}


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(E.E13, "GRID", 201)


def arm_record(arm, name, host, sha, rate="ropt", over=None):
    order, so, sg, kind = E.E13.WANT.get(arm, E.E13.WANT["cascade"])
    if kind == "LOGGED":
        ew, mh, src = EWMA, "", ""
    else:
        ew, mh, src = (EWMA, ROPT, "ropt") if rate == "ropt" else (EWMA, "", "ewma")
    a = {"arm": arm, "host": host, "name": name, "slice": f"/s/{name}.jsonl", "slice_sha256": sha, "order": order,
         "scav_order": so, "scav_g": sg, "ewma_init_bps": ew, "mh_rate_bps": mh, "decode_step_s": "0.0120",
         "rate_source": src}
    return a | (over or {})


def config_line(a):
    def opt(v):
        return "None" if v == "" else str(float(v))
    so = "None" if a["scav_order"] == "" else repr(a["scav_order"])
    return (f"TRANSFER_ORDER config Config(order={a['order']!r}, throttle_bps=None, alpha=0.2, poll_s=0.001, "
            f"period_s=10.0, decode_step_s=0.012, ewma_init_bps={opt(a['ewma_init_bps'])}, "
            f"mh_rate_bps={opt(a['mh_rate_bps'])}, scav_order={so}, scav_g={opt(a['scav_g'])})")


def run(root: Path, j: int, arm: str, late, *, host="host2", name=None, over=None, exit_code="0", audit=True,
        tcp=0, start_s=None, meta=None, compress=1.0, sha=None, rate="ropt", write_replay=True, errors=()):
    """late: one entry per scored request, lateness in seconds (<= 0 on time) or None (a client close).
    errors: extra scored requests failed with these error strings (engine errors)."""
    name = name or f"e14_t_w{j}_{arm}"
    d = root / name
    (d / "replay").mkdir(parents=True)
    sha = sha or f"sha_w{j}"
    a = arm_record(arm, name, host, sha, rate, over)
    (d / "e14_arm.json").write_text(json.dumps(a))
    recs = [{"rid": -1, "klass": "short", "slo": 2.0, "arrival_s": 1.0, "served_tokens": 10, "first_token_s": 1.5,
             "finish": "length", "error": None}]  # warm-up, never scored
    for i, x in enumerate(late):
        t = 10.0 + i
        r = {"rid": i, "room": 100 + i, "klass": "short", "slo": 2.0, "arrival_s": t, "served_tokens": 100,
             "finish": "length", "error": None, "prefill_status": 200}
        if x is None:
            r.update(first_token_s=None, finish=None, closed_at_end=True)
        else:
            r["first_token_s"] = t + 2.0 + x
        recs.append(r)
    for i, e in enumerate(errors):
        recs.append({"rid": 700 + i, "room": 700 + i, "klass": "short", "slo": 2.0, "arrival_s": 30.0,
                     "served_tokens": 100, "first_token_s": None, "finish": "abort", "prefill_status": 200,
                     "error": e})
    if write_replay:
        (d / "replay" / "run.json").write_text(json.dumps({"slice_sha256": sha, "slice_meta": (meta or SLICE_META) | {
            "start_s": 36.0 * j if start_s is None else start_s, "compress": compress}}))
        (d / "replay" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    p = next(PIDS)
    (d / "replay_exit.txt").write_text(exit_code + "\n")
    (d / "p0.log").write_text(f"[t PID{p}] {config_line(a)}\n[t PID{p}] TRANSFER_ORDER window shard=0 nokey=0 now=1\n"
                              + "".join(f"[t PID{p}] batchTransferSync: transfer FAILED\n" for _ in range(tcp)))
    (d / "d0.log").write_text(f"[t PID{p + 1}] y\n")
    if audit and (arm in E.AUDITED or arm in E.TUNING):
        (d / "e14_audit.json").write_text(json.dumps({"audited": 5, "mismatches": 0}))
    return d


def block(root, j, s, c, f=None, host="host2", **kw):
    run(root, j, "srpt_cap", s, host=host, **kw)
    run(root, j, "cascade", c, host=host, **kw)
    run(root, j, "fifo", f if f is not None else s, host=host, **kw)


DESIGN = [j for j in range(97) if j not in E.HELD_OUT]


def armed(host, windows, compress=1.0, rate="ropt"):
    return {"host": host, "blocks": [{"window": j} for j in windows],
            "settings": {"compress": str(compress), "demote_rate": rate}}


# ---- the statistic and one run

def test_q_is_e13s_p99_with_failures():
    assert E.q_of([]) == 0.0
    assert E.q_of([1.0] * 100 + [5.0]) == 1.0  # h = 99 of 101 sorted values: the inf-free index
    assert E.q_of([1.0] * 100 + [math.inf]) == 1.0  # review L2: up to 100 others, one failure gets no weight
    assert E.q_of([1.0] * 70 + [math.inf]) == math.inf


def test_load_scores_one_run_with_causes(tmp_path):
    d = run(tmp_path, 2, "srpt_cap", [-1.0] * 5 + [3.0, 4.0, None], tcp=2, errors=["Decode transfer failed"])
    r = E.load(d)
    assert r["refuse"] == [] and r["window"] == 2 and r["host"] == "host2"
    assert r["q"] == math.inf and r["worst"] == math.inf and r["fail_window"]
    assert r["failures"] == {"module_drop": 0, "client_close": 1, "client_timeout": 0, "engine_error": 1,
                             "client_crash": 0}
    assert r["tcp_fail"] == 2 and r["on_time"] == pytest.approx(5 / 9)
    assert r["V1"] == pytest.approx((5 + math.exp(-1.5) + math.exp(-2.0)) / 9)


def test_a_client_crash_is_an_arm_failure_not_an_exclusion(tmp_path):
    r = E.load(run(tmp_path, 2, "cascade", [1.0, None], exit_code="1"))
    assert r["refuse"] == [] and r["failures"]["client_crash"] == 1 and r["failures"]["client_close"] == 0
    r = E.load(run(tmp_path, 3, "cascade", [1.0], exit_code="1", write_replay=False))
    assert r["refuse"] == [] and r["window"] == 3 and r["q"] == math.inf and r["V1"] == 0.0 and r["crash_unscored"]


@pytest.mark.parametrize("kw,why", [
    ({"exit_code": "2"}, "client exit 2"),
    ({"exit_code": "missing"}, "client exit missing"),
    ({"audit": False}, "order audit"),
    ({"start_s": 36.0 * 6}, "not a design window"),  # held-out c1
    ({"start_s": 37.0}, "not a design window"),
    ({"host": "host4"}, "unknown host"),
    ({"over": {"mh_rate_bps": "", "rate_source": "ropt"}}, "rate fields"),
    ({"meta": SLICE_META | {"class_cuts": [1315, 4090]}}, "not an E14 slice"),  # review B2 and M1
    ({"meta": {k: v for k, v in SLICE_META.items() if k != "class_cuts"}}, "not an E14 slice"),  # default tiers
    ({"meta": SLICE_META | {"trace": "mooncake_toolagent"}}, "not an E14 slice"),
])
def test_refusals(tmp_path, kw, why):
    r = E.load(run(tmp_path, 2, "cascade", [1.0, 2.0], **kw))
    assert any(why in x for x in r["refuse"]), r["refuse"]


def test_cascade_on_the_ewma_is_accepted_and_checked_against_the_armed_rate(tmp_path):
    d = run(tmp_path, 2, "cascade", [1.0], rate="ewma")
    assert E.load(d)["refuse"] == []
    r = E.load(d, {"host2": armed("host2", [2], rate="ropt")})
    assert any("not the armed 'ropt'" in x for x in r["refuse"])


@pytest.mark.parametrize("al,why", [({"host3": armed("host3", [2])}, "no armed list"),
                                    ({"host2": armed("host2", [3])}, "not in host2's armed list"),
                                    ({"host2": armed("host2", [2], compress=0.6)}, "not the armed 0.6")])
def test_armed_list_check(tmp_path, al, why):
    r = E.load(run(tmp_path, 2, "fifo", [1.0]), al)
    assert any(why in x for x in r["refuse"]), r["refuse"]


def test_a_window_whose_cells_differ_enters_no_contrast(tmp_path):
    run(tmp_path, 2, "srpt_cap", [1.0])
    run(tmp_path, 2, "cascade", [2.0], sha="other")
    run(tmp_path, 3, "srpt_cap", [1.0])
    run(tmp_path, 3, "cascade", [2.0], compress=0.5)
    col = E.collect([tmp_path])
    assert set(col["window_problems"]) == {2, 3} and col["cells"] == {}


# ---- the tests

def test_sign_test_orders_infinities_and_drops_ties():
    t = E.sign_test([1.0, math.inf, 2.0, math.inf, 0.0], [2.0, 5.0, 1.0, math.inf, 0.0])
    assert (t["wins"], t["losses"], t["ties"], t["n_untied"]) == (1, 2, 2, 3)
    t = E.sign_test([1.0] * 10, [2.0] * 10)
    assert t["p_less"] == pytest.approx(2.0**-10) and t["p_reverse"] == 1.0 and t["p_two"] == pytest.approx(2.0**-9)


def test_ratio_test_uses_only_finite_positive_pairs():
    t = E.ratio_test([1.0, math.inf, 0.0, 2.0], [2.0, 3.0, 1.0, 4.0], MC)
    assert t["n"] == 2 and t["gm"] == pytest.approx(0.5) and t["p_two"] == pytest.approx(0.5)


def test_fail_test_counts_discordant_windows():
    f = E.fail_test([True, True, True, False, True], [False, False, False, False, True])
    assert (f["only_a"], f["only_b"], f["both"]) == (3, 0, 1) and f["p_more"] == pytest.approx(1 / 8)


T1 = {"n_windows": 20, "n_untied": 20, "wins": 16, "losses": 4, "p_less": 0.006, "p_reverse": 0.999}
T2 = {"n": 12, "p_less": 0.001, "p_reverse": 0.999}
F_OK, F_BAD = {"p_more": 0.5}, {"p_more": 0.01}


def test_reading_rules():
    assert E.reading(T1, T2, F_OK) == "confirmed"
    assert E.reading(T1, T2, F_BAD) == "not confirmed: srpt_cap has significantly more failure windows"
    assert E.reading(T1, T2 | {"p_less": 0.99, "p_reverse": 0.01}, F_OK) == "mixed: the two tests point opposite ways"
    assert E.reading(T1, T2 | {"n": 11}, F_OK) == "confirmed"  # N2: below 12 pairs T1 and F decide
    assert E.reading(T1, T2 | {"n": 11}, F_BAD) == "not confirmed: srpt_cap has significantly more failure windows"
    assert E.reading(T1, T2 | {"n": 12, "p_less": 0.2}, F_OK) == "partial: wins more windows, magnitude not shown"
    assert E.reading(T1 | {"p_less": 0.2}, T2 | {"p_less": 0.99, "p_reverse": 0.01}, F_OK) == "reversed"
    assert E.reading(T1 | {"n_untied": 11}, T2, F_OK) == "inconclusive (fewer than 12 untied windows)"


def _scenario(tmp_path, n, s_of, c_of, f_of=None):
    for j in DESIGN[:n]:
        block(tmp_path, j, s_of(j), c_of(j), None if f_of is None else f_of(j))
    return E.score([tmp_path], mc=MC)


def test_confirmed_with_headline_and_two_sided_fifo(tmp_path):
    res = _scenario(tmp_path, 14, lambda j: [-1.0] * 5 + [10.0 + j % 3], lambda j: [-1.0] * 5 + [30.0 + j % 5])
    p = res["primary"]
    assert p["reading"] == "confirmed" and p["T1_sign"]["wins"] == 14 and p["T2_ratio"]["n"] == 14
    assert p["F_fail_windows"]["only_a"] == 0
    assert res["reference"]["srpt_cap/fifo"]["reading"] == "not distinguished"  # fifo copies srpt_cap
    assert res["reference"]["cascade/fifo"]["reading"] == "worse"
    assert res["headline"].startswith("srpt_cap has a lower within-run tail lateness, censored at the client close")
    assert "utility gain" in res["headline"] and "not distinguished from FIFO; mechanism untested" in res["headline"]
    assert "srpt_cap failed 0 requests in 0 windows and cascade failed 0 requests in 0 windows of 14" in res["headline"]


def test_more_failure_windows_block_confirmation(tmp_path):
    """srpt_cap better on q where it does not fail, but it fails in 5 windows where cascade does not; the T1 wins
    still pass (15 of 20) and T2 passes, so only F stops the confirmation."""
    res = _scenario(tmp_path, 20, lambda j: [-1.0] * 5 + ([4.0, None] if DESIGN.index(j) < 5 else [10.0]),
                    lambda j: [-1.0] * 5 + [30.0])
    p = res["primary"]
    assert p["T1_sign"]["wins"] == 15 and p["T1_sign"]["p_less"] < 0.05 and p["T2_ratio"]["p_less"] < 0.05
    assert p["F_fail_windows"]["only_a"] == 5 and p["F_fail_windows"]["p_more"] < 0.05
    assert p["reading"] == "not confirmed: srpt_cap has significantly more failure windows"


def test_fifo_missing_does_not_drop_a_window_and_incomplete_blocks_are_listed(tmp_path):
    for j in DESIGN[:12]:
        run(tmp_path, j, "srpt_cap", [5.0])
        run(tmp_path, j, "cascade", [9.0])
    res = E.score([tmp_path], mc=MC)
    assert res["primary"]["T1_sign"]["n_windows"] == 12 and res["primary"]["reading"] != "inconclusive"
    assert res["incomplete_blocks"] == sorted(DESIGN[:12]) and res["per_arm"]["fifo"]["runs"] == 0


def test_rerun_replaces_a_refused_cell_and_the_worst_case(tmp_path):
    main, rr = tmp_path / "m", tmp_path / "rr"
    main.mkdir()
    rr.mkdir()
    for j in DESIGN[:14]:
        block(main, j, [5.0], [9.0])
    j0, j1 = DESIGN[0], DESIGN[1]
    (main / f"e14_t_w{j0}_cascade" / "replay_exit.txt").write_text("2\n")  # a configuration error: refused
    run(rr, j0, "cascade", [7.0], name=f"e14_t_w{j0}_cascade_r1")
    (main / f"e14_t_w{j1}_srpt_cap" / "replay_exit.txt").write_text("2\n")  # refused, never rerun: missing
    (main / "excluded.txt").write_text(f"2026-12-10T22:00:00Z e14_t_w{j1}_srpt_cap gpu_not_free 4242\n")
    al = [armed("host2", DESIGN[:14])]
    res = E.score([main], [rr], al, mc=MC)
    assert res["reruns_used"] == [f"e14_t_w{j0}_cascade_r1"] and len(res["refused"]) == 2
    pa = res["per_arm"]
    assert pa["srpt_cap"]["missing"] == [j1] and pa["srpt_cap"]["refused"] == 1
    assert pa["srpt_cap"]["excluded_gpu_not_free"] == 1 and pa["cascade"]["reruns_used"] == 1
    assert res["primary"]["T1_sign"]["n_windows"] == 13
    wc = res["worst_case"]
    assert wc["windows"] == 14 and wc["windows_with_a_missing_cell"] == 1 and wc["T1_sign"]["losses"] == 1
    assert wc["F_fail_windows"]["only_a"] == 1


def test_tuning_runs_are_listed_not_scored(tmp_path):
    run(tmp_path, 6, "cascade_ewma", [1.0], rate="ewma", start_s=36.0 * 6)
    col = E.collect([tmp_path])
    assert col["tuning"] == ["e14_t_w6_cascade_ewma"] and col["cells"] == {} and col["refused"] == []


def test_two_originals_of_one_cell_are_an_error(tmp_path):
    run(tmp_path, 2, "fifo", [1.0])
    run(tmp_path, 2, "fifo", [1.0], name="e14_t2_w2_fifo")
    with pytest.raises(ValueError):
        E.collect([tmp_path])


def test_headline_wording_is_fixed():
    p = {"reading": "confirmed", "V1_ratio": {"gm": 0.9, "ci95": [0.85, 0.95]}, "windows": list(range(40)),
         "T2_ratio": {"n": 30, "gm": 0.6},
         "failed": {"srpt_cap": {"requests": 12, "windows": 3, "crash_runs_unrecorded": 1},
                    "cascade": {"requests": 4, "windows": 2, "crash_runs_unrecorded": 0}}}
    refs = {"srpt_cap/fifo": {"reading": "not distinguished"}}
    h = E.headline(p, refs)
    assert h == ("srpt_cap has a lower within-run tail lateness, censored at the client close, than Cascade's "
                 "least-late order in our low-priority tier, at a utility cost of 10.0% (V ratio 0.900, 95% CI "
                 "[0.850, 0.950]); srpt_cap failed 12 requests in 3 windows (plus 1 crashed runs with no record) and "
                 "cascade failed 4 requests in 2 windows of 40; not distinguished from FIFO; mechanism untested.")
    assert "ties" not in h
    h2 = E.headline(p | {"T2_ratio": {"n": 8, "gm": 0.7}}, refs)
    assert h2.endswith("; with 8 finite pairs the size of the gap is descriptive only (GM 0.700).")
    p3 = p | {"reading": "partial: wins more windows, magnitude not shown"}
    assert E.headline(p3, refs).startswith("Primary reading: partial")


def test_failed_counts_in_the_primary(tmp_path):
    for j in DESIGN[:12]:
        block(tmp_path, j, [5.0, None] if j == DESIGN[0] else [5.0], [9.0])
    run(tmp_path, DESIGN[12], "srpt_cap", [1.0], exit_code="1", write_replay=False)
    run(tmp_path, DESIGN[12], "cascade", [9.0])
    f = E.score([tmp_path], mc=MC)["primary"]["failed"]
    assert f["srpt_cap"] == {"requests": 1, "windows": 2, "crash_runs_unrecorded": 1}
    assert f["cascade"] == {"requests": 0, "windows": 0, "crash_runs_unrecorded": 0}
