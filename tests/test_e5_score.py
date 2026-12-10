"""E5 v3 scorer (proto/engine_shed/e5_score.py) and plan (e5_v3_plan.py): sign-flip test, Holm, CI, power, the gates,
refusals, reruns, the clipped zero case, the class guard, the confound label, the outcome rules and the 0.05 path."""
import itertools
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proto" / "engine_shed"))
import e5_score as S  # noqa: E402
import e5_v3_plan as V  # noqa: E402

N = (40, 40, 20)  # requests per class in a synthetic run


# ---- statistics

def test_signflip_p_exact():
    assert S.signflip_p([1.0] * 10) == pytest.approx(1 / 1024)
    assert S.signflip_p([-1.0] * 10) == 1.0
    x = [1.0, 2.0, -0.5]
    signs = itertools.product((1, -1), repeat=3)
    brute = sum(sum(s * v for s, v in zip(sg, x, strict=True)) >= sum(x) - 1e-12 for sg in signs) / 8
    assert S.signflip_p(x) == pytest.approx(brute)
    assert S.signflip_p_two([1.0] * 10) == pytest.approx(2 / 1024)


def test_holm():
    assert S.holm([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert S.holm([0.5, 0.5]) == [1.0, 1.0]


def test_signflip_ci():
    x = [0.05, 0.08, 0.02, 0.10, 0.04, 0.06, 0.07, 0.03, 0.09, 0.01]
    lo, hi = S.signflip_ci(x)
    gm = math.exp(sum(x) / len(x))
    assert lo < gm < hi and lo > 1.0  # all ten positive: 1 is outside the CI
    assert S.signflip_ci([0.02] * 10) == pytest.approx((math.exp(0.02), math.exp(0.02)))


def test_power_extremes():
    assert S.power(1e-4, draws=200)["power_test"] == 1.0
    big = S.power(5.0, draws=200)
    assert big["power_test"] < 0.5 and big["underpowered"]


# ---- synthetic runs

def _run(root, name, met_by_class, n_by_class=N, rate=0.5e9, pids=1, errors=0, exit_code=0, sends=True,
         slice_sha="slice", order=None, error_text="ServerDisconnectedError: Server disconnected", abort=False,
         mh_fail=False):
    c = float(name.split("c")[1].split("_")[0]) if name.startswith("c") else float(name.split("_c")[1].split("_")[0])
    d = root / name
    (d / "replay").mkdir(parents=True)
    warm = 6.0 / c
    recs, rid = [], 0
    for k, m, n in zip(S.CLASSES, met_by_class, n_by_class, strict=True):
        for i in range(n):
            ok = i < m
            recs.append({"rid": rid, "room": 1000 + rid, "klass": k, "slo": 2.0, "arrival_s": warm + 1 + rid,
                         "served_tokens": 1000, "first_token_s": warm + 1 + rid + (1.0 if ok else 3.0),
                         "finish": "length", "error": None, "prefill_forward_entry_time": 1.0,
                         "prefill_prefill_finished_time": 100.0 + rid})
            rid += 1
    for r in [r for r in recs if r["first_token_s"] - r["arrival_s"] > 2.0][:errors]:
        r["error"], r["first_token_s"] = error_text, None
        if abort:
            r["finish"], r["abort_status"], r["http_status"] = "abort", 500, 200
    failed = [r["room"] for r in recs if r["error"] is not None]
    recs.append({"rid": rid, "room": 1000 + rid, "klass": "short", "slo": 2.0, "arrival_s": 1.0,  # warm-up row
                 "served_tokens": 1000, "first_token_s": 2.0, "finish": "length", "error": None})
    (d / "replay" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "replay" / "run.json").write_text(json.dumps({"slice_sha256": slice_sha}))
    if exit_code is not None:
        (d / "replay_exit.txt").write_text(f"{exit_code}\n")
    rids = order if order is not None else [r["rid"] for r in recs if r["error"] is None]
    lines = [f"[t PID{p}] x" for p in range(1, pids + 1)]
    if sends:
        lines += [f"[t PID1] TRANSFER_ORDER send shard=0 room={1000 + i} last=1 bytes={int(rate)} t0=1 t1=2 "
                  f"send_s=1.0" for i in rids]
    if mh_fail:
        lines += [f"[t PID1] TRANSFER_ORDER mh_fail shard=0 room={room} deadline_exceeded" for room in failed]
    (d / "p0.log").write_text("\n".join(lines) + "\n")
    (d / "d0.log").write_text("[t PID9] y\n")


def _aa(root, fifo=(20, 20, 10), stock=(20, 20, 10), **kw):
    for k in range(3):
        _run(root, f"aa_c0.1_w{k}_stock", stock)
        _run(root, f"aa_c0.1_w{k}_fifo", (fifo[0] + (k == 1), fifo[1], fifo[2]), **kw)


def _primary(root, c=0.1, arms=None):
    arms = arms or {}
    for k in range(10):
        f = (18 + k % 3, 18, 9)
        rows = {"fifo": (f, {}), "srpt": ((f[0] + 3, f[1] + 3, f[2] + 1), {}),
                "edf": ((f[0] + 3, f[1] + 3, f[2] + 1), {"rate": 0.4e9}), "class": (f, {}),
                "mh": ((f[0] + 8, f[1] + 8, f[2] - 2), {})}
        for arm, (met, kw) in rows.items():
            met, kw = arms.get(arm, lambda k, f, m, kw: (m, kw))(k, f, met, kw)
            _run(root, f"c{c:g}_w{k}_{arm}", met, **kw)


# ---- gates, family, outcome

def test_end_to_end_gates_family_guard_confound(tmp_path):
    _aa(tmp_path)
    _primary(tmp_path)
    res = S.score([tmp_path], draws=200)
    assert res["aa"]["pass"] and all(w["ready_order_ok"] for w in res["aa"]["windows"])
    assert res["band_0.1"]["inside"] and res["primary_cell"] == 0.1 and res["power"]["from"].startswith("A/A")
    fam = res["family"]
    h = fam["contrasts"]
    assert fam["scorable"] and h["H1 srpt/fifo"]["pass"] and h["H1 srpt/fifo"]["holm_p"] < 0.05
    h2 = h["H2 edf/fifo"]
    assert h2["pass"] and h2["confounded"] and "rate-confounded" in h2["label"]
    assert not h["H1 srpt/fifo"]["confounded"]
    assert h["H3 mh/fifo"]["gm"] > 1.05 and not h["H3 mh/fifo"]["guard_ok"] and not h["H3 mh/fifo"]["pass"]
    assert fam["best_of_edf_srpt"] == "srpt"  # equal medians and means: the tie goes to srpt
    h4 = h["H4 mh/srpt"]
    assert h4["class_vs_fifo"]["very_long"] < -0.02 and not h4["guard_ok"] and not h4["pass"]  # H4's guard (L8)
    assert any("simpler order" in o for o in fam["outcome"])
    assert not any("class ties" in o for o in fam["outcome"])
    assert h["H1 srpt/fifo"]["no_gain_above_3pct"] is False


def test_class_tie_and_null_rule(tmp_path):
    _aa(tmp_path)
    same = {"class": lambda k, f, m, kw: ((f[0] + 3, f[1] + 3, f[2] + 1), {}),  # class equals edf: a tie
            "srpt": lambda k, f, m, kw: ((f[0] + (k % 2), f[1], f[2]), {})}  # srpt within about 1% of fifo
    _primary(tmp_path, arms=same)
    fam = S.score([tmp_path], draws=50)["family"]
    assert any("class ties edf" in o for o in fam["outcome"])
    h1 = fam["contrasts"]["H1 srpt/fifo"]
    assert not h1["pass"] and h1["ci"][1] < 1.03 and h1["no_gain_above_3pct"] is True


def test_aa_failure_refuses_family(tmp_path):
    _aa(tmp_path, fifo=(14, 20, 10))  # 6 met below stock: outside max(2, 2.04)
    _primary(tmp_path)
    res = S.score([tmp_path], draws=50)
    assert res["aa"]["complete"] and not res["aa"]["pass"]
    assert res["family"]["scorable"] is False and "A/A gate did not pass" in res["family"]["refused"][0]


def test_aa_ready_order_violation_fails(tmp_path):
    """D201: within one run, last chunks must go out in forward-end order; a swap fails the A/A."""
    for k in range(3):
        _run(tmp_path, f"aa_c0.1_w{k}_stock", (20, 20, 10))
        order = list(range(101)) if k else [1, 0] + list(range(2, 101))
        _run(tmp_path, f"aa_c0.1_w{k}_fifo", (20, 20, 10), order=order)
    aa = S.score([tmp_path], draws=20)["aa"]
    w0 = aa["windows"][0]
    assert not aa["pass"] and not w0["ready_order_ok"] and w0["ready_order_fifo"]["violations"] == 1
    assert w0["ready_order_stock"]["violations"] == 0 and aa["windows"][1]["ready_order_ok"]


def test_aa_one_errored_request_is_excluded_not_a_failure(tmp_path):
    """Review R2-1: one allowed error on one side removes that request's sends there; the A/A still passes, and the
    cross-run order share (information only) is computed over the requests both sides sent."""
    for k in range(3):
        _run(tmp_path, f"aa_c0.1_w{k}_stock", (20, 20, 10), errors=1 if k == 0 else 0)
        _run(tmp_path, f"aa_c0.1_w{k}_fifo", (20, 20, 10))
    aa = S.score([tmp_path], draws=20)["aa"]
    w0 = aa["windows"][0]
    assert aa["pass"] and w0["cross_run_identical_share_info"] == 1.0 and len(w0["excluded_from_cross_run"]) == 1


PILOT = Path(__file__).resolve().parents[1] / "results" / "engine_e5" / "pilot"


@pytest.mark.skipif(not (PILOT / "pilot_c005_unthr" / "stock_fifo" / "p0.log").exists(),
                    reason="pilot logs are git-ignored results")
def test_ready_order_on_pilot_logs():
    """D201 on real logs: the stock FIFO run (one ServerDisconnectedError, rid 61) and the patched FIFO runs keep
    forward-end order; mh, which reorders, does not."""
    def check(d):
        recs = [json.loads(x) for x in (d / "replay" / "requests.jsonl").read_text().splitlines() if x.strip()]
        return S.ready_order((d / "p0.log").read_text(errors="replace"), recs)
    stock = check(PILOT / "pilot_c005_unthr" / "stock_fifo")
    assert stock["violations"] == 0 and stock["checked"] == 99 and stock["queues"] == 1
    for d in ("pilot_c005_unthr/patched_fifo", "pilot/fifo_r1", "pilot_c005/fifo_r1"):
        assert check(PILOT / d)["violations"] == 0
    assert check(PILOT / "pilot" / "mh_r1")["violations"] > 0


@pytest.mark.parametrize("bad, reason", [({"pids": 2}, "engine restarted"), ({"errors": 2}, "harness errors"),
                                         ({"exit_code": 1}, "replay exit"), ({"sends": False}, "no sends"),
                                         ({"exit_code": None}, "no replay_exit.txt"),
                                         ({"slice_sha": "other"}, "different slices")])
def test_primary_run_refusals(tmp_path, bad, reason):
    _aa(tmp_path)
    _primary(tmp_path, arms={"mh": lambda k, f, m, kw: (m, kw | bad) if k == 4 else (m, kw)})
    fam = S.score([tmp_path], draws=20)["family"]
    assert fam["scorable"] is False and any(reason in x for x in fam["refused"])


def test_one_error_counts_as_a_miss_not_a_refusal(tmp_path):
    _aa(tmp_path)
    _primary(tmp_path, arms={"mh": lambda k, f, m, kw: (m, kw | {"errors": 1}) if k == 4 else (m, kw)})
    assert S.score([tmp_path], draws=20)["family"]["scorable"]


# ---- D217: error classes (only harness errors count toward the cap; drops and engine aborts are misses)

AA_W1_ABORT = ("Decode transfer failed for request rank=0 decode_req.req.rid='4661cc679ece42ff941fe70a4901c780' "
               "decode_req.req.bootstrap_room=2236887618465647955 with exception "
               "KVTransferError(bootstrap_room=2236887618465647955): Failed to get kvcache from prefill instance, "
               "it might be dead")  # actual text, v3_aa/aa_c0.1_w1_fifo (16 such records)
HARNESS_TEXT = "ServerDisconnectedError: Server disconnected"  # actual text, pilot fifo_r2 and stock_fifo


@pytest.mark.parametrize("rec, p0, cls", [
    ({"room": 7, "error": AA_W1_ABORT, "finish": "abort", "abort_status": 500, "http_status": 200}, "", "engine_abort"),
    ({"room": 7, "error": HARNESS_TEXT, "finish": None, "http_status": None}, "", "harness"),
    ({"room": 7, "error": AA_W1_ABORT, "finish": "abort", "http_status": 200},
     "[t PID1] TRANSFER_ORDER mh_fail shard=0 room=7 deadline_exceeded\n", "order_drop"),
    ({"room": 7, "error": "Internal Server Error", "finish": None, "http_status": 503}, "", "harness"),
    ({"room": 7, "error": "something new", "finish": "abort", "http_status": 200}, "", "unclassified"),
    ({"room": 7, "error": HARNESS_TEXT, "finish": "abort", "http_status": 200}, "", "unclassified"),
    ({"room": 7, "error": None, "finish": "length"}, "", None)])
def test_classify(rec, p0, cls):
    c = S.classify([rec], p0)
    assert sum(c[k] for k in ("order_drop", "engine_abort", "harness", "unclassified")) == (cls is not None)
    if cls:
        assert c[cls] == 1


def test_classify_corroboration_and_string_ids():
    """An engine pattern set with corroborate_id (E6's vLLM case): the generic text counts as an engine failure only
    when the server log shows a failure line for that request id; otherwise it is unclassified. Ids are strings."""
    import re
    pats = S.SGLANG_PATTERNS | {"id_field": "rid", "drop_id": None,
                                "engine_abort": (re.compile(r"^Internal server error$"),),
                                "corroborate_id": re.compile(r"ABORT request_id=(\S+)")}
    rec = {"rid": "cmpl-abc", "error": "Internal server error", "finish": None, "http_status": 200}
    assert S.classify([rec], "x ABORT request_id=cmpl-abc\n", pats)["engine_abort"] == 1
    assert S.classify([rec], "x ABORT request_id=cmpl-other\n", pats)["unclassified"] == 1
    assert S.classify([{"room": "7", "error": AA_W1_ABORT, "finish": "abort", "http_status": 200}],
                      "TRANSFER_ORDER mh_fail shard=0 room=7 x\n")["order_drop"] == 1  # string id, default set


@pytest.mark.parametrize("kw", [{"error_text": AA_W1_ABORT, "abort": True},
                                {"error_text": AA_W1_ABORT, "abort": True, "mh_fail": True}])
def test_engine_aborts_and_drops_are_misses_not_refusals(tmp_path, kw):
    _run(tmp_path, "c0.1_w0_mh", (30, 30, 15), errors=16, **kw)
    r = S.load_run(tmp_path / "c0.1_w0_mh", 0.1)
    assert r["refuse"] == []
    key = "order_drop" if kw.get("mh_fail") else "engine_abort"
    assert r["errors"][key] == 16 and r["errors"]["harness"] == 0
    assert r["met"] == 75 - 0 and r["scored"] == 100  # the errored requests were misses already; still in the count


def test_unclassified_error_refuses_the_run(tmp_path):
    _run(tmp_path, "c0.1_w0_mh", (30, 30, 15), errors=1, error_text="RuntimeError: boom", abort=True)
    r = S.load_run(tmp_path / "c0.1_w0_mh", 0.1)
    assert any("match no class" in x for x in r["refuse"])


def test_aa_w1_actual_records_classify_as_engine_aborts():
    d = Path(__file__).resolve().parents[1] / "results/engine_e5/v3/runs/v3_aa/aa_c0.1_w1_fifo"
    if not d.exists():
        pytest.skip("A/A results not present")
    r = S.load_run(d, 0.1)
    assert r["errors"]["engine_abort"] == 16 and r["errors"]["harness"] == 0 and r["errors"]["unclassified"] == 0
    assert r["refuse"] == []


def test_scored_count_checked_against_slices(tmp_path):
    _aa(tmp_path)
    _primary(tmp_path)
    sl = tmp_path / "slices"
    sl.mkdir()
    for k in range(10):  # one request too many past the warm-up
        rows = [{"arrival_s": 61.0 + i} for i in range(sum(N) + 1)]
        (sl / f"c0.1_w{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    runs = tmp_path / "runs"
    runs.mkdir()
    for p in tmp_path.iterdir():
        if p.name.startswith(("c0.1", "aa_")):
            p.rename(runs / p.name)
    res = S.score([runs], draws=20, slices=sl)
    assert not res["aa"]["pass"] and res["family"]["scorable"] is False


def test_duplicates_and_reruns(tmp_path):
    a, b, r = tmp_path / "a", tmp_path / "b", tmp_path / "rerun"
    for p in (a, b, r):
        p.mkdir()
    _aa(a)
    _primary(a, arms={"edf": lambda k, f, m, kw: (m, kw | {"pids": 2}) if k == 3 else (m, kw)})
    _run(b, "c0.1_w0_fifo", (18, 18, 9))
    with pytest.raises(ValueError, match="duplicate"):
        S.score([a, b], draws=20)
    _run(r, "c0.1_w3_edf", (21 + 3, 21, 10), rate=0.4e9)  # the 6.8 rerun of the invalid run
    res = S.score([a], draws=20, rerun_roots=[r])
    assert res["family"]["scorable"] and res["reruns"][0]["key"] == "c0.1_w3_edf"
    assert "engine restarted" in res["reruns"][0]["old_refused_for"][0]
    r2 = tmp_path / "rerun2"
    r2.mkdir()
    _run(r2, "c0.1_w0_fifo", (18, 18, 9))
    with pytest.raises(ValueError, match="scorable"):
        S.score([a], draws=20, rerun_roots=[r2])


def test_zero_attainment_is_clipped_not_a_crash(tmp_path):
    _aa(tmp_path)
    _primary(tmp_path, arms={"mh": lambda k, f, m, kw: ((0, 0, 0), kw) if k == 2 else (m, kw),
                             "fifo": lambda k, f, m, kw: ((0, 0, 0), kw) if k == 5 else (m, kw)})
    h = S.score([tmp_path], draws=20)["family"]["contrasts"]
    h3 = h["H3 mh/fifo"]
    assert h3["p"] == 1.0 and h3["gm"] == 0.0 and not h3["pass"] and any("numerator 0" in x for x in h3["clipped"])
    h1 = h["H1 srpt/fifo"]
    assert any("denominator 0" in x for x in h1["clipped"])
    assert h1["log_ratios"][5] == pytest.approx(math.log((54 / 100) / (1 / 100)))  # srpt 54 met over the floor


def test_fallback_to_005_primary(tmp_path):
    _aa(tmp_path, fifo=(38, 38, 19), stock=(38, 38, 19))  # FIFO about 0.95 at 0.1: above the band
    for k in range(3):
        _run(tmp_path, f"band_c0.05_w{k}_fifo", (20 + k, 20, 10))
    _primary(tmp_path, c=0.05)
    res = S.score([tmp_path], draws=50)
    assert not res["band_0.1"]["inside"] and res["band_0.05"]["inside"] and res["primary_cell"] == 0.05
    assert res["power"]["from"] == "band runs at 0.05"
    assert res["family"]["scorable"] and res["family"]["compress"] == 0.05


def test_not_evaluable_when_both_bands_miss(tmp_path):
    _aa(tmp_path, fifo=(38, 38, 19), stock=(38, 38, 19))
    for k in range(3):
        _run(tmp_path, f"band_c0.05_w{k}_fifo", (39, 39, 19))
    res = S.score([tmp_path], draws=20)
    assert res["primary_cell"] is None and "not evaluable" in res["verdict"]


# ---- plan

def test_plan_items_and_windows():
    assert V.window(0.1, 0) == (1800.0, 1860.0) and V.window(0.05, 2) == (1860.0, 1890.0)
    assert V.slice_args(0.1, 0)[3:6] == ["1794", "--wall-s", "660"]
    prim = V.items("primary")
    assert len(prim) == 50 and len(set(prim)) == 50 and prim[5].startswith("run:class:c0.1_w1_class")
    aa = V.items("aa")
    assert aa[0].startswith("stock:aa_c0.1_w0_stock") and aa[2].startswith("run:fifo:aa_c0.1_w1_fifo")
    assert V.items("band005")[0].startswith("run:fifo:band_c0.05_w0_fifo")
    assert len(V.items("secondary")) == 15 and len(V.items("repeats")) == 5


def test_plan_005_primary_path_names_unique():
    p = V.items("primary", 0.05)
    assert len(p) == 50 and all(":c0.05_w" in i for i in p)
    sec = V.items("secondary", 0.05)
    assert len(sec) == 15 and all(":c0.1_w" in i for i in sec)
    names = [i.split(":")[2] for ph in ("aa", "band005", "primary", "repeats", "secondary") for i in V.items(ph, 0.05)]
    assert len(names) == len(set(names)) == 79


def test_refused_band_is_undecided_then_not_evaluable(tmp_path):
    """Review R2-2: a refused band run is rerun once; it never triggers the 0.05 fallback."""
    a, r = tmp_path / "a", tmp_path / "rerun"
    a.mkdir()
    r.mkdir()
    _aa(a, fifo=(20, 20, 10))
    (a / "aa_c0.1_w1_fifo").rename(tmp_path / "moved")
    _run(a, "aa_c0.1_w1_fifo", (21, 20, 10), pids=2)  # an engine restart: refused
    for k in range(3):
        _run(a, f"band_c0.05_w{k}_fifo", (20, 20, 10))  # inside: must not become primary by a refusal
    res = S.score([a], draws=20)
    assert res["band_0.1"]["inside"] is None and res["primary_cell"] is None and "rerun" in res["verdict"]
    _run(r, "aa_c0.1_w1_fifo", (21, 20, 10), pids=2)  # the rerun is refused too
    res = S.score([a], draws=20, rerun_roots=[r])
    assert res["primary_cell"] is None and "cell 0.1 not evaluable" in res["verdict"]
    r2 = tmp_path / "rerun2"
    r2.mkdir()
    _run(r2, "aa_c0.1_w1_fifo", (21, 20, 10))  # a good rerun: 0.1 is decided and inside
    res = S.score([a], draws=20, rerun_roots=[r2])
    assert res["band_0.1"]["inside"] and res["primary_cell"] == 0.1
