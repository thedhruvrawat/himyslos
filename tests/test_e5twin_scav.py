"""analysis/exploratory/e5twin_scav.py (ScavScheme) and e5twin_scav_score.py (D334's rule): hand-checked synthetic
cases only. No screen output is read."""
import math
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "analysis" / "exploratory"))
import e5twin_scav as S  # noqa: E402
import e5twin_scav_score as SC  # noqa: E402

from kvsim.compute import Request  # noqa: E402
from kvsim.policies import Scheme  # noqa: E402
from kvsim.run import simulate  # noqa: E402
from kvsim.topology import single_link  # noqa: E402


# ScavScheme: one 1 b/s link, believed rate 1, decode step 0, every unit released at t = 0.
# A (rid 0): 4 bits, slo 5; B (rid 1): 3 bits, slo 3; C (rid 2): 2 bits, slo 4. The MH walk in deadline order keeps
# B, then C would land at 5 > 4 so B (largest) goes; A would land at 6 > 5 so A goes. Kept: C, served [0, 2].
def _run(scheme):
    reqs = [Request(0, 0.0, 1, "a", 5.0, 4.0), Request(1, 0.0, 1, "b", 3.0, 3.0), Request(2, 0.0, 1, "c", 4.0, 2.0)]
    for r in reqs:
        r.instance, r.prefill_start, r.prefill_end = 0, 0.0, 0.0
    recs, _ = simulate(reqs, single_link(1.0), scheme, units=1, mode="pull", decode_step=0.0)
    return {r["rid"]: r["ttft"] for r in recs}


def _scav(bg, g=1):
    return S.ScavScheme(bg, ordering="mh", hopeless_cap_s=1e9, mh_compute_test=False, rate_bps=1.0, late_abort=g,
                        decode_step=0.0)


def test_mh_opt_drops_both_victims():
    t = _run(Scheme(ordering="mh", hopeless_cap_s=1e9, true_drop=True, mh_compute_test=False, rate_bps=1.0,
                    decode_step=0.0))
    assert t[2] == pytest.approx(2.0) and math.isnan(t[0]) and math.isnan(t[1])


def test_arrival_order_serves_oldest_then_aborts_past_cap():
    t = _run(_scav("arrival"))  # equal arrivals: rid order, A [2, 6] (cap 10), then B would end at 9 > cap 6
    assert t[2] == pytest.approx(2.0) and t[0] == pytest.approx(6.0) and math.isnan(t[1])


@pytest.mark.parametrize("bg", ["cap", "srpt", "mh"])
def test_cap_srpt_and_mh_orders_serve_b_then_a(bg):
    t = _run(_scav(bg))  # B (cap 6, 3 bits) [2, 5], A [5, 9] within cap 10; the cap walk from t = 2 drops nothing
    assert t[2] == pytest.approx(2.0) and t[1] == pytest.approx(5.0) and t[0] == pytest.approx(9.0)


def test_walk_victims_are_recorded():
    s = _scav("arrival")
    _run(s)
    assert s.ever == {0, 1}  # A and B were moved to the background; C was kept


def test_g2_widens_the_cap():
    t = _run(_scav("arrival", g=2))  # B's cap is 9: A [2, 6], B [6, 9] lands exactly at its cap
    assert t[0] == pytest.approx(6.0) and t[1] == pytest.approx(9.0)


def test_background_keys_sort_after_every_kept_key_and_scavenger():
    s = _scav("cap")
    r = Request(5, 1.0, 1, "x", 2.0, 8.0)
    k = s.bg_key(r, 8.0)
    assert k > (1e300, 0) and k > (math.inf,) and k == (math.inf, 1.0 + 2 * 2.0, 5)
    s.bg_victims = {5}
    s.bg = "mh"
    assert s.bg_key(r, 8.0) > s.bg_key(Request(6, 1.0, 1, "x", 2.0, 8.0), 8.0)  # a walk victim goes last


def test_bg_walk_is_moore_hodgson_on_caps():
    s = _scav("mh", g=0)  # g = 0: cap = arrival + slo
    reqs = {1: Request(1, 0.0, 1, "x", 3.0, 3.0), 2: Request(2, 0.0, 1, "x", 4.0, 2.0),
            3: Request(3, 0.0, 1, "x", 5.0, 4.0)}
    assert s.bg_walk(0.0, reqs, {1: 3.0, 2: 2.0, 3: 4.0}) == {1, 3}


def test_bg_walk_starts_after_the_kept_bits():
    s = _scav("mh", g=0)
    reqs = {1: Request(1, 0.0, 1, "x", 3.0, 3.0), 2: Request(2, 0.0, 1, "x", 4.0, 2.0)}
    assert s.bg_walk(0.0, reqs, {1: 3.0, 2: 2.0}) == {1}  # from now: 1 lands at 3, then 2 at 5 > 4, 1 goes
    assert s.bg_walk(0.0, reqs, {1: 3.0, 2: 2.0}, ahead=3.0) == {1, 2}  # behind 3 kept bits: 1 goes, 2 lands at 5 > 4


def test_scav_scheme_rejects_bad_settings():
    with pytest.raises(ValueError):
        S.ScavScheme("lifo", ordering="mh", hopeless_cap_s=1e9, mh_compute_test=False, late_abort=1)
    with pytest.raises(ValueError):
        S.ScavScheme("cap", ordering="mh", hopeless_cap_s=1e9, mh_compute_test=False, late_abort=None)
    with pytest.raises(ValueError):
        S.ScavScheme("cap", ordering="mh", hopeless_cap_s=1e9, true_drop=True, mh_compute_test=False, late_abort=1)


# cell_job on a tiny slice: victims and the failed-at-cap rows (D336), by invariants of the output.
def test_cell_job_victims_and_failed_rows(tmp_path):
    import json
    import random

    import yaml
    rng, t = random.Random(2), 0.0
    with open(tmp_path / "c0.1_x0.jsonl", "w") as f:
        for i in range(40):
            t += rng.expovariate(1 / 0.6)
            kl, slo = rng.choice([("short", 2.0), ("long", 6.0), ("very_long", 10.0)])
            f.write(json.dumps({"rid": i, "arrival_s": t, "served_tokens": rng.randint(900, 20000), "klass": kl,
                                "slo": slo}) + "\n")
    c = yaml.safe_load(open(ROOT / "tests/fixtures/e5twin_scav.yaml"))  # the twin config, as a fixture
    c["slices_dir"], c["warmup_trace_s"] = str(tmp_path), 0.0
    slo = {i: json.loads(x)["slo"] for i, x in enumerate(open(tmp_path / "c0.1_x0.jsonl"))}
    for arm, g in (("mh_scav_cap_g1", 1), ("mh_scav_arrival_g2", 2)):
        row, lat = S.cell_job((c, "x0", arm))
        failed = [x for x in lat if x["failed"] == 1]
        assert row["victims"] > 0 and row["victims_served"] <= row["victims"]
        assert len(failed) == row["dropped"] == row["scored"] - row["served"] > 0
        assert row["failed_not_victim"] == 0  # D337 N1: a cap failure is a victim at every G
        assert row["dropped"] == row["victims"] - row["victims_served"]
        assert all(x["lateness_s"] == g * slo[x["rid"]] for x in failed)
        assert all(x["lateness_s"] > 0 for x in lat if x["failed"] == 0)
    row, lat = S.cell_job((c, "x0", "mh_opt"))
    assert row["victims"] == row["dropped"] > 0 and row["victims_served"] == 0 and all(x["failed"] == 0 for x in lat)


# Scorer: synthetic cells, 12 windows of 100 scored each (1,200 per arm), counts spread evenly.
def _cells(spec, vic=None):
    """spec: arm -> (met, within_g1, within_g2) pooled counts (multiples of 12); vic: arm -> (victims, served)."""
    vic = vic or {}
    out = []
    for w in SC.WINDOWS:
        for arm, (m, g1, g2) in spec.items():
            v, vs = vic.get(arm, (120, 96))
            out.append({"window": w, "arm": arm, "scored": "100", "met": str(m // 12),
                        "served_within_g1": str(g1 // 12), "served_within_g2": str(g2 // 12),
                        "victims": str(v // 12), "victims_served": str(vs // 12)})
    return out


def _spec(**over):
    base = {"fifo": (960, 1080, 1104), "mh_opt": (1080, 1080, 1080)}
    for a in SC.CANDIDATES:
        base[a] = (1080, 1104, 1128)
    base.update(over)
    return base


def _lat(p99, failed=None):
    """lateness rows: one served miss per arm at p99[arm] (default 1.0); failed: arm -> list of cap lateness rows."""
    rows = [{"window": "x0", "arm": a, "failed": "0", "lateness_s": str(p99.get(a, 1.0))} for a in SC.ARMS]
    for a, xs in (failed or {}).items():
        rows += [{"window": "x0", "arm": a, "failed": "1", "lateness_s": str(x)} for x in xs]
    return rows


def _pick(spec, lat=None, vic=None):
    return SC.choose(SC.table(_cells(spec, vic), lat or _lat({})))


def test_pick_highest_within_cap_among_eligible():
    assert _pick(_spec(mh_scav_srpt_g1=(1080, 1176, 1176)))["pick"] == "mh_scav_srpt_g1"  # 98.0% vs 92.0%


def test_ineligible_when_on_time_more_than_one_point_below_mh_opt():
    t = SC.table(_cells(_spec(mh_scav_srpt_g1=(1056, 1200, 1200))), _lat({}))  # 88.0% vs 90.0%: out
    pick, elig, fb, _ = SC.select(t, 1)
    assert pick != "mh_scav_srpt_g1" and "mh_scav_srpt_g1" not in elig and not fb


def test_exactly_one_point_below_is_eligible():
    t = SC.table(_cells(_spec(mh_scav_srpt_g1=(1068, 1200, 1200))), _lat({}))  # 89.0% vs 90.0%: in
    assert t["mh_opt"]["on_time"] - t["mh_scav_srpt_g1"]["on_time"] == Fraction(1, 100)
    assert SC.select(t, 1)[0] == "mh_scav_srpt_g1"


def test_tie_within_one_point_goes_to_the_simpler_order():
    spec = _spec(mh_scav_mh_g1=(1080, 1116, 1128), mh_scav_srpt_g1=(1080, 1128, 1128))  # 93.0% vs 94.0%: a tie;
    lat = {a: 2.0 for a in SC.CANDIDATES} | {"mh_scav_mh_g1": 0.1}  # arrival and cap at 92.0%: 2 points out
    assert SC.select(SC.table(_cells(spec), _lat(lat)), 1)[0] == "mh_scav_srpt_g1"  # D337 N2: lateness ignored


def test_lateness_and_failures_never_change_the_pick():
    spec = _spec(mh_scav_cap_g1=(1080, 1116, 1116))  # 93.0% against 92.0%: arrival (simpler) ties with cap
    base = SC.select(SC.table(_cells(spec), _lat({})), 1)[0]
    lat = {a: 50.0 for a in SC.CANDIDATES} | {"mh_scav_cap_g1": 0.0}
    t = SC.table(_cells(spec), _lat(lat, {"mh_scav_arrival_g1": [99.0] * 30}))
    assert base == SC.select(t, 1)[0] == "mh_scav_arrival_g1"
    assert t["mh_scav_arrival_g1"]["failed_at_cap_n"] == 30 and "tiebreak_p99_s" not in t["mh_scav_arrival_g1"]


def test_full_tie_goes_to_arrival():
    assert _pick(_spec(**{a: (1080, 1104, 1104) for a in SC.CANDIDATES}))["pick"] == "mh_scav_arrival_g1"


def test_fallback_when_none_eligible_reports_cost():
    spec = _spec(**({a: (1032, 1200, 1200) for a in SC.CANDIDATES} | {"mh_scav_cap_g1": (1044, 1104, 1104)}))
    pick, elig, fb, cost = SC.select(SC.table(_cells(spec), _lat({})), 1)
    assert fb and elig == [] and pick == "mh_scav_cap_g1" and cost == pytest.approx(0.03)


def test_g_is_the_smallest_meeting_the_victim_bar():
    vic = {a: (120, 60) for a in SC.CANDIDATES}  # exactly 0.5 at G = 1: G = 1
    ch = _pick(_spec(), vic=vic)
    assert ch["G"] == 1 and ch["bar_met"] and ch["pick"] == "mh_scav_arrival_g1"


def test_g2_when_g1_misses_the_bar():
    vic = {a: (120, 48) for a in SC.CANDIDATES} | {f"mh_scav_{o}_g2": (120, 72) for o in SC.ORDERS}  # 0.4, 0.6
    ch = _pick(_spec(mh_scav_cap_g2=(1080, 1104, 1176)), vic=vic)
    assert ch["G"] == 2 and ch["bar_met"] and ch["pick"] == "mh_scav_cap_g2"
    assert ch["per_G"][1]["victims_served_share"] == Fraction(2, 5) and not ch["per_G"][1]["meets_bar"]


def test_g1_bar_uses_g1s_chosen_order_only():
    vic = {a: (120, 48) for a in SC.CANDIDATES} | {"mh_scav_srpt_g1": (120, 96)}  # srpt g1 meets it but loses
    ch = _pick(_spec(mh_scav_cap_g1=(1080, 1176, 1176)), vic=vic)  # the order rule picks cap at G = 1 (0.4)
    assert ch["per_G"][1]["pick"] == "mh_scav_cap_g1" and ch["G"] == 2


def test_neither_g_meets_the_bar_gives_g2_with_limit():
    vic = {a: (120, 36) for a in SC.CANDIDATES}
    ch = _pick(_spec(), vic=vic)
    assert ch["G"] == 2 and not ch["bar_met"] and ch["pick"] == "mh_scav_arrival_g2"


def test_no_victims_is_refused():
    with pytest.raises(SystemExit):
        _pick(_spec(), vic={a: (0, 0) for a in SC.CANDIDATES})


def test_percentiles_and_empty_lateness():
    lat = [{"window": "x0", "arm": "mh_scav_cap_g1", "failed": "0", "lateness_s": str(v)} for v in range(101)]
    t = SC.table(_cells(_spec()), lat)
    assert t["mh_scav_cap_g1"]["late_p50_s"] == 50.0 and t["mh_scav_cap_g1"]["late_p99_s"] == 99.0
    assert t["fifo"]["late_n"] == 0 and t["fifo"]["late_p99_s"] == 0.0 and t["mh_scav_mh_g2"]["failed_at_cap_n"] == 0


def test_missing_or_duplicate_cell_is_refused():
    cells = _cells(_spec())
    with pytest.raises(SystemExit):
        SC.table(cells[1:], _lat({}))
    with pytest.raises(SystemExit):
        SC.table(cells + cells[:1], _lat({}))


@pytest.mark.parametrize("row", [{"window": "w0", "arm": "fifo"}, {"window": "x12", "arm": "fifo"},
                                 {"window": "x0", "arm": "mh_scav_lifo_g1"}])
def test_lateness_rows_outside_the_screen_are_refused(row):
    with pytest.raises(SystemExit):
        SC.table(_cells(_spec()), _lat({}) + [{**row, "failed": "0", "lateness_s": "1.0"}])
