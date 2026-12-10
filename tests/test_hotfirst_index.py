"""Unit tests of the hot-first index as implemented in the screen (analysis/exploratory/hotfirst_screen.py, PoC)."""
import math
import pathlib
import sys
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "exploratory"))
sys.path.insert(0, str(ROOT / "sim"))

import hotfirst_screen as H  # noqa: E402

R = 1.0  # bits per second, so bits = seconds of work
STEP = 0.0


def req(rid, arrival, slo):
    return SimpleNamespace(rid=rid, arrival=arrival, slo=slo)


def key(s, r, bits, now, total=None, n=2):
    return s.hkey(r, bits, now, (bits if total is None else total, n))


def test_late_before_slack_only_when_live_is_safe():
    s = H.HotScheme(STEP, R, "queue", None)
    live_safe = req(1, 0.0, 100.0)  # finish at 1, deadline 100, W = 1: no loss
    dead = req(2, 0.0, 1.0)  # finish at 11 > deadline 1
    assert key(s, dead, 1.0, 10.0, total=2.0) < key(s, live_safe, 1.0, 0.0, total=2.0)


def test_live_at_risk_beats_dead():
    s = H.HotScheme(STEP, R, "queue", None)
    at_risk = req(1, 0.0, 2.0)  # finish at 1, deadline 2, W = 5: loses value
    dead = req(2, -20.0, 2.0)  # 19 s late at finish, tau = 2: value e^-9.5
    now = 0.0
    assert key(s, at_risk, 1.0, now, total=6.0) < key(s, dead, 1.0, now, total=6.0)


def test_tau_to_zero_is_live_before_dead():
    s = H.HotScheme(STEP, R, "queue", None, tau_mult=1e-9)
    live = req(1, 0.0, 50.0)  # ample slack: index 0, tier 2
    dead = req(2, 0.0, 1.0)  # late at any finish: value 0, tier 3
    at_risk = req(3, 0.0, 3.0)  # live, misses if delayed by W
    ks = {n: key(s, r, 1.0, 0.0 if n != "dead" else 5.0, total=10.0) for n, r in
          (("live", live), ("dead", dead), ("risk", at_risk))}
    assert ks["risk"][0] == 1 and ks["live"][0] == 2 and ks["dead"][0] == 3
    assert ks["risk"] < ks["live"] < ks["dead"]


def test_less_late_first_among_dead():
    s = H.HotScheme(STEP, R, "queue", None)
    a, b = req(1, 0.0, 2.0), req(2, -4.0, 2.0)  # same size; b is 4 s later
    assert key(s, a, 1.0, 5.0, total=2.0) < key(s, b, 1.0, 5.0, total=2.0)


def test_cap_tier_first_in_cap_order():
    s = H.HotScheme(STEP, R, "queue", 2)
    stale_old, stale_new = req(1, 0.0, 1.0), req(2, 0.5, 1.0)  # caps 3 and 3.5
    fresh = req(3, 3.9, 1.0)
    now = 4.0
    k_old, k_new, k_fresh = (key(s, r, 1.0, now, total=3.0, n=3) for r in (stale_old, stale_new, fresh))
    assert k_old[0] == 0 and k_new[0] == 0 and k_fresh[0] != 0
    assert k_old < k_new < k_fresh


def test_value_model():
    assert H.value(1.0, 2.0, 1) == 1.0
    assert math.isclose(H.value(4.0, 2.0, 1), math.exp(-1.0))
    assert H.value(4.0, 2.0, 0) == 0.0
    assert H.value(float("nan"), 2.0, 1) == 0.0


def test_tau_to_zero_cap_stays_on_budget():
    s = H.HotScheme(STEP, R, "queue", 2, tau_mult=1e-9)
    late_one_budget = req(1, 0.0, 2.0)  # deadline 2, cap 2 + 2 x 2 = 6; at now 4 it is late but not capped
    past_cap = req(2, 0.0, 1.0)  # cap 1 + 2 = 3; at now 4 it is capped
    live = req(3, 3.5, 10.0)
    k_late, k_cap, k_live = (key(s, r, 1.0, 4.0, total=3.0, n=3) for r in (late_one_budget, past_cap, live))
    assert k_cap[0] == 0 and k_late[0] == 3 and k_live[0] in (1, 2)
    assert k_cap < k_live < k_late
