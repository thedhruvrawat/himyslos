"""Hand cases and invariants for the kvsim compute model, topologies, schemes and runner.

The invariants and analytic checks are the simulator rules of the project.
"""
import importlib.util
import pathlib

import pytest

from kvsim.compute import PrefillModel, Request, releases, schedule
from kvsim.policies import Scheme, mix
from kvsim.run import lost_to_network, simulate
from kvsim.topology import pooled, single_link, two_site

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ecmp", ROOT / "analysis" / "ecmp_collisions.py")
ecmp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ecmp)


INSTANT = PrefillModel()  # zero prefill time


def requests(specs, model=INSTANT, instances=1):
    """specs: (arrival, tokens, kv_bits, slo) tuples."""
    rs = [Request(i, a, n, "c", slo, bits) for i, (a, n, bits, slo) in enumerate(specs)]
    return schedule(rs, instances, model)


def ttfts(records):
    return [r["ttft"] for r in records]


def test_prefill_schedule_is_fcfs_on_the_first_free_instance():
    rs = requests([(0.0, 10, 0, 1), (0.0, 10, 0, 1), (0.5, 10, 0, 1)], PrefillModel(fixed=1.0), instances=2)
    assert [(r.instance, r.prefill_start, r.prefill_end) for r in rs] == [(0, 0.0, 1.0), (1, 0.0, 1.0),
                                                                        (0, 1.0, 2.0)]


def test_roofline_prefill_time_matches_hand_arithmetic():
    # 1e9 active params, 10 attention layers of widths 100 + 100, 1e12 FLOP/s, 1 GPU, MFU 0.5:
    # T(n) = (2e9 n + 2000 n^2) / 5e11, so T(1000) = (2e12 + 2e9) / 5e11 = 4.004 s
    m = PrefillModel.roofline(1e9, 10, 100, 100, 1e12, 1)
    assert m.time(1000) == pytest.approx(4.004)


def test_layerwise_and_pull_release_times():
    r = requests([(0.0, 10, 8e9, 5.0)], PrefillModel(fixed=1.0))[0]
    assert releases(r, 4) == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert releases(r, 4, "pull") == [1.0] * 4


def test_one_request_on_one_link_matches_hand_arithmetic():
    # 8e9 bits in 4 units of 2e9 on 10 Gb/s (0.2 s each), released at 0.25, 0.5, 0.75, 1.0: the last lands at 1.2 s
    rs = requests([(0.0, 10, 8e9, 5.0)], PrefillModel(fixed=1.0))
    rec, _ = simulate(rs, single_link(10e9), Scheme("fair", "pin"), units=4)
    assert rec[0]["transfer_end"] == pytest.approx(1.2) and rec[0]["ttft"] == pytest.approx(1.23)
    rec, _ = simulate(rs, single_link(10e9), Scheme("fair", "pin"), units=4, mode="pull")
    assert rec[0]["transfer_end"] == pytest.approx(1.8)  # all 8e9 bits leave at 1.0 s


def synthetic(n=12):
    specs = [(0.1 * i, 100 + 37 * i, (1 + (i * 7) % 5) * 1e9, 0.4 + 0.1 * (i % 3)) for i in range(n)]
    return requests(specs, PrefillModel(fixed=0.05, per_token=1e-4), instances=3)


@pytest.mark.parametrize("ordering", ["fair", "fifo", "edf", "srpt"])
def test_one_wan_path_equals_the_single_link_model(ordering):
    a, _ = simulate(synthetic(), two_site(3, 2, [10e9]), Scheme(ordering, "pin"), units=4, check=True)
    b, _ = simulate(synthetic(), single_link(10e9, 3, 2), Scheme(ordering, "pin"), units=4, check=True)
    assert ttfts(a) == pytest.approx(ttfts(b), rel=1e-9)


@pytest.mark.parametrize("ordering", ["fair", "edf"])
def test_splitting_every_unit_equals_the_pooled_link(ordering):
    topo = two_site(3, 2, [5e9, 5e9])
    a, _ = simulate(synthetic(), topo, Scheme(ordering, "split"), units=4, check=True)
    b, _ = simulate(synthetic(), pooled(topo), Scheme(ordering, "pin"), units=4, check=True)
    assert ttfts(a) == pytest.approx(ttfts(b), rel=1e-9)


def test_identical_inputs_give_identical_records():
    def once():
        return simulate(synthetic(), two_site(3, 2, [6e9, 4e9]), Scheme("edf", "slack", 0.5), units=4)[0]
    assert once() == once()


def test_lost_to_network_counts_misses_that_an_infinite_fabric_would_meet():
    # two 1e10-bit transfers released at 0 on one 10 Gb/s path: fair sharing lands both at 2 s, past the 1.5 s SLO;
    # with an infinite fabric both land at once
    rs = requests([(0.0, 10, 1e10, 1.5), (0.0, 10, 1e10, 1.5)], instances=2)
    rec, _ = lost_to_network(rs, two_site(2, 1, [10e9]), {"ordering": "fair", "chooser": "pin"}, units=1)
    assert [r["met"] for r in rec] == [False, False] and [r["lost"] for r in rec] == [True, True]


def test_the_counterfactual_keeps_nic_line_rates():
    rs = requests([(0.0, 10, 1e10, 1.5)])
    rec, _ = lost_to_network(rs, two_site(1, 1, [1e12], nic_bps=5e9), {"ordering": "fair", "chooser": "pin"},
                             units=1)
    assert rec[0]["met_cf"] is False and rec[0]["lost"] is False  # the 5 Gb/s NIC alone needs 2 s
    rec, _ = lost_to_network(rs, two_site(1, 1, [1e12], nic_bps=5e9), {"ordering": "fair", "chooser": "pin"},
                             nic_too=True, units=1)
    assert rec[0]["met_cf"] is True and rec[0]["lost"] is True


def test_pinned_equal_flows_match_the_balls_into_bins_expected_max():
    # 8 equal one-unit requests at t = 0 on 4 equal paths: the last finishes at (max load) x b / c
    n, paths, seeds = 8, 4, 1000
    rs = requests([(0.0, 10, 1e9, 100.0)] * n, instances=n)
    lasts = []
    for seed in range(seeds):
        rec, _ = simulate(rs, two_site(n, 1, [1e9] * paths), Scheme("fair", "pin", seed=seed), units=1)
        lasts.append(max(r["transfer_end"] for r in rec))
    assert sum(lasts) / seeds == pytest.approx(float(ecmp.expected_max(n, paths)), abs=0.08)


def test_the_slack_rule_takes_the_feasible_path_with_least_slack():
    # H (due 1.5 s) takes path 0 at t = 0; X (due 1.7 s, 5e9 bits) arrives at 0.5 s with H's 5e9 bits left on path 0.
    # Counting H (more urgent): slack 0.17 s on path 0 and 0.67 s on path 1, so best fit picks path 0 and still
    # meets X; minimum predicted finish picks the empty path 1.
    rs = requests([(0.0, 10, 1e10, 1.5), (0.5, 10, 5e9, 1.2)], instances=2)
    topo = two_site(2, 1, [10e9, 10e9])
    wan0, wan1 = (p[1] for p in topo.paths(1, 0))
    rec, engine = simulate(rs, topo, Scheme("edf", "slack"), units=1)
    x = next(f for f in engine.finished if f.owner[0] == 1)
    assert x.path[1] == wan0 and all(r["met"] for r in rec) and rec[1]["transfer_end"] == pytest.approx(1.5)
    _, engine = simulate(rs, topo, Scheme("edf", "min_finish"), units=1)
    assert next(f for f in engine.finished if f.owner[0] == 1).path[1] == wan1


def test_a_hopeless_unit_waits_in_the_scavenger_class_for_at_most_the_cap():
    # Y (due 0.2 s, 1e10 bits on 10 Gb/s) can never make it: it drops below Z (due 5 s) for at most 0.5 s, then
    # returns to its EDF class, which outranks Z, and finishes at 0.5 + 1.0 = 1.5 s
    rs = requests([(0.0, 10, 1e10, 0.2), (0.0, 10, 1e10, 5.0)], instances=2)
    rec, engine = simulate(rs, two_site(2, 1, [10e9]), Scheme("edf", "slack", hopeless_cap_s=0.5), units=1)
    y = next(f for f in engine.finished if f.owner[0] == 0)
    assert y.finish == pytest.approx(1.5) and not rec[0]["met"] and rec[1]["met"]


def test_spill_leaves_the_primary_path_only_when_the_deadline_would_be_missed():
    # FIFO, so H (arrival 0, 1e10 bits) outranks X (arrival 0.5 s, 5e9 bits); a seed pins both to one primary path.
    # At 0.5 s H has 5e9 bits left there, so X would finish at 1.5 s: with a 1.2 s budget (due 1.7 s) it stays;
    # with 0.8 s (due 1.3 s) it would miss, so it spills to the other path and lands at 1.0 s
    seed = next(s for s in range(64) if mix(s, 0) % 2 == mix(s, 1) % 2)
    topo = two_site(2, 1, [10e9, 10e9])
    for slo_x, spills in ((1.2, False), (0.8, True)):
        rs = requests([(0.0, 10, 1e10, 1.5), (0.5, 10, 5e9, slo_x)], instances=2)
        rec, engine = simulate(rs, topo, Scheme("fifo", "spill", seed=seed), units=1)
        primary = topo.paths(rs[1].instance, 0)[mix(seed, 1) % 2]  # FCFS may put X on either instance
        x = next(f for f in engine.finished if f.owner[0] == 1)
        assert (x.path != primary) == spills and rec[1]["met"], slo_x


def test_llf_orders_by_deadline_minus_the_time_the_rest_needs():
    # on 10 Gb/s: A (1e10 bits, due 1.53 s) has laxity 0.53 s, B (2e9 bits, due 1.3 s) 1.1 s. LLF serves A first
    # (A lands at 1.0 s, B at 1.2 s); EDF serves B first (B at 0.2 s, A at 1.2 s). Both meet all: on one link with
    # every deadline feasible, EDF is optimal too, so the orderings differ only in order here
    rs = requests([(0.0, 10, 1e10, 1.53), (0.0, 10, 2e9, 1.3)], instances=2)
    rec, _ = simulate(rs, single_link(10e9, 2, 1), Scheme("llf", "pin", rate_bps=10e9), units=1)
    assert [r["transfer_end"] for r in rec] == pytest.approx([1.0, 1.2]) and all(r["met"] for r in rec)
    rec, _ = simulate(rs, single_link(10e9, 2, 1), Scheme("edf", "pin"), units=1)
    assert [r["transfer_end"] for r in rec] == pytest.approx([1.2, 0.2]) and all(r["met"] for r in rec)


def test_nuska_levels_follow_mlu_and_only_promote():
    # thresholds 0.5 * 4^-i = 0.125, 0.03125, 0.0078, ...; MLU = bits / ((deadline - decode - now) * rate)
    # 1e10 bits on 10 Gb/s need 1 s; the deadline leaves 100 s - now after the 0.03 s decode step
    sch = Scheme("nuska", "pin", rate_bps=10e9)
    r = requests([(0.0, 10, 1e10, 100.03)])[0]
    assert sch.key(r, 1e10, 0.0)[0] == 3  # MLU 0.01
    assert sch.key(r, 1e10, 90.0)[0] == 2  # MLU 0.1
    assert sch.key(r, 1e10, 95.0)[0] == 1  # MLU 0.2
    assert sch.key(r, 1e9, 95.0)[0] == 1  # MLU 0.02 would be level 3, but levels only move up


def test_nuska_demotes_an_infeasible_request_so_the_other_meets():
    # A (1e10 bits, due 0.8 s) needs 1 s: MLU 1.3 > 1. Demoted, it yields to B (1e10 bits, due 1.5 s), which meets;
    # without demotion A's MLU puts it first and both miss
    rs = requests([(0.0, 10, 1e10, 0.8), (0.0, 10, 1e10, 1.5)], instances=2)
    rec, _ = simulate(rs, single_link(10e9, 2, 1), Scheme("nuska", "pin", hopeless_cap_s=1e9), units=1)
    assert [r["met"] for r in rec] == [False, True]
    rec, _ = simulate(rs, single_link(10e9, 2, 1), Scheme("nuska", "pin"), units=1)
    assert [r["met"] for r in rec] == [False, False]


def test_moore_hodgson_drops_the_largest_to_save_two():
    # one 10 Gb/s pipe; A (8e9 bits), B and C (3e9 each), all due 1.0 s (0.97 s after the decode step), all at t = 0.
    # EDF order A, B, C: B would land at 1.1 s, so Moore-Hodgson drops the largest kept, A, and B and C meet.
    # EDF-drop drops only the late requests themselves (B, then C), so only A meets
    rs = requests([(0.0, 10, 8e9, 1.0), (0.0, 10, 3e9, 1.0), (0.0, 10, 3e9, 1.0)], instances=3)
    rec, _ = simulate(rs, single_link(10e9, 3, 1), Scheme("mh", "pin", hopeless_cap_s=1e9), units=1)
    assert [r["met"] for r in rec] == [False, True, True]
    rec, _ = simulate(rs, single_link(10e9, 3, 1), Scheme("edf", "pin", hopeless_cap_s=1e9), units=1)
    assert [r["met"] for r in rec] == [True, False, False]
