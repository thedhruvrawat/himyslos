"""Analytic checks and invariants for the kvsim fluid engine."""
import math
import random

import pytest

from kvsim.engine import Engine, Flow, maxmin


def run(capacity, flows, engine_kw=None, **run_kw):
    e = Engine(capacity, check=True, **(engine_kw or {}))
    for f in flows:
        e.add(f)
    e.run(**run_kw)
    return {f.fid: f.finish for f in e.finished}, e


def random_mesh(seed, n_links=6, n_flows=40):
    rng = random.Random(seed)
    caps = [rng.uniform(1, 10) for _ in range(n_links)]
    flows = [Flow(i, rng.uniform(1, 50), rng.uniform(0, 5),
                  tuple(sorted(rng.sample(range(n_links), rng.randint(1, 3)))), klass=rng.randint(0, 2))
             for i in range(n_flows)]
    return caps, flows


def test_one_flow_finishes_at_size_over_capacity():
    fin, _ = run([10.0], [Flow("a", 30.0, 0.0, (0,))])
    assert fin["a"] == pytest.approx(3.0)


def test_two_equal_flows_finish_together_under_fair_sharing():
    fin, _ = run([10.0], [Flow("a", 30.0, 0.0, (0,)), Flow("b", 30.0, 0.0, (0,))])
    assert fin["a"] == pytest.approx(6.0) and fin["b"] == pytest.approx(6.0)


def test_maxmin_on_two_links_matches_the_hand_solution():
    # A on link 0 (capacity 1), B on links 0 and 1, C on link 1 (capacity 2): link 0 holds A and B at 0.5, C gets 1.5
    assert maxmin([(0,), (0, 1), (1,)], [1.0, 2.0]) == pytest.approx([0.5, 0.5, 1.5])


def test_strict_priority_starves_the_lower_class_until_the_higher_finishes():
    hi, lo = Flow("hi", 20.0, 0.0, (0,), klass=0), Flow("lo", 10.0, 0.0, (0,), klass=1)
    fin, _ = run([10.0], [hi, lo])
    assert fin["hi"] == pytest.approx(2.0) and fin["lo"] == pytest.approx(3.0)
    assert lo.first_byte == pytest.approx(2.0)


def test_a_lower_class_uses_capacity_the_higher_class_cannot():
    # hi is held to 4 by its NIC (link 1); lo shares link 0 (capacity 10) and takes the other 6
    hi, lo = Flow("hi", 8.0, 0.0, (0, 1), klass=0), Flow("lo", 12.0, 0.0, (0,), klass=1)
    fin, _ = run([10.0, 4.0], [hi, lo])
    assert fin["hi"] == pytest.approx(2.0) and fin["lo"] == pytest.approx(2.0)


def test_no_bytes_before_release():
    late = Flow("late", 10.0, 5.0, (0,))
    fin, _ = run([10.0], [late])
    assert late.first_byte == pytest.approx(5.0) and fin["late"] == pytest.approx(6.0)


def test_capacity_change_mid_flow():
    # 10 bits in the first second at 10 b/s, then 20 bits at 5 b/s: finishes at 5 s
    fin, _ = run([10.0], [Flow("a", 30.0, 0.0, (0,))], engine_kw={"capacity_events": [(1.0, 0, 5.0)]})
    assert fin["a"] == pytest.approx(5.0)


def test_infinite_links_finish_at_release_while_a_finite_nic_still_binds():
    fin, _ = run([math.inf, 10.0], [Flow("fabric", 50.0, 1.0, (0,)), Flow("nic", 50.0, 1.0, (0, 1))])
    assert fin["fabric"] == pytest.approx(1.0) and fin["nic"] == pytest.approx(6.0)


def test_srpt_on_one_link_matches_the_hand_schedule():
    def srpt(e):  # rank by remaining bits; ties by id
        for rank, f in enumerate(sorted(e.active, key=lambda f: (f.remaining, f.fid))):
            f.klass = rank
    flows = [Flow("a", 3.0, 0.0, (0,)), Flow("b", 1.0, 0.0, (0,)), Flow("c", 2.0, 0.0, (0,))]
    fin, _ = run([1.0], flows, on_event=srpt)
    assert (fin["b"], fin["c"], fin["a"]) == pytest.approx((1.0, 3.0, 6.0))


def test_edf_on_one_link_matches_the_hand_schedule():
    deadline = {"a": 4.0, "b": 7.0, "c": 2.0, "d": 3.0}

    def edf(e):
        for rank, f in enumerate(sorted(e.active, key=lambda f: (deadline[f.fid], f.fid))):
            f.klass = rank
    # c (due 2) runs 0 to 1; d arrives at 1 (due 3) and runs 1 to 2; then a 2 to 3 and b 3 to 5
    flows = [Flow("a", 1.0, 0.0, (0,)), Flow("b", 2.0, 0.0, (0,)), Flow("c", 1.0, 0.0, (0,)),
             Flow("d", 1.0, 1.0, (0,))]
    fin, _ = run([1.0], flows, on_event=edf)
    assert (fin["c"], fin["d"], fin["a"], fin["b"]) == pytest.approx((1.0, 2.0, 3.0, 5.0))


def test_bytes_are_conserved_and_no_link_exceeds_capacity_on_a_random_mesh():
    caps, flows = random_mesh(1)
    _, e = run(caps, flows, engine_kw={"sample_s": 0.5})  # check=True asserts capacity at every allocation
    assert len(e.finished) == len(flows) and all(f.finish >= f.first_byte >= f.release for f in flows)
    carried = [sum(row[link] for row in e.carried.values()) for link in range(len(caps))]
    expected = [sum(f.size for f in flows if link in f.path) for link in range(len(caps))]
    assert carried == pytest.approx(expected, rel=1e-9)


def test_identical_inputs_give_identical_outputs():
    def once():
        caps, flows = random_mesh(7)
        _, e = run(caps, flows)
        return [(f.fid, f.finish) for f in e.finished]
    assert once() == once()


def test_flows_added_on_finish_run_after_their_release():
    chain = []

    def next_unit(f, e):  # each finished unit releases the next one 1 s later, three units in all
        chain.append(f.fid)
        if f.fid < 2:
            e.add(Flow(f.fid + 1, 10.0, e.now + 1.0, (0,)))
    fin, _ = run([10.0], [Flow(0, 10.0, 0.0, (0,))], on_finish=next_unit)
    assert chain == [0, 1, 2] and fin == pytest.approx({0: 1.0, 1: 3.0, 2: 5.0})


def test_a_flow_that_can_never_finish_is_reported():
    with pytest.raises(RuntimeError):
        run([0.0], [Flow("stuck", 1.0, 0.0, (0,))])
