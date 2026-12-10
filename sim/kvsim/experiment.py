"""Stage-A building blocks: compute sizing, lost-to-network share, and network-bound goodput by bisection.

Network-bound SLO goodput: the highest request rate, reached by time-compressing the trace, at which
lost-to-network requests stay at or below a target share (1%, or 0.1%). Prefill capacity is scaled at every load so
compute alone keeps attainment at or above `compute_target` (99.5%). The compute-only run has an infinite network
and infinite NICs. The sizing does not depend on the scheme, so every scheme sees the same compute at every load
(rule 9).

Lost-to-network uses kvsim.run.lost_to_network: infinite fabric, NIC line rates kept. All functions are
deterministic given their inputs.
"""
import math

from kvsim.compute import schedule
from kvsim.oracle import on_time_bound, on_time_optimum
from kvsim.policies import Scheme
from kvsim.run import REFERENCE_CF, lost_to_network, simulate


def feasible_alone(r, model, decode_step=0.03):
    """Whether a request meets its SLO with prefill alone on an idle instance from its arrival (D32)."""
    return model.time(r.tokens) + decode_step <= r.slo


def compute_only_attainment(requests, model, instances, decode_step=0.03):
    """Compute-only attainment over the requests that could meet alone on an idle instance (D32): a request no
    compute or network can save does not set the compute target. Infinite network and NICs."""
    schedule(requests, instances, model)
    pool = [r for r in requests if feasible_alone(r, model, decode_step)]
    met = sum(r.prefill_end + decode_step - r.arrival <= r.slo for r in pool)
    return met / len(pool) if pool else 1.0


def size_compute(requests, model, target=0.995, decode_step=0.03, max_instances=4096):
    """Smallest instance count whose compute-only attainment reaches target (FCFS on the first free instance, so
    attainment never falls as instances are added). Leaves the requests scheduled on that count."""
    hi = 1
    while compute_only_attainment(requests, model, hi, decode_step) < target:
        hi *= 2
        if hi > max_instances:
            raise ValueError(f"compute alone cannot reach {target} with {max_instances} instances")
    lo = hi // 2 if hi > 1 else 1
    while lo < hi:
        mid = (lo + hi) // 2
        if compute_only_attainment(requests, model, mid, decode_step) >= target:
            hi = mid
        else:
            lo = mid + 1
    compute_only_attainment(requests, model, hi, decode_step)  # leave the schedule of the chosen count
    return hi


def evaluate(make_requests, make_topology, model, scheme_kw, compress, units=16, mode="layerwise",
             compute_target=0.995, decode_step=0.03):
    """One load point: build requests at this compression, size compute, run the scheme and its counterfactual.

    make_requests(compress) -> list of Request; make_topology(instances) -> Topology. Returns a summary dict."""
    reqs = make_requests(compress)
    n = size_compute(reqs, model, compute_target, decode_step)
    topo = make_topology(n)
    records, _ = lost_to_network(reqs, topo, scheme_kw, units=units, mode=mode, decode_step=decode_step)
    lost = sum(r["lost"] for r in records)
    return {"compress": compress, "instances": n, "requests": len(records),
            "infeasible_alone": sum(not feasible_alone(r, model, decode_step) for r in reqs),
            "attainment": sum(r["met"] for r in records) / len(records),
            "attainment_cf": sum(r["met_cf"] for r in records) / len(records),
            "lost_share": lost / len(records), "records": records}


def evaluate_oracle(make_requests, make_topology, model, compress, line_bps, nic_bps=None, units=16,
                    mode="layerwise", compute_target=0.995, decode_step=0.03, grid_s=None, exact=False,
                    time_limit_s=600.0):
    """The oracle at one load point: the LP bound on on-time requests (kvsim.oracle) against the requests the
    reference counterfactual meets (EDF on an infinite fabric, NICs kept; D31). For several paths pass their total
    as line_bps (the pooled bound). grid_s coarsens the LP's time grid, which only relaxes it (still a bound)."""
    reqs = make_requests(compress)
    n = size_compute(reqs, model, compute_target, decode_step)
    topo = make_topology(n)
    if topo.capacity_events:
        raise ValueError("the oracle bound assumes constant capacity; capacity events need a time-varying LP")
    cf, _ = simulate(reqs, topo.infinite_fabric(), Scheme(**REFERENCE_CF), units=units, mode=mode,
                     decode_step=decode_step)
    met_cf = sum(r["met"] for r in cf)
    if exact:  # the MILP optimum (HYPOTHESES.md: solved exactly on 100 to 300 requests); its proven bound
        _, bound, optimal = on_time_optimum(reqs, line_bps, units, mode, decode_step, nic_bps, grid_s=grid_s,
                                            time_limit_s=time_limit_s)
        value = float(bound)
    else:  # the LP is solved to optimality or raises
        bound, value, _ = on_time_bound(reqs, line_bps, units, mode, decode_step, nic_bps, grid_s=grid_s)
        optimal = True
    return {"compress": compress, "instances": n, "requests": len(reqs),
            "infeasible_alone": sum(not feasible_alone(r, model, decode_step) for r in reqs),
            "attainment": bound / len(reqs),
            "attainment_cf": met_cf / len(reqs), "lp_value": value,
            "lost_share": max(0, met_cf - bound) / len(reqs), "optimal": optimal, "records": []}


def goodput(evaluate_at, lo=0.25, hi=64.0, target=0.01, steps=10, ratio=1.05, key="lost_share"):
    """Network-bound goodput: the load at which the lost share first exceeds target, searched upward.

    The lost share is not monotone in load (prefill instances come in whole steps; G2 stage-A audit), so a plain
    bisection can return a load above one that fails. This scans loads upward from lo on a geometric grid (factor
    `ratio`), stops at the first load whose lost share exceeds target, and bisects (`steps` times, on log load)
    between the last passing and that first failing load. It is conservative to the grid's resolution: a failing
    island narrower than one grid step can be missed. Returns (best, points): best is None when lo already fails
    and hi when no load up to hi fails. evaluate_at(compress) -> dict with lost_share (or `key`: DESIGN_Q3V2's
    token-weighted target reads lost_token_share)."""
    points, seen = [], {}

    def ok(c):
        if c not in seen:
            p = evaluate_at(c)
            points.append(p)
            seen[c] = p[key] <= target
        return seen[c]

    if not ok(lo):
        return None, points
    prev = lo
    while True:
        nxt = min(hi, prev * ratio)
        if not ok(nxt):
            break
        if nxt >= hi:
            return hi, points
        prev = nxt
    a, b = math.log(prev), math.log(nxt)
    for _ in range(steps):
        mid = (a + b) / 2
        if ok(math.exp(mid)):
            a = mid
        else:
            b = mid
    return math.exp(a), points
