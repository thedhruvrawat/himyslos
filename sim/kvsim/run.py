"""Run requests through a topology under a scheme, and the lost-to-network counterfactual.

TTFT_i = max(prefill_end_i, arrival of the last KV bit of i) + decode_step - arrival_i, with one
decode_step per simulation (a model parameter, not a scheme's). A request meets its SLO when TTFT_i <= slo_i.

Lost to the network: meets the SLO when every fabric link is infinite (same arrivals, same compute schedule, NIC line
rates kept) and misses on the modeled network. Every scheme is judged against one reference counterfactual (EDF on
the infinite fabric; D31), so lost counts compare across schemes even when a NIC binds. The infinite-NIC variant is
lost_to_network(..., nic_too=True).

The destination (decode instance) is round robin by request id. Prefill instance i sends from the topology's
prefill NIC i mod (prefill NICs).

DESIGN_Q3V2 (docs/review/IMPL_Q3V2_2026-11-26.md): a request the scheme drops (true_drop) never lands; its record has
transfer_end and ttft NaN, met False and dropped True (the `dropped` field appears only for true_drop schemes, so
earlier records are unchanged). With full_backlog the scheme's walk receives R1's backlog: every request whose prefill
has started, that is neither finished nor dropped, with its unsent bits. alg1_p2d with arrivals_departures is invoked
at a request's first unit release and at its last unit's landing.
"""
import bisect
import math
from collections import defaultdict

from kvsim.compute import releases
from kvsim.engine import Engine, Flow
from kvsim.policies import OracleView, Scheme


def _ends(topology):
    srcs = {s for s, _ in topology.path_table}
    dsts = {d for _, d in topology.path_table}
    return max(srcs) + 1, max(dsts) + 1


def simulate(requests, topology, scheme, units=16, mode="layerwise", sample_s=None, check=False, decode_step=0.03):
    """Returns (records, engine). requests need prefill_start and prefill_end (kvsim.compute.schedule)."""
    n_src, n_dst = _ends(topology)
    if scheme.ordering in ("llf", "nuska", "mh", "edf_backlog", "alg1_p2d", "nuska_bl") and scheme.rate_bps is None:
        # the total finite fabric capacity (one pipe: the line; P paths: their pooled rate, as for split and pooled);
        # with an infinite fabric (the counterfactual), the largest finite link
        fabric = [topology.capacity[i] for i in topology.fabric if math.isfinite(topology.capacity[i])]
        finite = [c for c in topology.capacity if math.isfinite(c)]
        scheme.rate_bps = sum(fabric) if fabric else (max(finite) if finite else math.inf)
    by_id = {r.rid: r for r in requests}
    delivered = defaultdict(float)
    left_units = {}
    transfer_end = {}
    engine = Engine(topology.capacity, topology.capacity_events, sample_s=sample_s, check=check)
    view = OracleView(engine, topology)
    for r in requests:
        dst = r.rid % n_dst
        paths = topology.paths(r.instance % n_src, dst)
        times = releases(r, units, mode)
        size = r.kv_bits / units
        # split: each unit over every path in proportion to capacity. It equals the pooled link only while no NIC
        # binds (a NIC shares a unit's sub-flows equally, not by size); topology.pooled() is the bound
        if scheme.chooser == "split":
            caps = [min(topology.capacity[link] for link in p if link in topology.fabric) for p in paths]
            shares = ([c / sum(caps) for c in caps] if all(math.isfinite(c) for c in caps)
                      else [1 / len(paths)] * len(paths))  # infinite fabric (counterfactual): equal split
            for k, t in enumerate(times):
                for j, (p, share) in enumerate(zip(paths, shares, strict=True)):
                    engine.add(Flow((r.rid, k, j), size * share, t, path=p, owner=(r.rid, k)))
            left_units[r.rid] = units * len(paths)
        else:
            for k, t in enumerate(times):
                engine.add(Flow((r.rid, k), size, t, owner=(r.rid, k)))
            left_units[r.rid] = units
        r.extra["paths"] = paths

    def remaining_by_request():
        sent = defaultdict(float)
        for f in engine.active:
            sent[f.owner[0]] += f.size - f.remaining
        return {rid: by_id[rid].kv_bits - delivered[rid] - sent[rid] for rid in sent}

    def remaining_of_request(rid):
        """Bits of the request not yet carried: released or not, minus what has landed or is in flight."""
        sent = sum(f.size - f.remaining for f in engine.active if f.owner[0] == rid)
        return by_id[rid].kv_bits - delivered[rid] - sent

    by_start = sorted(requests, key=lambda r: (r.prefill_start, r.rid))  # R1: requests enter the backlog at start
    starts = [r.prefill_start for r in by_start]
    started, entered = [], [0]  # R1: started requests not yet finished or dropped; how many have entered

    def full_backlog(now):
        """R1 (DESIGN_Q3V2 s. 3): rid -> (request, unsent bits) for every started, unfinished, undropped request."""
        hi = bisect.bisect_right(starts, now)
        started.extend(by_start[entered[0]:hi])
        entered[0] = hi
        started[:] = [r for r in started if left_units[r.rid] > 0 and r.rid not in scheme.dropped]
        sent = defaultdict(float)
        for f in engine.active:
            sent[f.owner[0]] += f.size - f.remaining
        out = {}
        for r in started:
            bits = r.kv_bits - delivered[r.rid] - sent[r.rid]
            if bits > 0:
                out[r.rid] = (r, bits)
        return out

    arrived = set()  # alg1_p2d: requests whose first unit has been released

    def on_release(f, e):
        r = by_id[f.owner[0]]
        if scheme.ordering == "alg1_p2d" and r.rid not in arrived:  # an arrival at the pipe invokes Algorithm 1
            arrived.add(r.rid)
            scheme.invoke_due = True
        rem = remaining_of_request(r.rid) if scheme.ordering in ("srpt", "llf", "nuska", "nuska_bl") else None
        f.klass = scheme.class_at_release(f, r, rem, e)
        if f.path is None:
            f.path = scheme.choose(f, r, f.owner[1], r.extra["paths"], e, view)

    walks = ("srpt", "llf", "nuska", "mh", "edf_backlog", "alg1_p2d", "nuska_bl", "aed")  # aed: firm discards

    def on_event(e):
        if scheme.ordering in walks or scheme.scavenged:
            rem = remaining_by_request() if scheme.ordering in walks else {}
            extra = {"backlog": full_backlog(e.now)} if scheme.full_backlog else {}  # R1 only: older subclasses
            scheme.reclassify(e, lambda f: by_id[f.owner[0]], lambda f: rem.get(f.owner[0]), **extra)  # keep 3 args

    def on_finish(f, e):
        rid = f.owner[0]
        delivered[rid] += f.size
        left_units[rid] -= 1
        if left_units[rid] == 0:
            transfer_end[rid] = e.now
            scheme.forget(rid)
            if scheme.ordering == "alg1_p2d":  # a departure invokes Algorithm 1
                scheme.invoke_due = True

    engine.run(on_release=on_release, on_event=on_event, on_finish=on_finish)
    records = []
    for r in sorted(requests, key=lambda r: r.rid):
        end = transfer_end.get(r.rid, r.prefill_end if r.kv_bits == 0 else float("nan"))
        ttft = max(r.prefill_end, end) + decode_step - r.arrival
        dropped = r.rid in scheme.dropped
        if dropped:  # never landed; max(prefill_end, nan) would hide that
            end = ttft = float("nan")
        records.append({"rid": r.rid, "klass": r.klass, "tokens": r.tokens, "kv_bits": r.kv_bits,
                        "arrival": r.arrival, "deadline": r.deadline, "prefill_start": r.prefill_start,
                        "prefill_end": r.prefill_end, "transfer_end": end, "ttft": ttft,
                        "met": not dropped and ttft <= r.slo})
        if scheme.true_drop:
            records[-1]["dropped"] = dropped
    return records, engine


REFERENCE_CF = {"ordering": "edf", "chooser": "pin"}  # the one counterfactual every scheme is judged against (D31)


def lost_to_network(requests, topology, scheme_kw, nic_too=False, reference=REFERENCE_CF, **sim_kw):
    """Records with `met_cf` (the reference scheme on an infinite fabric, or fabric and NICs if nic_too) and
    `lost` = met_cf and not met."""
    records, engine = simulate(requests, topology, Scheme(**scheme_kw), **sim_kw)
    cf, _ = simulate(requests, topology.infinite_fabric(nic_too=nic_too), Scheme(**reference), **sim_kw)
    for rec, c in zip(records, cf, strict=True):
        rec["met_cf"] = c["met"]
        rec["lost"] = c["met"] and not rec["met"]
    return records, engine
