"""Topologies: links with capacities, and the candidate paths between a prefill and a decode instance.

A Topology holds per-link capacities (bits per second), link names, optional capacity events (time, link,
capacity), and a function paths(src, dst) that returns the candidate paths (tuples of link indices) from prefill
instance src to decode instance dst. `fabric` marks the links that the lost-to-network counterfactual makes
infinite; NIC links are not fabric and keep their line rates.
"""
from dataclasses import dataclass, field, replace


@dataclass
class Topology:
    capacity: list
    names: list
    path_table: dict  # (src, dst) -> list of paths
    fabric: set = field(default_factory=set)
    capacity_events: list = field(default_factory=list)

    def paths(self, src, dst):
        return self.path_table[(src, dst)]

    def infinite_fabric(self, nic_too=False):
        """The counterfactual: fabric links (and NICs if nic_too) at infinite capacity, without capacity events."""
        inf = {i for i in range(len(self.capacity)) if i in self.fabric or nic_too}
        cap = [float("inf") if i in inf else c for i, c in enumerate(self.capacity)]
        events = [(t, link, c) for t, link, c in self.capacity_events if link not in inf]
        return replace(self, capacity=cap, capacity_events=events)


def single_link(capacity_bps, n_prefill=1, n_decode=1):
    """Every prefill to decode transfer crosses one shared link (no NIC caps)."""
    table = {(s, d): [(0,)] for s in range(n_prefill) for d in range(n_decode)}
    return Topology([float(capacity_bps)], ["link"], table, fabric={0})


def two_site(n_prefill, n_decode, wan_bps, nic_bps=float("inf"), capacity_events=()):
    """Prefill site to decode site over len(wan_bps) WAN paths; one NIC link per prefill and per decode instance.

    Links: prefill NICs 0..n_prefill-1, then WAN paths, then decode NICs. A path is (prefill NIC, WAN path p, decode
    NIC). capacity_events refer to WAN path numbers 0..P-1 and are mapped to link indices here.
    """
    wan = [float(c) for c in wan_bps]
    p0, d0 = n_prefill, n_prefill + len(wan)
    capacity = [float(nic_bps)] * n_prefill + wan + [float(nic_bps)] * n_decode
    names = ([f"pnic{i}" for i in range(n_prefill)] + [f"wan{p}" for p in range(len(wan))]
             + [f"dnic{j}" for j in range(n_decode)])
    table = {(s, d): [(s, p0 + p, d0 + d) for p in range(len(wan))] for s in range(n_prefill) for d in range(n_decode)}
    events = [(t, p0 + p, c) for t, p, c in capacity_events]
    return Topology(capacity, names, table, fabric=set(range(p0, d0)), capacity_events=events)


def pooled(topology):
    """The pooled-link bound of a two-site topology: all WAN paths merged into one link of their total capacity.

    Capacity events must be absent (a time-varying pool needs the per-path schedule summed; not built yet)."""
    if topology.capacity_events:
        raise ValueError("pooled() does not handle capacity events yet")
    wan = sorted(topology.fabric)
    keep = [i for i in range(len(topology.capacity)) if i not in topology.fabric]
    new_index = {old: k for k, old in enumerate(keep)}
    pool = len(keep)
    capacity = [topology.capacity[i] for i in keep] + [sum(topology.capacity[i] for i in wan)]
    names = [topology.names[i] for i in keep] + ["pool"]
    table = {}
    for key, paths in topology.path_table.items():
        first = paths[0]
        table[key] = [tuple(pool if link in topology.fabric else new_index[link] for link in first)]
    return Topology(capacity, names, table, fabric={pool})
