"""Requests, the prefill compute model, and KV release schedules.

A request arrives with a prompt of n tokens, an SLO class with a TTFT budget, and KV of kv_bits bits. A pool of
identical prefill instances serves requests one at a time each, first come first served, in the instance that
frees first. Prefill of n tokens takes T(n) = fixed + per_token * n + per_token2 * n**2 seconds (the roofline
shape: linear layers plus causal attention).

Units: KV leaves prefill as `units` equal writes per request.
- "layerwise": unit k of U is released at start + T * (k + 1) / U. Every layer processes every token, so layers
  finish evenly in time.
- "pull": every unit is released at prefill end (pull after prefill).

The schedule does not depend on the network (no KV buffer backpressure yet; see README), so a counterfactual run
sees exactly the same compute schedule.
"""
import heapq
import math
from dataclasses import dataclass, field


@dataclass
class Request:
    rid: int
    arrival: float  # s
    tokens: int
    klass: str  # SLO class name
    slo: float  # TTFT budget, s
    kv_bits: float
    instance: int = -1
    prefill_start: float = math.nan
    prefill_end: float = math.nan
    extra: dict = field(default_factory=dict)
    output: int = 0  # output tokens (kvsim.handoff); 0 when a model ignores decode

    @property
    def deadline(self):
        return self.arrival + self.slo


@dataclass(frozen=True)
class PrefillModel:
    """T(n) = fixed + per_token * n + per_token2 * n**2 seconds for one instance."""

    fixed: float = 0.0
    per_token: float = 0.0
    per_token2: float = 0.0

    def time(self, n):
        return self.fixed + self.per_token * n + self.per_token2 * n * n

    @classmethod
    def roofline(cls, active_params, attn_layers, qk_width, pv_width, peak_flops, gpus, mfu=0.5):
        """FLOPs for n tokens: 2 * active_params * n + attn_layers * (qk_width + pv_width) * n**2 (causal)."""
        rate = mfu * peak_flops * gpus
        return cls(0.0, 2 * active_params / rate, attn_layers * (qk_width + pv_width) / rate)


def schedule(requests, instances, model):
    """Assign each request (in arrival order) to the instance that frees first; set prefill start and end."""
    if instances < 1:
        raise ValueError("need at least one prefill instance")
    free = [(0.0, i) for i in range(instances)]  # (time the instance frees, instance)
    heapq.heapify(free)
    for r in sorted(requests, key=lambda r: (r.arrival, r.rid)):
        t_free, i = heapq.heappop(free)
        r.instance = i
        r.prefill_start = max(r.arrival, t_free)
        r.prefill_end = r.prefill_start + model.time(r.tokens)
        heapq.heappush(free, (r.prefill_end, i))
    return requests


def releases(request, units, mode="layerwise"):
    """Release times of a request's units under the given mode."""
    if units < 1:
        raise ValueError("need at least one unit per request")
    s, e = request.prefill_start, request.prefill_end
    if mode == "layerwise":  # the last unit leaves exactly at prefill end, never one float step after it
        return [min(s + (e - s) * (k + 1) / units, e) for k in range(units - 1)] + [e]
    if mode == "pull":
        return [e] * units
    raise ValueError(f"unknown release mode {mode}")
