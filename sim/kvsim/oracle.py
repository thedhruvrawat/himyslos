"""An upper bound on on-time requests for one shared line: the LP relaxation of the max-on-time schedule.

Setting: the requests' compute schedule is fixed (kvsim.compute.schedule). Request i releases its KV in `units`
equal steps (kvsim.compute.releases). Every request crosses one line of capacity `line_bps`; requests on prefill
instance s also share that instance's NIC cap `nic_bps` (None for no cap). Request i is on time if all its bits land
by D_i = deadline_i - decode_step.

Any fluid schedule, kvsim's included, is a feasible point of this LP with y_i = 1 for every on-time request. So
floor(LP optimum) bounds the on-time count of every scheme on this line.

LP on the intervals between consecutive breakpoints (all release times and all D_i):
- x[i, k] >= 0 is the bits of request i sent in interval k, defined only inside [first release_i, D_i].
- line:     sum_i x[i, k] <= line_bps * len_k
- NIC:      sum_{i on s} x[i, k] <= nic_bps * len_k
- release:  sum of x[i, k] over intervals ending by the j-th release of i <= (j - 1) * b_i / units, for j = 2..units
- on time:  sum_k x[i, k] >= y_i * b_i, with 0 <= y_i <= 1
- maximize sum_i y_i
Requests that compute alone misses (prefill end > D_i) cannot be on time and get no variables.
"""
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from kvsim.compute import releases


def _build(requests, line_bps, units, mode, decode_step, nic_bps, grid_s):
    """The constraint matrix and right-hand side of the max-on-time program (see on_time_bound), or None when no
    request is compute-feasible."""
    feas = []
    for r in requests:
        if r.prefill_end + decode_step - r.arrival > r.slo:  # kvsim's test (run.simulate) with the last bit at prefill
            continue
        due = math.nextafter(r.deadline - decode_step, math.inf)
        rel = releases(r, units, mode)
        if grid_s:
            rel = [math.floor(t / grid_s) * grid_s for t in rel]
            due = math.ceil(due / grid_s) * grid_s
        feas.append((r, rel, max(due, rel[-1])))
    if not feas:
        return None
    # normalize bits by the largest request: with raw bits (around 1e10) next to y in [0, 1], HiGHS returned
    # suboptimal "optimal" points (found by the bounding test); with normalized units the LP is well scaled
    scale = max(r.kv_bits for r, _, _ in feas) or 1.0
    line_bps = line_bps / scale
    nic_bps = None if nic_bps is None else nic_bps / scale
    cuts = sorted({t for _, rel, _ in feas for t in rel} | {due for _, _, due in feas})
    cuts = np.array(cuts)
    lengths = np.diff(cuts)
    col = 0
    var_of = []  # per request: (first interval index, list of variable columns)
    for _r, rel, due in feas:
        k0 = int(np.searchsorted(cuts, rel[0], side="left"))
        k1 = int(np.searchsorted(cuts, due, side="left"))  # intervals k0..k1-1 end by due
        cols = list(range(col, col + max(0, k1 - k0)))
        col += len(cols)
        var_of.append((k0, cols))
    n_x, n_y = col, len(feas)
    rows, cols_, vals, rhs = [], [], [], []
    row = 0
    # line capacity per interval, and NIC capacity per (instance, interval)
    per_interval = {}
    per_nic = {}
    for (r, _, _), (k0, cs) in zip(feas, var_of, strict=True):
        for j, c in enumerate(cs):
            per_interval.setdefault(k0 + j, []).append(c)
            if nic_bps is not None:
                per_nic.setdefault((r.instance, k0 + j), []).append(c)
    for k, cs in per_interval.items():
        rows += [row] * len(cs)
        cols_ += cs
        vals += [1.0] * len(cs)
        rhs.append(line_bps * lengths[k])
        row += 1
    for (_, k), cs in per_nic.items():
        rows += [row] * len(cs)
        cols_ += cs
        vals += [1.0] * len(cs)
        rhs.append(nic_bps * lengths[k])
        row += 1
    # release steps: bits sent in intervals ending by release j (j >= 1) are at most j units
    for (r, rel, _), (k0, cs) in zip(feas, var_of, strict=True):
        unit = r.kv_bits / scale / units
        for j in range(1, units):
            end = int(np.searchsorted(cuts, rel[j], side="left"))  # intervals k0..end-1 end by rel[j]
            prefix = cs[: max(0, end - k0)]
            if prefix:
                rows += [row] * len(prefix)
                cols_ += prefix
                vals += [1.0] * len(prefix)
                rhs.append(j * unit)
                row += 1
    # on time: y_i * b_i - sum_k x[i, k] <= 0
    for i, ((r, _, _), (_, cs)) in enumerate(zip(feas, var_of, strict=True)):
        rows += [row] * (len(cs) + 1)
        cols_ += cs + [n_x + i]
        vals += [-1.0] * len(cs) + [r.kv_bits / scale]
        rhs.append(0.0)
        row += 1
    a = coo_matrix((vals, (rows, cols_)), shape=(row, n_x + n_y)).tocsr()
    return a, np.array(rhs), n_x, n_y, len(feas)


def on_time_bound(requests, line_bps, units, mode="layerwise", decode_step=0.03, nic_bps=None, grid_s=None):
    """Returns (bound on the on-time count, LP optimum, number of compute-feasible requests).

    Compute feasibility uses kvsim's own on-time expression, so the two agree at float ties, and D_i is padded up by
    one float step. grid_s (optional) snaps releases down and deadlines up to multiples of grid_s: a fine schedule
    stays feasible, so the coarser LP is still a bound, and its size stays near (sum of budgets) / grid_s."""
    built = _build(requests, line_bps, units, mode, decode_step, nic_bps, grid_s)
    if built is None:
        return 0, 0.0, 0
    a, rhs, n_x, n_y, n_feas = built
    cost = np.concatenate([np.zeros(n_x), -np.ones(n_y)])
    bounds = [(0, None)] * n_x + [(0, 1)] * n_y
    res = linprog(cost, A_ub=a, b_ub=rhs, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    value = -res.fun
    return math.floor(value + 1e-6), value, n_feas


def on_time_optimum(requests, line_bps, units, mode="layerwise", decode_step=0.03, nic_bps=None, grid_s=None,
                    time_limit_s=600.0):
    """The exact max-on-time count: the same program with binary y (HYPOTHESES.md: MILP on 100 to 300 requests).

    Returns (best schedule found, proven upper bound, optimal?). With grid_s set, it is the optimum of the relaxed
    (gridded) program, still an upper bound on every fluid schedule. A solve stopped without a finite dual bound
    proves only the trivial bound, the compute-feasible requests (the rule of handoff_oracle; AUDIT_HANDOFF2 F7)."""
    built = _build(requests, line_bps, units, mode, decode_step, nic_bps, grid_s)
    if built is None:
        return 0, 0, True
    a, rhs, n_x, n_y, n_feas = built
    cost = np.concatenate([np.zeros(n_x), -np.ones(n_y)])
    res = milp(cost, integrality=np.concatenate([np.zeros(n_x), np.ones(n_y)]),
               bounds=Bounds(np.zeros(n_x + n_y), np.concatenate([np.full(n_x, np.inf), np.ones(n_y)])),
               constraints=LinearConstraint(a, -np.inf, rhs), options={"time_limit": time_limit_s})
    if res.x is None:
        raise RuntimeError(f"MILP found no solution: {res.message}")
    found = int(round(-res.fun))
    return found, _proven(res, found, n_feas), res.status == 0


def _proven(res, found, n_feas):
    """The MILP's proven upper bound on on-time requests: its dual bound when finite, else the trivial bound n_feas
    (an incumbent bounds nothing from above; docs/AUDIT_HANDOFF2.md F7). Never above n_feas, never below found."""
    dual = getattr(res, "mip_dual_bound", None)
    proven = math.floor(-dual + 1e-6) if dual is not None and math.isfinite(dual) else n_feas
    return max(found, min(proven, n_feas))
