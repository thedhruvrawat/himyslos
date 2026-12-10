"""The prefill-to-decode handoff: decode KV memory, reservation timing, parking and grant order (D39 to D41).

One event-driven model of the P/D pipeline on top of the fluid engine (kvsim.engine), which carries the KV
transfers over NIC links. TTFT_i = max(prefill end, last KV byte in decode HBM, decode admission) + decode_step,
from arrival (D40). Every result from this module is labeled simulation, and, while every policy knows
each request's true output length, also "oracle output lengths" (docs/AUDIT_HANDOFF.md F8).

Resources (HandoffModel)
- Prefill: n_prefill instances, strict FCFS in arrival order (or static priority by TTFT budget, then arrival, under
  prefill_order='priority': SGLang 81c9980's priority mode on a prefill server, managers/schedule_policy.py L229-L233
  and L534-L543) on the instance idle longest among those with room. A prefill holds its request's prompt KV
  (kv_bits / 8 bytes) in prefill HBM (prefill_kv_bytes per instance) from its start until the KV leaves: a finished
  transfer, or a finished copy to prefill host memory (host_kv_bytes per instance). No room stalls prefill;
  records carry the stall time.
- Decode: n_decode instances with decode_kv_bytes of KV memory and batch_cap batch slots each. A grant reserves
  prompt KV + decode_growth x output x kv_bytes_per_token until the decode ends, max(output, 1) x tpot_s after it
  starts. decode_growth = 1 reserves the peak (the screen's frozen setting); 0 reserves the prompt only, an
  optimistic engine that never preempts.
- Network: one NIC link per prefill and per decode instance (nic_bps), max-min shared by the engine.
- Host copies (device to host on a prefill instance, host to device on a decode instance) queue first come first
  served on that instance's PCIe link: bits / pcie_bps each, one at a time. Decode host memory is unlimited, which
  favors decode_host (a rival).
- handshake_s: the control-plane handover from a grant to the first byte (vLLM RFC #50913). It is paid by every
  reservation made after prefill ends; `jit` hides it only when the grant comes at least handshake_s before prefill
  ends (SGLang just_in_time, PR #48205: "Decode then behaves as under prefill_complete").

Policies (HandoffPolicy), each a setting of the same knobs:
- reserve: `arrival` (reserve before prefill, then push KV layer by layer into the reserved HBM; SGLang early),
  `prefill_end` (reserve after prefill, then the handshake and the transfer; SGLang prefill_complete, vLLM pull),
  `jit` (the reservation is requested handshake_s before prefill ends; the transfer starts at
  max(prefill end, grant + handshake_s)), or `decode_host` (KV is pushed during prefill into decode host DRAM with no
  grant; HBM is reserved when the request joins a batch, then copied host to device; Mooncake).
- park: where finished KV waits for its grant: `prefill_gpu`, or `prefill_host` (copied out when no grant is ready
  and host memory has room, which frees prefill HBM when the copy ends).
- bind: when the decode instance is chosen: `arrival`, `prefill_end` (the vLLM proxy), or `grant` (a global queue).
- chooser: `rr`, `least_reserved` (least reserved plus bound-but-ungranted bytes; a router that counts its own
  outstanding requests, F3) or `best_fit` (the most loaded instance where the request still fits now).
- order and scan: grant order `fcfs`, `edf`, `footprint` (smallest reserved bytes x estimated decode time first;
  exploratory, outside the frozen rival set: it tests whether the oracle's headroom comes from selecting short
  requests), or `priority` (static priority by TTFT budget, tighter first, FIFO within a budget; SGLang 81c9980's
  --enable-priority-scheduling with the tightest class at the highest priority: disaggregation/decode.py
  L1497-L1502 sorts the prealloc queue stably by priority. It alone also orders batch admission among loaded
  requests the same way, as SGLang re-sorts its decode waiting queue, decode.py L3974-L3977; HYPOTHESES.md 7.9);
  `stop` (the first request that does not fit stops the scan; shipped engines) or `skip`.
- prefill_order: the prefill queue's order, `fcfs` (arrival; every frozen preset) or `priority` (budget, then
  arrival; SGLang's priority mode on the prefill servers, HYPOTHESES.md 7.9).
- slot: when a batch slot is taken: at `decode_start` (default), or at `grant` (vLLM's default pull starts an async
  load only when a running slot is free, and holds it).
- inflight_cap: at most this many granted requests per decode instance between grant and decode start, loads in
  progress plus finished and waiting (vLLM PR #65319, --max-num-inflight-kv-loads); 0 is no cap.
- drop: `none`; `lease` (give up after lease_s waiting for a grant; a named variant, since vLLM renews the lease
  while decode holds the request); `late` (drop a waiting request once now + decode_step passes its deadline; before
  prefill, once now + its prefill time + decode_step does. The rule ignores the handshake and the KV transfer that a
  request waiting for a post-prefill grant still needs, so it drops later than it could; kept as frozen, since it
  favors no candidate: docs/AUDIT_HANDOFF2.md F5); `predict` (also drop when its earliest possible
  start, from lower bounds on the release times of current reservations, already misses); `reject` (reject at arrival
  when the predicted TTFT exceeds the budget: Mooncake's prediction-based early rejection, arXiv v5 section 7.4);
  `admission` (the engine twin of the deadline patch, proto/deadline/patches/0003, D93: drop only a request waiting
  for its grant, once now + decode_step passes its deadline, with no prefill-time term before prefill; never from
  the prefill queue or once loaded, since the patch acts only in SGLang's decode prealloc queue); `timeout` (a
  client-side TTFT timeout that aborts the request once now > deadline - timeout_offset_s (offset 0 by default; a
  tuned rival sets one offset per run, or one per class with timeout_offset_by_class), with no prefill or
  decode-step term; timeout_prefill_aware (D146) fires at deadline - T(n) - decode_step - offset instead, in the same
  states and whatever the state, using the same T(n) estimate as late; timeout_floor (D159) never lets that fire
  before arrival + the zero-load KV landing (a lower bound) + decode_step. timeout_reach='decode' drops only in the
  decode-side states: SGLang P/D, whose router does not cancel the prefill leg); `lookahead_static` (the 'late' test
  plus the KV landing at the unloaded line rate, no queue state: push before prefill now + max(T(n), b / C) +
  decode_step > deadline, a grant after prefill adds handshake_s + b / C, pull in the prefill queue
  now + T(n) + handshake_s + b / C + decode_step; the rival lookahead_net must beat); `lookahead_net` (the same with
  the transfers sharing the NICs, PI ruling 2026-11-26: the processor-sharing finish PS = (b + sum_j min(r_j, b)) / C,
  b the request's KV, C the NIC line rate, r_j the undelivered bytes of each transfer already moving or granted
  (ahead of it, for an early grant waiting for prefill), on its decode NIC and on its prefill NIC, the later of the
  two (the smallest over instances not chosen yet): push before prefill now + max(T(n), PS) + decode_step; waiting
  for a grant after prefill now + handshake_s + PS + decode_step; pull in the prefill queue now + max(T(n) +
  handshake_s + b / C, PS) + decode_step. PS is exact on one link under max-min sharing with no new arrivals and
  errs only toward keeping a request (docs/review/IMPL_SHED_2026-11-26.md). Re-checked when grants, queue joins,
  prefill starts or the grant epoch change, and at heap times. Information model (D139 M2): net_view_period_s > 0
  refreshes the view on a fixed grid, each refresh showing the state of the last event before it with each NIC's r_j
  times one mean-one lognormal factor (sigma net_view_noise, drawn from the seed and the refresh index), read
  net_view_delay_s late; with period 0, delay alone reads the r_j as they were that long ago and noise is refused;
  0, 0 and 0 are the exact view). Neither look-ahead models reserve='decode_host'.
  late_where ('all', 'pre_prefill': the prefill queue and the wait for an early grant only, 'post_prefill': the wait
  for a grant after prefill only, before the transfer) restricts late and both look-aheads. tn_error (D146, default
  1) multiplies the T(n) estimate that late, predict's late part, both look-aheads and the prefill-aware timeout read;
  the simulated prefill keeps the true T(n). Every drop rule is checked at events. A dropped or rejected request is
  a miss and releases what it holds.
- What each drop can abort. No rule aborts a running prefill, a handshake or transfer in flight (push units
  included), a host-to-device copy, or a decode; a request dropped during a prefill-host park copy (it is still
  waiting for its grant) releases its host memory at once. Before prefill (the prefill queue, or waiting for an
  early grant): late, predict (prefill queue only through its late part), lookahead_static, lookahead_net, timeout
  with reach 'all', admission (the early-grant wait only); reject at arrival only. After prefill, waiting for the
  grant: late, predict, lease, admission, timeout (either reach), both look-aheads. Loaded without a batch slot:
  late, predict and both look-aheads only when the batch is full and now + decode_step passes the deadline; timeout
  whatever the batch (the client has gone). So timeout and the look-aheads act in the same states and differ only
  in when they fire (and in the loaded case's batch test).
- predict: what release estimates know of output lengths: `true` (each request's own), `mean` (the run's mean
  output, a non-clairvoyant estimate; F8) or `window1` (out_mean, passed in: the mean output of tuning window 1, never
  the evaluated run's own; DESIGN_DEADLINE 4.4, D96).
- admit (point 1 of DESIGN_DEADLINE section 4, D96; bind='grant' only): a drop at arrival, on top of `drop`.
  `feasible` (F): predicted TTFT = prefill wait (running prefills' remaining time plus the queued requests ahead of this
  one in the prefill queue's own order, spread over the pool; D97.2) + T(n) + the transfer at NIC rate + the predicted
  grant wait + one decode step. `mooncake` (M): `_predicted_ttft` (the whole prefill backlog spread over the pool, T(n),
  the last unit's transfer, the earliest room, one decode step). `mooncake0` (M0): the prefill backlog spread over the
  pool plus T(n) only. Each rejects when its prediction exceeds the remaining budget + admit_theta. `queue_cap` (Q):
  rejects when the queued prefill tokens plus its own (without its own when not cap_own) exceed admit_cap x its budget /
  cap_budget_s. Every belief these rules hold about a reservation (its size, its release time, free decode memory) comes
  from prompt KV plus decode_growth x out_mean (predict='window1'), never from true outputs (D96 B1; the frozen model
  has no clip). The physics keeps true lengths. A rejected request is a miss. `wait` sets the prefill-wait term of F,
  M and M0: `pooled` (the remaining and queued prefill time spread over the pool, as written above and in the first
  screen) or `list` (list scheduling onto the earliest-free instance; D107, the F, M and M0 presets).
- guard (candidate B, D43): keep the last `guard` share of each decode instance's memory for tight requests (TTFT
  budget at most guard_tight_s), or for every request when guard_all (a lazy grant). A guarded request waits for room
  outside the guard until its slack (deadline - decode step - earliest landing if granted now) falls to urgency_s,
  then it may use the guard too, so no request waits past its latest start for the guard's sake. Grants only
  (reserve prefill_end or jit).
"""
import bisect
import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, replace

from kvsim.compute import PrefillModel
from kvsim.engine import Engine, Flow

RESERVE = ("arrival", "prefill_end", "jit", "decode_host")
PARK = ("prefill_gpu", "prefill_host")
BIND = ("arrival", "prefill_end", "grant")
CHOOSER = ("rr", "least_reserved", "best_fit")
ORDER = ("fcfs", "edf", "footprint", "priority")
SCAN = ("stop", "skip")
PREFILL_ORDER = ("fcfs", "priority")
DROP = ("none", "lease", "late", "predict", "reject", "admission", "timeout", "lookahead_static", "lookahead_net")
TIMEOUT_REACH = ("all", "decode")
LATE_WHERE = ("all", "pre_prefill", "post_prefill")
SHED = ("timeout", "lookahead_static", "lookahead_net")  # the drop modes of the shed screen (docs/IDEAS_2026-11-26.md)
LOOKAHEAD = ("late", "lookahead_static", "lookahead_net")  # the drops late_where restricts
PRE_PREFILL = ("queued_prefill", "waiting_grant_pre")  # late_where='pre_prefill'; 'post_prefill' is waiting_grant
SLOT = ("decode_start", "grant")
PREDICT = ("true", "mean", "window1")
ADMIT = ("none", "feasible", "mooncake", "mooncake0", "queue_cap")
WAIT = ("pooled", "list")
REL = 1e-12  # relative tolerance on memory comparisons
WAITING = ("waiting_grant", "waiting_grant_pre")


@dataclass(frozen=True)
class HandoffModel:
    n_prefill: int
    prefill: PrefillModel
    prefill_kv_bytes: float
    n_decode: int
    decode_kv_bytes: float
    batch_cap: float
    tpot_s: float
    kv_bytes_per_token: float
    nic_bps: float
    pcie_bps: float
    handshake_s: float = 0.0
    decode_step: float = 0.03
    units: int = 16
    decode_growth: float = 1.0
    host_kv_bytes: float = math.inf

    def __post_init__(self):
        if self.n_prefill < 1 or self.n_decode < 1 or self.units < 1:
            raise ValueError("need at least one prefill instance, one decode instance and one unit")
        for name in ("prefill_kv_bytes", "decode_kv_bytes", "batch_cap", "nic_bps", "pcie_bps", "kv_bytes_per_token",
                     "host_kv_bytes"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if not (self.tpot_s >= 0 and self.handshake_s >= 0 and self.decode_step >= 0):
            raise ValueError("tpot_s, handshake_s and decode_step must be non-negative")
        if not 0.0 <= self.decode_growth <= 1.0:
            raise ValueError("decode_growth must be in [0, 1]")


@dataclass(frozen=True)
class HandoffPolicy:
    reserve: str = "prefill_end"
    park: str = "prefill_gpu"
    bind: str = "arrival"
    chooser: str = "least_reserved"
    order: str = "fcfs"
    scan: str = "stop"
    drop: str = "none"
    lease_s: float = 30.0
    inflight_cap: int = 0
    slot: str = "decode_start"
    predict: str = "true"
    prefill_order: str = "fcfs"
    guard: float = 0.0
    guard_tight_s: float = 2.0
    guard_all: bool = False
    urgency_s: float = 0.5
    admit: str = "none"
    admit_theta: float = 0.0  # s; admit rejects when the prediction exceeds the remaining budget by more
    admit_cap: float = math.inf  # tokens, for the largest budget (queue_cap); inf is no cap; the runner passes it
    cap_budget_s: float = 0.0  # the largest TTFT budget of the classes (queue_cap); the runner passes it
    wait: str = "pooled"  # the prefill-wait term of the arrival predictors (D107): pooled or list scheduling
    cap_own: bool = True  # queue_cap counts the arriving request's own tokens ("would exceed it"; POINT1_CODE A7)
    out_mean: float = 0.0  # the mean output length of tuning window 1 (predict='window1'); the runner passes it
    timeout_reach: str = "all"  # drop='timeout': 'all' queues, or 'decode' (the decode-side queues only)
    timeout_offset_s: float = 0.0  # drop='timeout' fires once now > deadline - offset (one value per run, tuned)
    late_where: str = "all"  # late and the look-aheads: 'all', or only before prefill, or only after it (pre transfer)
    net_view_delay_s: float = 0.0  # lookahead_net reads Q as it was this many seconds ago (0: the exact view)
    net_view_noise: float = 0.0  # lookahead_net: sigma of multiplicative lognormal noise on Q per NIC (0: none)
    net_view_seed: int = 0  # the noise seed; the runner passes the jitter seed
    net_view_period_s: float = 0.0  # lookahead_net telemetry: the view refreshes on this grid (0: every check)
    timeout_offset_by_class: tuple = ()  # drop='timeout': ((class, seconds), ...) per-class offsets (D146); others
    # use timeout_offset_s; YAML lists of pairs become tuples
    timeout_prefill_aware: bool = False  # drop='timeout' fires at deadline - T(n) - decode_step - offset (D146)
    tn_error: float = 1.0  # the T(n) estimate's factor in late, both look-aheads and the prefill-aware timeout
    timeout_floor: bool = False  # timeout_prefill_aware: never before arrival + zero-load landing + step (D159)

    def __post_init__(self):
        for name, allowed in (("reserve", RESERVE), ("park", PARK), ("bind", BIND), ("chooser", CHOOSER),
                              ("order", ORDER), ("scan", SCAN), ("drop", DROP), ("slot", SLOT),
                              ("predict", PREDICT), ("prefill_order", PREFILL_ORDER), ("admit", ADMIT),
                              ("wait", WAIT), ("timeout_reach", TIMEOUT_REACH), ("late_where", LATE_WHERE)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.reserve in ("arrival", "decode_host") and self.bind != "arrival":
            raise ValueError(f"reserve={self.reserve} needs its decode instance at arrival (bind='arrival')")
        if self.reserve in ("arrival", "decode_host") and self.park != "prefill_gpu":
            raise ValueError(f"reserve={self.reserve} pushes KV during prefill, so nothing parks")
        if self.reserve == "jit" and self.bind == "prefill_end":
            raise ValueError("jit requests its grant before prefill ends, so it binds at arrival or at the grant")
        if self.drop in ("lookahead_static", "lookahead_net") and self.reserve == "decode_host":
            raise ValueError(f"drop={self.drop!r} estimates a NIC transfer into decode HBM; not decode_host")
        if self.late_where != "all" and self.drop not in LOOKAHEAD:
            raise ValueError(f"late_where acts on drop in {LOOKAHEAD}")
        if not (math.isfinite(self.timeout_offset_s) and self.net_view_delay_s >= 0 and self.net_view_noise >= 0
                and self.net_view_period_s >= 0):
            raise ValueError("timeout_offset_s must be finite; net_view_delay_s, _noise and _period_s non-negative")
        object.__setattr__(self, "timeout_offset_by_class",
                           tuple((str(k), float(v)) for k, v in self.timeout_offset_by_class))  # hashable
        if not all(math.isfinite(v) for _, v in self.timeout_offset_by_class) or not (
                self.tn_error > 0 and math.isfinite(self.tn_error)):
            raise ValueError("timeout_offset_by_class needs finite offsets and tn_error a positive factor")
        if (self.timeout_offset_by_class or self.timeout_prefill_aware) and self.drop != "timeout":
            raise ValueError("timeout_offset_by_class and timeout_prefill_aware act on drop='timeout'")
        if self.timeout_floor and not self.timeout_prefill_aware:
            raise ValueError("timeout_floor acts on the prefill-aware timeout (timeout_prefill_aware=True)")
        if self.net_view_noise and not self.net_view_period_s:  # D139 M2: no per-check redraw
            raise ValueError("net_view_noise needs net_view_period_s > 0 (one draw per NIC per refresh)")
        if self.drop == "reject" and self.bind != "arrival":
            raise ValueError("drop='reject' predicts at arrival, so it needs the instance bound then")
        if self.slot == "grant" and self.reserve not in ("prefill_end", "jit"):
            raise ValueError("slot='grant' models a pull (reserve prefill_end or jit)")
        if self.inflight_cap < 0 or not self.lease_s > 0:
            raise ValueError("inflight_cap must be >= 0 and lease_s positive")
        if not 0.0 <= self.guard < 1.0 or self.urgency_s < 0 or self.guard_tight_s < 0:
            raise ValueError("guard must be in [0, 1); urgency_s and guard_tight_s non-negative")
        if self.guard and self.reserve not in ("prefill_end", "jit"):
            raise ValueError("guard acts on grants after the request asks for memory (reserve prefill_end or jit)")
        if self.guard and self.scan == "stop":  # a guard-held loose request at the head would block tight ones
            raise ValueError("guard needs scan='skip' (docs/AUDIT_HANDOFF2.md F4)")
        if self.admit != "none" and self.bind != "grant":
            raise ValueError("admit acts at arrival with the decode instance chosen at the grant (bind='grant')")
        if self.admit in ("feasible", "mooncake", "mooncake0") and self.predict != "window1":
            raise ValueError(f"admit={self.admit} forms its beliefs from the window-1 mean (predict='window1')")


# Presets: shipped or planned designs (docs/lit/C17_handoff.md, code survey; docs/AUDIT_HANDOFF.md F3, F7) and the
# candidate. Routers: least_reserved counts bound-but-ungranted bytes (a router that tracks its outstanding
# requests); the *_rr variants route round robin, and the screen takes the best rival per replicate (D41).
_SGL_EARLY = HandoffPolicy(reserve="arrival")
_SGL_PC = HandoffPolicy(reserve="prefill_end")
_SGL_JIT = HandoffPolicy(reserve="jit")
_MOONCAKE = HandoffPolicy(reserve="decode_host", drop="reject")
_EDF_DROP = HandoffPolicy(reserve="jit", bind="grant", order="edf", scan="skip", drop="late")
_VLLM_PULL = HandoffPolicy(reserve="prefill_end", bind="prefill_end", chooser="rr", slot="grant")
_PRIO = dict(order="priority", prefill_order="priority")  # class priority on prefill and decode (HYPOTHESES.md 7.9)
POLICIES = {
    "sglang_early": _SGL_EARLY,
    "sglang_early_rr": replace(_SGL_EARLY, chooser="rr"),
    "sglang_prefill_complete": _SGL_PC,
    "sglang_prefill_complete_rr": replace(_SGL_PC, chooser="rr"),
    "sglang_jit": _SGL_JIT,
    "sglang_jit_rr": replace(_SGL_JIT, chooser="rr"),
    "vllm_pull": _VLLM_PULL,
    "vllm_pull_cap": HandoffPolicy(reserve="prefill_end", bind="prefill_end", chooser="rr", inflight_cap=4),
    "mooncake": _MOONCAKE,
    "mooncake_rr": replace(_MOONCAKE, chooser="rr"),
    "edf": HandoffPolicy(reserve="jit", bind="grant", order="edf", scan="skip"),
    "edf_drop": _EDF_DROP,
    "slack": HandoffPolicy(reserve="jit", park="prefill_host", bind="grant", chooser="best_fit", order="edf",
                           scan="skip", drop="predict"),
    # HYPOTHESES.md 7.9 rivals: SGLang's static priority by SLO budget on prefill and decode servers (P, primary) or
    # on decode servers only (Pd), and one-knob changes to sglang_jit (O, D)
    "sglang_early_prio": replace(_SGL_EARLY, order="priority", prefill_order="priority"),
    "sglang_prefill_complete_prio": replace(_SGL_PC, order="priority", prefill_order="priority"),
    "sglang_jit_prio": replace(_SGL_JIT, order="priority", prefill_order="priority"),
    "sglang_early_prio_decode": replace(_SGL_EARLY, order="priority"),
    "sglang_prefill_complete_prio_decode": replace(_SGL_PC, order="priority"),
    "sglang_jit_prio_decode": replace(_SGL_JIT, order="priority"),
    "sglang_jit_edf": replace(_SGL_JIT, order="edf"),
    "sglang_jit_drop": replace(_SGL_JIT, drop="late"),
    # D92, D93: twins of the engine's deadline patch (proto/deadline/patches/0003) on stock SGLang's reservation
    # points, early (the primary engine arm) and prefill_complete (secondary): EDF grant order, skip, drop='admission'
    "sglang_early_edf_drop": replace(_SGL_EARLY, order="edf", scan="skip", drop="admission"),
    "sglang_prefill_complete_edf_drop": replace(_SGL_PC, order="edf", scan="skip", drop="admission"),
    # point 1 (DESIGN_DEADLINE section 4, D96): edf_drop plus a drop at arrival. out_mean 1 and an open cap are
    # placeholders so every preset runs in the invariant suites; the screen runner (scripts/point1_screen.py) refuses a
    # job that does not pass theta and the window-1 mean, or Q's cap and largest budget.
    # D107: F, M and M0 predict the prefill wait by list scheduling (the first screen used the pooled wait)
    "edf_drop_F": replace(_EDF_DROP, admit="feasible", predict="window1", out_mean=1.0, wait="list"),
    "edf_drop_M": replace(_EDF_DROP, admit="mooncake", predict="window1", out_mean=1.0, wait="list"),
    "edf_drop_M0": replace(_EDF_DROP, admit="mooncake0", predict="window1", out_mean=1.0, wait="list"),
    "edf_drop_Q": replace(_EDF_DROP, admit="queue_cap", cap_budget_s=10.0),
    # exploratory (section 4.4): the edf_drop rules with the reservation at arrival, SGLang's default point
    "edf_drop_early": replace(_SGL_EARLY, order="edf", scan="skip", drop="late"),
    # candidate B (D43): EDF with dropping plus a guard for tight requests, or a lazy grant for every request
    "guard": HandoffPolicy(reserve="jit", bind="grant", order="edf", scan="skip", drop="late", guard=0.1),
    "lazy": HandoffPolicy(reserve="jit", bind="grant", order="edf", scan="skip", drop="late", guard=0.1,
                          guard_all=True),
}
# The shed screen (docs/IDEAS_2026-11-26.md idea A, D131 to D134): "shed before the KV bytes move" against
# configuration rivals on SGLang early (least_reserved, and *_rr) and vLLM pull (its round-robin proxy). Stock is
# sglang_early(_rr) and vllm_pull; class priority is sglang_early_prio(_rr) and vllm_pull_prio. Then priority plus a
# client TTFT timeout (reach all, or _dec: the decode-side queues only, as SGLang P/D's router does not cancel the
# prefill leg), plus the draft's A3 look-ahead (late), plus the network-aware look-ahead (lnet), and EDF skip + late.
# sglang_early_edf_late has the same knobs as edf_drop_early (kept under the screen's naming).
for _sfx, _ch in (("", "least_reserved"), ("_rr", "rr")):
    _E = replace(_SGL_EARLY, chooser=_ch)
    POLICIES.setdefault(f"sglang_early_prio{_sfx}", replace(_E, **_PRIO))  # least_reserved: the existing preset
    assert POLICIES[f"sglang_early_prio{_sfx}"] == replace(_E, **_PRIO)
    POLICIES.update({
        f"sglang_early_prio_timeout{_sfx}": replace(_E, **_PRIO, drop="timeout"),
        f"sglang_early_prio_timeout_dec{_sfx}": replace(_E, **_PRIO, drop="timeout", timeout_reach="decode"),
        f"sglang_early_prio_late{_sfx}": replace(_E, **_PRIO, drop="late"),
        f"sglang_early_prio_lnet{_sfx}": replace(_E, **_PRIO, drop="lookahead_net"),
        f"sglang_early_edf_late{_sfx}": replace(_E, order="edf", scan="skip", drop="late"),
        # the plan review's extra rivals and controls: priority with skip, Mooncake-style rejection at arrival on
        # early, and the static look-ahead (late + handshake + b / C at line rate) that lnet must beat
        f"sglang_early_prio_skip{_sfx}": replace(_E, **_PRIO, scan="skip"),
        f"sglang_early_reject{_sfx}": replace(_E, drop="reject"),
        f"sglang_early_prio_lstatic{_sfx}": replace(_E, **_PRIO, drop="lookahead_static"),
        f"sglang_early_prio_skip_late{_sfx}": replace(_E, **_PRIO, scan="skip", drop="late"),  # D139: ours + skip
        f"sglang_early_prio_ptimeout{_sfx}": replace(_E, **_PRIO, drop="timeout", timeout_prefill_aware=True),  # D146
    })
POLICIES.update({
    "vllm_pull_prio": replace(_VLLM_PULL, **_PRIO),
    "vllm_pull_prio_timeout": replace(_VLLM_PULL, **_PRIO, drop="timeout"),
    "vllm_pull_prio_late": replace(_VLLM_PULL, **_PRIO, drop="late"),
    "vllm_pull_prio_lnet": replace(_VLLM_PULL, **_PRIO, drop="lookahead_net"),
    "vllm_pull_prio_lstatic": replace(_VLLM_PULL, **_PRIO, drop="lookahead_static"),
    "vllm_pull_prio_skip": replace(_VLLM_PULL, **_PRIO, scan="skip"),  # D139: a rival
    "vllm_pull_prio_skip_late": replace(_VLLM_PULL, **_PRIO, scan="skip", drop="late"),  # D139: ours
    "vllm_pull_prio_ptimeout": replace(_VLLM_PULL, **_PRIO, drop="timeout", timeout_prefill_aware=True),  # D146
    "sglang_early_edf_drop_rr": replace(POLICIES["sglang_early_edf_drop"], chooser="rr"),
})
del _sfx, _ch, _E
# The reference for "lost to the handoff": unlimited decode memory and batch, KV pushed during prefill.
REFERENCE = HandoffPolicy(reserve="arrival")


def reference_policy(policy):
    """The reference for a policy: REFERENCE with the policy's own prefill order, so a policy that reorders prefill
    (prefill_order='priority', HYPOTHESES.md 7.9) is measured against its own compute schedule; every frozen preset
    keeps FCFS prefill and so REFERENCE itself (docs/AUDIT_USECASE_RIVALS.md F2)."""
    return REFERENCE if policy.prefill_order == REFERENCE.prefill_order else replace(
        REFERENCE, prefill_order=policy.prefill_order)


class _Req:
    __slots__ = ("r", "out", "out_est", "kv", "peak", "state", "p", "d", "bound", "qkey", "t_queue", "t_ps",
                 "t_pe_due", "t_pe", "t_grant", "t_xfer", "t_net", "t_load", "t_start", "t_end", "units_left",
                 "flows", "in_hbm", "host_held", "parked", "host_copy", "xfer", "granted", "slot_held", "counted",
                 "stall", "stall_since", "fate", "guard_at", "t_pq")

    def __init__(self, r, model, out_est):
        self.r = r
        self.out = int(getattr(r, "output", 0) or 0)
        self.out_est = out_est
        self.kv, self.peak = _sizes(r, model)
        self.state = "new"
        self.p = self.d = -1
        self.bound = False  # its reservation bytes count in d_bound
        self.qkey = None  # its key in a grant queue
        nan = math.nan
        self.t_queue = self.t_ps = self.t_pe_due = self.t_pe = self.t_grant = self.t_xfer = nan
        self.t_net = self.t_load = self.t_start = self.t_end = nan
        self.units_left = 0
        self.flows = []
        self.in_hbm = False  # holds prefill HBM
        self.host_held = False  # holds prefill host memory
        self.parked = False  # a copy to host freed prefill HBM
        self.host_copy = False  # a device-to-host copy was started
        self.xfer = False  # a granted transfer has started
        self.granted = False
        self.slot_held = False  # holds a batch slot (slot='grant', or decoding)
        self.counted = False  # counted in d_inflight
        self.stall = 0.0
        self.stall_since = nan
        self.fate = ""
        self.guard_at = nan  # when a guard timer is set to let this request into the guard
        self.t_pq = nan  # when it joined the prefill queue (the FIFO key under prefill_order='priority')


def _sizes(r, model):
    """(prompt KV bytes, reserved bytes) of a request under a model."""
    out = int(getattr(r, "output", 0) or 0)
    kv = r.kv_bits / 8.0  # includes a hybrid model's fixed state
    return kv, kv + model.decode_growth * out * model.kv_bytes_per_token


def feasible(r, model):
    """A request fits the model at all: prompt KV in one prefill instance, its reservation in one decode instance."""
    kv, peak = _sizes(r, model)
    return kv <= model.prefill_kv_bytes and peak <= model.decode_kv_bytes


def view_factors(seed, k, sigma, n_decode, n_prefill):
    """The telemetry noise of refresh k (D139 M2): one mean-one lognormal factor per decode NIC and per prefill NIC,
    exp(N(-sigma^2 / 2, sigma^2)), from (seed, k) alone."""
    rng = random.Random(f"{seed}:{k}")
    mu = -sigma * sigma / 2
    return ([rng.lognormvariate(mu, sigma) for _ in range(n_decode)],
            [rng.lognormvariate(mu, sigma) for _ in range(n_prefill)])


def _ps_table(bits):
    """(sorted bits, prefix sums) of the transfers sharing one NIC."""
    s = sorted(bits)
    prefix = [0.0]
    for x in s:
        prefix.append(prefix[-1] + x)
    return s, prefix


def _ps_bits(table, b):
    """b + sum_j min(r_j, b): the bits a NIC carries before a new transfer of b bits ends under processor sharing."""
    s, prefix = table
    k = bisect.bisect_left(s, b)
    return b + prefix[k] + b * (len(s) - k)


class Handoff:
    """Simulate requests (kvsim.compute.Request with an `output` length) under a model and a policy."""

    def __init__(self, requests, model, policy, check=False, sample_s=None):
        for r in requests:
            if not feasible(r, model):
                raise ValueError(f"request {r.rid} cannot fit the model (filter with handoff.feasible)")
        self.m, self.pol, self.check = model, policy, check
        if policy.predict == "window1" and not policy.out_mean > 0:
            raise ValueError("predict='window1' needs out_mean, the mean output of tuning window 1")
        if policy.admit == "queue_cap" and not (policy.admit_cap >= 0 and policy.cap_budget_s > 0):
            raise ValueError("admit='queue_cap' needs admit_cap >= 0 and cap_budget_s > 0")
        outs = [int(getattr(r, "output", 0) or 0) for r in requests]
        mean_out = sum(outs) / len(outs) if outs else 0.0
        if policy.predict == "window1":
            mean_out = policy.out_mean
        self.reqs = {r.rid: _Req(r, model, o if policy.predict == "true" else mean_out)
                     for r, o in zip(requests, outs, strict=True)}
        nP, nD = model.n_prefill, model.n_decode
        self.p_used = [0.0] * nP  # prefill HBM in use, bytes
        self.host_used = [0.0] * nP  # prefill host memory in use, bytes
        self.p_busy = [False] * nP
        self.p_end = [0.0] * nP
        self.p_idle_since = [0.0] * nP
        self.pcie_p = [0.0] * nP  # when each instance's PCIe link frees (copies queue FCFS)
        self.pcie_d = [0.0] * nD
        self.d_reserved = [0.0] * nD
        self.d_slots = [0] * nD  # batch slots held
        self.d_running = [0] * nD  # decoding now
        self.d_inflight = [0] * nD  # granted, not decoding yet (pull family; for inflight_cap)
        self.d_bound = [0.0] * nD  # reservation bytes of requests bound to d and not granted yet
        self.d_queue = [[] for _ in range(nD)]  # sorted grant-queue keys of requests bound before their grant
        self.g_queue = []  # sorted keys of the global grant queue (bind='grant')
        self.loaded = [[] for _ in range(nD)]  # sorted _load_key: granted, KV in HBM, waiting for a slot
        self._stall_rid = None  # the queued request whose prefill-stall clock runs (prefill_order='priority')
        self.p_queue = []  # sorted _p_key: (arrival, rid), or (budget, arrival, rid) under prefill_order='priority'
        self.pq_tokens = 0  # prompt tokens in p_queue (admit='queue_cap')
        self.pq_join = []  # pq_tokens just after each request joined the prefill queue (Q's tuning grid)
        self.pq_ahead = []  # pq_tokens just before each join: the tokens queued ahead (Q's grid when not cap_own)
        self.admit_log = []  # (rid, predicted TTFT from now, rejected) of each F, M or M0 arrival check
        self.ends = [[] for _ in range(nD)]  # heap of (decode end, rid) of running decodes
        self.d_pending = [set() for _ in range(nD)]  # granted, not decoding yet
        self.ended = set()
        self.events = []
        self._seq = 0
        self._rr = 0
        self._dirty = False
        self._epoch, self._scanned, self._predicted = 1, 0, 0  # grant-relevant state changes; last full scans
        self.late = []  # heap of (time after which the request misses even if started then, rid) for drops
        self._net_seq, self._net_checked = 0, None  # lookahead_net: grants and queue joins; the last full re-check
        self._net_hist = deque()  # lookahead_net with a delayed or noisy view: (key, time, dst, ahead, src)
        self._net_refresh = None  # lookahead_net telemetry view: (refresh index k, view)
        self._net_landed = 0  # KV landings so far (a landing empties a queue without a grant-epoch change)
        self.g_peaks = []  # sorted (reserved bytes, rid) of the global queue, for a quick no-fit test
        self.park_cands = []  # rids that may park
        self.max_d_reserved = [0.0] * nD
        self.max_p_used = [0.0] * nP
        self.engine = Engine([model.nic_bps] * (nP + nD), sample_s=sample_s, check=check)
        for q in sorted(self.reqs.values(), key=lambda q: (q.r.arrival, q.r.rid)):
            self._at(q.r.arrival, "arrive", q)

    # ---- event plumbing
    def _at(self, t, kind, q):
        heapq.heappush(self.events, (t, self._seq, kind, q.r.rid))
        self._seq += 1
        self.engine.wake(t)

    def run(self):
        self.engine.run(on_event=self._on_event, on_finish=self._on_finish, keep_alive=True)
        if self.events:
            raise RuntimeError(f"{len(self.events)} handoff events left after the engine stopped")
        stuck = [q.r.rid for q in self.reqs.values() if not q.fate]
        if stuck:
            raise RuntimeError(f"{len(stuck)} requests ended without a fate, first {stuck[:5]} (a leak; F5)")
        return self.records()

    def _on_event(self, engine):
        now = engine.now
        while self.events and self.events[0][0] <= now:
            _, _, kind, rid = heapq.heappop(self.events)
            getattr(self, "_ev_" + kind)(self.reqs[rid], now)
            self._dirty = True
        if self._dirty:  # decisions change only when a handoff event or a flow completion changed state (F2)
            self._dirty = False
            while self._progress(now):
                pass
            if self.check:
                self._invariants()

    def _on_finish(self, flow, engine):
        q = self.reqs[flow.owner[0]]
        q.units_left -= 1
        self._dirty = True
        if q.units_left == 0:
            self._kv_landed(q, engine.now)

    # ---- events
    def _ev_arrive(self, q, now):
        if self.pol.bind == "arrival":
            self._bind(q, self._choose(q, range(self.m.n_decode)))
        if self.pol.drop == "reject" and self._predicted_ttft(q, now) > q.r.slo:
            self._drop(q, "rejected")
            return
        if self.pol.admit != "none" and self._admit_rejects(q, now):
            self._drop(q, "rejected")
            return
        if self.pol.reserve == "arrival":
            self._enqueue_grant(q, now)  # SGLang early: prefill waits for the reservation
        else:
            self._to_prefill_queue(q, now)

    def _ev_jit_request(self, q, now):
        if q.qkey is None and not q.fate and not q.granted:
            self._enqueue_grant(q, now)

    def _ev_prefill_end(self, q, now):
        self.p_busy[q.p] = False
        self.p_idle_since[q.p] = now
        q.t_pe = now
        pol = self.pol
        if pol.reserve in ("arrival", "decode_host"):
            q.state = "pushing"  # the last unit lands the KV
            return
        if q.granted:  # jit, granted while prefilling: the handshake runs from the grant
            self._schedule_transfer(q, max(now, q.t_grant + self.m.handshake_s), now)
            return
        q.state = "waiting_grant"
        if q.qkey is None:  # prefill_end, or jit when its request time tied with this event
            if pol.bind == "prefill_end":
                self._bind(q, self._choose(q, range(self.m.n_decode)))
            self._enqueue_grant(q, now)
        else:  # a jit request queued while prefilling: now it can park and be judged
            self._epoch += 1
            self._shed_push(q)  # the shed modes key it again now it waits (late does not: an entry popped while
            # it was prefilling is gone; docs/review/IMPL_SHED_2026-11-26.md)
            if pol.park == "prefill_host":
                self.park_cands.append(q.r.rid)

    def _ev_parked(self, q, now):
        if q.fate or not q.host_held:
            return
        if q.in_hbm and not q.xfer:  # the copy frees prefill HBM; a later transfer reads from host memory
            self._free_prefill(q)
            q.parked = True

    def _ev_xfer_start(self, q, now):
        if not q.fate:
            self._start_transfer(q, now)

    def _ev_h2d_done(self, q, now):
        q.t_load = now
        self._to_loaded(q)

    def _ev_decode_end(self, q, now):
        d = q.d
        self.d_running[d] -= 1
        self.d_slots[d] -= 1
        q.slot_held = False
        self.ended.add(q.r.rid)
        self._release(d, q.peak)
        q.t_end = now
        q.state = "done"

    def _ev_guard(self, q, now):
        self._epoch += 1  # its slack reached urgency_s: the guard no longer holds it back

    def _ev_lease(self, q, now):
        if q.state == "waiting_grant" and not q.fate:
            self._drop(q, "dropped")

    # ---- actions
    def _progress(self, now):
        changed = self._drops(now)
        changed |= self._grants(now)
        changed |= self._parks(now)  # after the grants, so a request granted at this instant never parks
        changed |= self._decode_starts(now)
        changed |= self._prefill_starts(now)
        return changed

    def _bind(self, q, d):
        q.d = d
        if not q.bound and not q.granted:
            self.d_bound[d] += q.peak
            q.bound = True

    def _unbind(self, q):
        if q.bound:
            self.d_bound[q.d] = max(0.0, self.d_bound[q.d] - q.peak)
            q.bound = False

    def _to_prefill_queue(self, q, now):
        q.state = "queued_prefill"
        q.t_pq = now
        bisect.insort(self.p_queue, self._p_key(q))
        self.pq_ahead.append(self.pq_tokens)
        self.pq_tokens += q.r.tokens
        self.pq_join.append(self.pq_tokens)
        if self.pol.drop in ("late", "predict"):
            t = q.r.deadline - self.m.decode_step - self._tn(q)
            heapq.heappush(self.late, (t, q.r.rid))
        self._net_seq += 1
        self._shed_push(q)

    def _p_key(self, q):
        """Prefill queue order: arrival (FCFS, every frozen preset), or static priority by budget, then the time the
        request joined the queue (prefill_order='priority'): SGLang's wait_queue_entry_time is set when a request
        leaves the bootstrap queue (disaggregation/prefill.py L578, L591), which under reserve='arrival' (SGLang
        early) is after the decode reservation, the grant here; otherwise it is the arrival."""
        if self.pol.prefill_order == "priority":
            return (q.r.slo, q.t_pq, q.r.rid)
        return (q.r.arrival, q.r.rid)

    def _key(self, q):
        if self.pol.order == "edf":
            return (q.r.deadline, q.r.rid)
        if self.pol.order == "footprint":
            return (q.peak * max(q.out_est, 1) * self.m.tpot_s, q.r.deadline, q.r.rid)
        if self.pol.order == "priority":  # static priority by budget, FIFO within it (SGLang's stable sort)
            return (q.r.slo, q.t_queue, q.r.rid)
        return (q.t_queue, q.r.rid)

    def _load_key(self, q):
        """Batch-admission order among loaded requests: landing order, or priority then landing (order='priority')."""
        if self.pol.order == "priority":
            return (q.r.slo, q.t_load, q.r.rid)
        return (q.t_load, q.r.rid)

    def _queue_of(self, q):
        return self.g_queue if self.pol.bind == "grant" else self.d_queue[q.d]

    def _enqueue_grant(self, q, now):
        q.t_queue = now
        pre = self.pol.reserve == "arrival"
        if pre:
            q.state = "waiting_grant_pre"
        elif q.state != "prefilling":
            q.state = "waiting_grant"
        q.qkey = self._key(q)
        bisect.insort(self._queue_of(q), q.qkey)
        if self.pol.bind == "grant":
            bisect.insort(self.g_peaks, (q.peak, q.r.rid))
        self._epoch += 1
        if self.pol.drop in ("late", "predict"):
            ahead = self._tn(q) if pre else 0.0
            heapq.heappush(self.late, (q.r.deadline - self.m.decode_step - ahead, q.r.rid))
        elif self.pol.drop == "admission":
            heapq.heappush(self.late, (q.r.deadline - self.m.decode_step, q.r.rid))
        self._shed_push(q)
        if self.pol.park == "prefill_host" and q.state == "waiting_grant":
            self.park_cands.append(q.r.rid)
        if self.pol.drop == "lease" and not pre:
            self._at(now + self.pol.lease_s, "lease", q)

    def _dequeue(self, q):
        if q.qkey is not None:
            queue = self._queue_of(q)
            i = bisect.bisect_left(queue, q.qkey)
            if i < len(queue) and queue[i] == q.qkey:
                queue.pop(i)
            q.qkey = None
            if self.pol.bind == "grant":
                j = bisect.bisect_left(self.g_peaks, (q.peak, q.r.rid))
                if j < len(self.g_peaks) and self.g_peaks[j] == (q.peak, q.r.rid):
                    self.g_peaks.pop(j)

    def _slack(self, q, now):
        """Deadline minus the decode step minus the earliest KV landing if granted now."""
        m = self.m
        if q.state == "prefilling":  # jit, still prefilling: the transfer waits for prefill end and the handshake
            land = max(q.t_pe_due, now + m.handshake_s) + q.kv * 8 / m.nic_bps
        else:
            land = now + m.handshake_s + q.kv * 8 / m.nic_bps
        return q.r.deadline - m.decode_step - land

    def _guarded(self, d, q, now):
        """True when only the guard keeps request q off instance d now; sets a timer for when it may pass."""
        pol = self.pol
        if not pol.guard or not (pol.guard_all or q.r.slo > pol.guard_tight_s):
            return False
        if self.d_reserved[d] + q.peak <= (1.0 - pol.guard) * self.m.decode_kv_bytes * (1 + REL):
            return False
        m = self.m  # the absolute time its slack reaches urgency_s once prefill is over (the same for every call)
        t = q.r.deadline - m.decode_step - pol.urgency_s - m.handshake_s - q.kv * 8 / m.nic_bps
        tol = 1e-9 * max(1.0, abs(now))
        if now >= t - tol or self._slack(q, now) <= pol.urgency_s + tol:
            return False  # its latest start for the guard's sake has come: the guard lets it in
        if q.guard_at != t:  # one timer per request
            q.guard_at = t
            self._at(t, "guard", q)
        return True

    def _fits(self, d, q, now=None):
        if self.d_reserved[d] + q.peak > self.m.decode_kv_bytes * (1 + REL):
            return False
        if now is not None and self._guarded(d, q, now):
            return False
        if self.pol.slot == "grant" and self.d_slots[d] >= self.m.batch_cap:
            return False
        if self.pol.inflight_cap and self.pol.reserve in ("prefill_end", "jit"):
            return self.d_inflight[d] < self.pol.inflight_cap
        return True

    def _grants(self, now):
        if self._epoch == self._scanned:  # nothing that could enable a grant changed since the last full scan
            return False
        changed = False
        m = self.m
        if self.pol.bind == "grant":
            room = max((m.decode_kv_bytes - self.d_reserved[d] for d in range(m.n_decode)
                        if (self.pol.slot != "grant" or self.d_slots[d] < m.batch_cap)
                        and not (self.pol.inflight_cap and self.d_inflight[d] >= self.pol.inflight_cap)),
                       default=-1.0)
            if not self.g_peaks or self.g_peaks[0][0] > room * (1 + REL):
                self._scanned = self._epoch
                return False  # not even the smallest waiting request fits anywhere
            for key in list(self.g_queue):
                q = self.reqs[key[-1]]
                if q.peak > room * (1 + REL):
                    if self.pol.scan == "stop":
                        break
                    continue
                cands = [d for d in range(m.n_decode) if self._fits(d, q, now)]
                if not cands:
                    if self.pol.scan == "stop":
                        break
                    continue
                q.d = self._choose(q, cands)
                self._dequeue(q)
                self._grant(q, now)
                changed = True
                room = max((m.decode_kv_bytes - self.d_reserved[d] for d in range(m.n_decode)), default=-1.0)
        else:
            for d in range(m.n_decode):
                for key in list(self.d_queue[d]):
                    q = self.reqs[key[-1]]
                    if self._fits(d, q, now):
                        self._dequeue(q)
                        self._grant(q, now)
                        changed = True
                    elif self.pol.scan == "stop":
                        break
        self._scanned = self._epoch
        return changed

    def _grant(self, q, now):
        d = q.d
        assert d >= 0, f"request {q.r.rid} granted before binding"
        self._unbind(q)
        self.d_reserved[d] += q.peak
        self.max_d_reserved[d] = max(self.max_d_reserved[d], self.d_reserved[d])
        q.t_grant, q.granted = now, True
        self._net_seq += 1
        self.d_pending[d].add(q.r.rid)
        reserve = self.pol.reserve
        if reserve in ("prefill_end", "jit"):
            self.d_inflight[d] += 1
            q.counted = True
            if self.pol.slot == "grant":
                self.d_slots[d] += 1
                q.slot_held = True
        if reserve == "arrival":
            self._to_prefill_queue(q, now)
        elif reserve == "decode_host":
            q.state = "h2d"
            start = max(now, self.pcie_d[d])
            self.pcie_d[d] = start + q.kv * 8 / self.m.pcie_bps
            self._at(self.pcie_d[d], "h2d_done", q)
        elif q.state == "prefilling":  # jit grant before prefill ends: the transfer waits for prefill end
            q.state = "granted"
        else:  # after prefill: the handshake, then the transfer (F1)
            self._schedule_transfer(q, now + self.m.handshake_s, now)

    def _schedule_transfer(self, q, start, now):
        q.t_xfer = start
        if start > now:
            q.state = "handshake"
            self._at(start, "xfer_start", q)
        else:
            self._start_transfer(q, now)

    def _start_transfer(self, q, now):
        assert q.d >= 0 and q.p >= 0, f"request {q.r.rid} transfers before binding"
        q.xfer, q.state, q.t_xfer = True, "transferring", now
        q.units_left = 1
        f = Flow((q.r.rid, "x"), q.kv * 8, now, path=(q.p, self.m.n_prefill + q.d), owner=(q.r.rid,))
        q.flows = [f]
        self.engine.add(f)

    def _kv_landed(self, q, now):
        q.t_net = now
        self._net_landed += 1
        self._free_prefill(q)
        self._free_host(q)
        q.flows = []
        if self.pol.reserve == "decode_host":  # in decode host DRAM: now it asks for HBM
            self._enqueue_grant(q, now)
            return
        q.t_load = now
        self._to_loaded(q)

    def _to_loaded(self, q):
        q.state = "loaded"
        bisect.insort(self.loaded[q.d], self._load_key(q))
        if self.pol.drop in ("late", "predict"):
            heapq.heappush(self.late, (q.r.deadline - self.m.decode_step, q.r.rid))
        self._shed_push(q)

    def _decode_starts(self, now):
        changed = False
        for d in range(self.m.n_decode):
            if not self.loaded[d]:
                continue
            keep = []
            for i, entry in enumerate(self.loaded[d]):
                rid = entry[-1]
                q = self.reqs[rid]
                if not q.slot_held and self.d_slots[d] >= self.m.batch_cap:
                    if self.pol.slot != "grant":  # slots go in _load_key order: the rest waits too
                        keep += self.loaded[d][i:]
                        break
                    keep.append(entry)
                    continue
                if not q.slot_held:
                    self.d_slots[d] += 1
                    q.slot_held = True
                self.d_running[d] += 1
                if q.counted:
                    self.d_inflight[d] -= 1
                    q.counted = False
                    self._epoch += 1
                self.d_pending[d].discard(rid)
                q.t_start, q.state = now, "decoding"
                end = now + max(q.out, 1) * self.m.tpot_s
                heapq.heappush(self.ends[d], (end, rid))
                self._at(end, "decode_end", q)
                q.fate = "served"
                changed = True
            self.loaded[d] = keep
        return changed

    def _parks(self, now):
        if self.pol.park != "prefill_host" or not self.park_cands:
            return False
        changed, keep = False, []
        for rid in self.park_cands:
            q = self.reqs[rid]
            if q.state != "waiting_grant" or not q.in_hbm or q.host_copy:
                continue  # granted, dropped or already copying: no longer a candidate
            if self.host_used[q.p] + q.kv > self.m.host_kv_bytes * (1 + REL):
                keep.append(rid)  # no host room yet: the KV stays on the prefill GPU and retries later
                continue
            q.host_copy = q.host_held = True
            self.host_used[q.p] += q.kv
            start = max(now, self.pcie_p[q.p])
            self.pcie_p[q.p] = start + q.kv * 8 / self.m.pcie_bps
            self._at(self.pcie_p[q.p], "parked", q)
            changed = True
        self.park_cands = keep
        return changed

    def _prefill_starts(self, now):
        changed = False
        while self.p_queue:
            q = self.reqs[self.p_queue[0][-1]]
            if self.pol.prefill_order == "priority" and self._stall_rid not in (None, q.r.rid):
                o = self.reqs[self._stall_rid]  # a tighter request displaced the stalled head: its clock stops
                if not math.isnan(o.stall_since):
                    o.stall += now - o.stall_since
                    o.stall_since = math.nan
                self._stall_rid = None
            idle = [p for p in range(self.m.n_prefill) if not self.p_busy[p]]
            room = [p for p in idle if self.p_used[p] + q.kv <= self.m.prefill_kv_bytes * (1 + REL)]
            if not room:
                if idle and math.isnan(q.stall_since):
                    q.stall_since = now  # an idle instance exists but has no HBM room: prefill stalls
                    self._stall_rid = q.r.rid
                elif not idle and not math.isnan(q.stall_since):
                    q.stall += now - q.stall_since
                    q.stall_since = math.nan
                break
            if not math.isnan(q.stall_since):
                q.stall += now - q.stall_since
                q.stall_since = math.nan
            p = min(room, key=lambda k: (self.p_idle_since[k], k))
            self.p_queue.pop(0)
            self.pq_tokens -= q.r.tokens
            self._start_prefill(q, p, now)
            changed = True
        return changed

    def _start_prefill(self, q, p, now):
        m = self.m
        q.p, q.t_ps = p, now
        self._net_seq += 1
        self.p_busy[p] = True
        self.p_used[p] += q.kv
        self.max_p_used[p] = max(self.max_p_used[p], self.p_used[p])
        q.in_hbm = True
        q.state = "prefilling"
        dur = m.prefill.time(q.r.tokens)
        end = now + dur
        self.p_end[p] = q.t_pe_due = end
        if self.pol.reserve == "jit":  # pushed before prefill_end so that a tie still requests first
            self._at(max(now, end - m.handshake_s), "jit_request", q)
        self._at(end, "prefill_end", q)
        if self.pol.reserve in ("arrival", "decode_host"):  # push layer by layer during prefill
            q.units_left = m.units
            dst = m.n_prefill + q.d
            q.flows = []
            for k in range(m.units):
                t = min(now + dur * (k + 1) / m.units, end) if k < m.units - 1 else end
                f = Flow((q.r.rid, k), q.kv * 8 / m.units, t, path=(p, dst), owner=(q.r.rid, k))
                q.flows.append(f)
                self.engine.add(f)

    def _free_prefill(self, q):
        if q.in_hbm:
            self.p_used[q.p] = max(0.0, self.p_used[q.p] - q.kv)
            q.in_hbm = False

    def _free_host(self, q):
        if q.host_held:
            self.host_used[q.p] = max(0.0, self.host_used[q.p] - q.kv)
            q.host_held = False

    def _release(self, d, nbytes):
        self._epoch += 1
        self.d_reserved[d] -= nbytes
        if self.d_reserved[d] < 1e-6 * max(nbytes, 1.0):
            self.d_reserved[d] = 0.0

    # ---- drops and predictions
    def _drops(self, now):
        if self.pol.drop not in ("late", "predict", "admission") + SHED:
            return False
        changed = False
        step = self.m.decode_step
        net = None  # lookahead_net: the NIC queues, computed once per call (again after a granted request drops)
        while self.late and self.late[0][0] < now:  # requests that miss even if started now
            _, rid = heapq.heappop(self.late)
            q = self.reqs[rid]
            if q.fate:
                continue
            if self.pol.drop in SHED:
                if self.pol.drop == "lookahead_net" and net is None and q.state in ("queued_prefill",) + WAITING:
                    net = self._net_view(now)[0]
                late = self._shed_late(q, now, net)
                if late and q.granted:
                    net = None  # its bytes leave the decode NIC's queue: read the view again
            elif self.pol.drop == "admission":  # the engine twin: only while waiting for the grant, no prefill term
                late = q.state in WAITING and now + step > q.r.deadline
            elif q.state == "queued_prefill":
                late = now + self._tn(q) + step > q.r.deadline
            elif q.state in WAITING:
                ahead = self._tn(q) if q.state == "waiting_grant_pre" else 0.0
                late = now + ahead + step > q.r.deadline
            elif q.state == "loaded" and not q.slot_held:
                late = now + step > q.r.deadline and self.d_slots[q.d] >= self.m.batch_cap
            else:
                late = False  # it moved on (prefilling, in flight, decoding)
            if late and self.pol.late_where != "all" and not self._where_ok(q.state):
                late = False
            if late:
                self._drop(q, "dropped")
                changed = True
        if self.pol.drop == "predict" and self._epoch != self._predicted:
            profiles = {}
            queues = [self.g_queue] if self.pol.bind == "grant" else self.d_queue
            for queue in queues:
                for key in list(queue):
                    q = self.reqs[key[-1]]
                    if q.state == "waiting_grant" and self._earliest_start(q, now, profiles) + step > q.r.deadline:
                        self._drop(q, "dropped")
                        changed = True
            self._predicted = self._epoch
        view_id = None
        if self.pol.drop == "lookahead_net" and self._net_inexact():  # record history at every call; the view moves
            net, view_id = self._net_view(now)
        if self.pol.drop == "lookahead_net" and (self._epoch, self._net_seq, view_id) != self._net_checked:
            # Q rises with grants and changes with joins and prefill starts: re-check every waiting request
            queues = [self.g_queue] if self.pol.bind == "grant" else self.d_queue
            for key in list(self.p_queue) + [k for queue in queues for k in queue]:
                q = self.reqs[key[-1]]
                if q.fate:
                    continue
                if net is None:
                    net, view_id = self._net_view(now)
                if self._shed_late(q, now, net):
                    if q.granted:
                        net = None  # its bytes leave the decode NIC's queue: read the view again
                    self._drop(q, "dropped")
                    changed = True
            self._net_checked = (self._epoch, self._net_seq, view_id)
        return changed

    def _shed_push(self, q):
        """Heap entry for the shed modes, at the time after which the request misses whatever the load: timeout at
        its deadline (strict: popped once now > deadline); lookahead_net at deadline - decode_step - its zero-load
        landing term (_net_term on an idle NIC), so the heap never pops an entry before the rule could fire."""
        drop = self.pol.drop
        if drop == "timeout":
            if q.state != "queued_prefill" or self.pol.timeout_reach == "all":
                heapq.heappush(self.late, (self._timeout_at(q), q.r.rid))
        elif drop in ("lookahead_static", "lookahead_net"):  # Q = 0 at the key; for static the key is exact
            term = 0.0 if q.state == "loaded" else self._net_term(q, q.kv * 8 / self.m.nic_bps)
            heapq.heappush(self.late, (q.r.deadline - self.m.decode_step - term, q.r.rid))

    def _shed_late(self, q, now, net):
        """True when a shed mode drops q now. timeout: a client-side TTFT timeout, once now > deadline (no prefill
        or decode-step term), in the prefill queue (reach 'all' only), waiting for a grant (before or after prefill)
        or loaded without a batch slot whether or not the batch is full (the client has gone); never a running
        prefill, a transfer in flight or a decode; timeout_offset_s moves the deadline earlier. lookahead_net: the
        'late' states and the 'late' test for a loaded request; before it, now + _net_term (prefill and the predicted
        KV landing from the transfers sharing its NICs, _net_ps) + one decode step > deadline. lookahead_static: the
        same with no other transfers (b / C at the line rate, no queue state). late_where restricts both look-aheads.
        Checked at events only (heap times and re-checks), as every drop rule."""
        state, dl = q.state, q.r.deadline
        if self.pol.drop == "timeout":
            if not now > self._timeout_at(q):
                return False
            if state == "queued_prefill":
                return self.pol.timeout_reach == "all"
            return state in WAITING or (state == "loaded" and not q.slot_held)
        if self.pol.late_where != "all" and not self._where_ok(state):
            return False
        if state == "loaded":
            return not q.slot_held and now + self.m.decode_step > dl and self.d_slots[q.d] >= self.m.batch_cap
        if state != "queued_prefill" and state not in WAITING:
            return False  # it moved on (prefilling, in flight, decoding)
        ps = q.kv * 8 / self.m.nic_bps if self.pol.drop == "lookahead_static" else self._net_ps(q, net)
        return now + self._net_term(q, ps) + self.m.decode_step > dl

    def _tn(self, q):
        """The rules' T(n) estimate: the prefill model's time for the prompt times tn_error (D146; 1.0 is exact). Read
        by late (and predict's late part), both look-aheads and the prefill-aware timeout; the simulated prefill
        always takes the true time."""
        return self.m.prefill.time(q.r.tokens) * self.pol.tn_error

    def _timeout_at(self, q):
        """When drop='timeout' fires for q (once now is past it): deadline - its offset (its class's entry in
        timeout_offset_by_class, else timeout_offset_s), and, when timeout_prefill_aware, also - T(n) - decode_step,
        whatever the request's state (state-blind, D146); timeout_floor raises it to at least arrival + _floor_land +
        decode_step, a lower bound on the first token's time with no queueing (D159). The heap key is this same
        time."""
        pol = self.pol
        off = dict(pol.timeout_offset_by_class).get(q.r.klass, pol.timeout_offset_s)
        t = q.r.deadline - off
        if pol.timeout_prefill_aware:
            t -= self._tn(q) + self.m.decode_step
            if pol.timeout_floor:
                t = max(t, q.r.arrival + self._floor_land(q) + self.m.decode_step)
        return t

    def _floor_land(self, q):
        """Seconds from arrival until q's KV can be in decode HBM with no queueing, a true lower bound (D159): the
        zero-load term of lookahead_static (_net_term on an idle NIC, as at arrival) and, for push, also _land_lb's
        bound for an early reservation, prefill end + the last unit at the line rate, which _net_term's push term
        leaves out. T(n) is _tn (tn_error applies)."""
        xfer = q.kv * 8 / self.m.nic_bps
        land = self._net_term(q, xfer, before_prefill=True)
        if self.pol.reserve == "arrival":
            land = max(land, self._tn(q) + xfer / self.m.units)
        return land

    def _where_ok(self, state):
        """late_where: 'pre_prefill' sheds only before prefill (the prefill queue, or waiting for an early grant);
        'post_prefill' only after prefill and before the transfer (waiting for the grant). Neither sheds a loaded
        request; 'all' sheds wherever the rule does."""
        if self.pol.late_where == "pre_prefill":
            return state in PRE_PREFILL
        if self.pol.late_where == "post_prefill":
            return state == "waiting_grant"
        return True

    def _net_inexact(self):
        pol = self.pol
        return bool(pol.net_view_delay_s or pol.net_view_noise or pol.net_view_period_s)

    def _net_view(self, now):
        """(view, view id) for lookahead_net. The exact view (delay, noise and period 0): _net_state() now, id None.
        Otherwise the true transfer state is recorded at every check whose time or state differs from the last (the
        state at that event; flows drain linearly in between, so this is the last event's state).
        - period 0 (delay only, no noise): the view is the newest record at or before now - net_view_delay_s, its id
          the (grant epoch, _net_seq) of that record, so delay 0 reproduces the exact view.
        - period p > 0 (telemetry, D139 M2): refresh k = floor((now - delay) / p) shows the newest record at or before
          k p, each NIC's r_j times one mean-one lognormal factor (mu = -sigma^2 / 2) drawn from (net_view_seed, k)
          alone, so the draw never depends on how many checks a run makes; the view is constant over a refresh and
          its id is k. Before the first refresh (k < 0) or the first record the queues read empty."""
        if not self._net_inexact():
            return self._net_state(), None
        pol, m = self.pol, self.m
        key = (now, self._epoch, self._net_seq, self._net_landed)
        hist = self._net_hist
        if not hist or hist[-1][0] != key:
            hist.append((key, now, self._net_raw()))
        empty = ([[] for _ in range(m.n_decode)], {}, [([], [0.0])] * m.n_decode, [([], [0.0])] * m.n_prefill)
        if not pol.net_view_period_s:
            cut = now - pol.net_view_delay_s
            while len(hist) >= 2 and hist[1][1] <= cut:
                hist.popleft()
            if hist[0][1] <= cut:
                return self._net_build(hist[0][2]), hist[0][0][1:3]
            return empty, (-1, -1)
        k = math.floor((now - pol.net_view_delay_s) / pol.net_view_period_s)
        if self._net_refresh is not None and self._net_refresh[0] == k:
            return self._net_refresh[1], ("refresh", k)
        t_k = k * pol.net_view_period_s
        while len(hist) >= 2 and hist[1][1] <= t_k:
            hist.popleft()
        if k < 0 or hist[0][1] > t_k:
            view = empty
        else:
            fd = fs = None
            if pol.net_view_noise:
                fd, fs = view_factors(pol.net_view_seed, k, pol.net_view_noise, m.n_decode, m.n_prefill)
            view = self._net_build(hist[0][2], fd, fs)
        self._net_refresh = (k, view)
        return view, ("refresh", k)

    def _net_term(self, q, ps, before_prefill=False):
        """Seconds from now until q's KV is in decode HBM, given ps, the seconds its own transfer would take if it
        started now (_net_ps; b / C on an idle NIC). Push (reserve='arrival', before prefill): max(T(n), ps). After
        prefill, waiting for its grant: handshake + ps. Pull still in the prefill queue: max(T(n) + handshake + b / C,
        ps), optimistic on purpose (the transfers sharing the NIC drain while it prefills); the handshake is hidden
        under jit (its grant is requested before prefill ends). before_prefill: the term as at arrival, whatever the
        state (the floored timeout, D159)."""
        m = self.m
        if q.state == "waiting_grant" and not before_prefill:
            return m.handshake_s + ps
        t_pre = self._tn(q)
        if self.pol.reserve == "arrival":
            return max(t_pre, ps)
        hs = 0.0 if self.pol.reserve == "jit" else m.handshake_s
        return max(t_pre + hs + q.kv * 8 / m.nic_bps, ps)

    def _net_state(self, fd=None, fs=None):
        """The exact view now: _net_build(_net_raw())."""
        return self._net_build(self._net_raw(), fd, fs)

    def _net_build(self, raw, fd=None, fs=None):
        """A view from raw transfer state, each NIC's r_j times its noise factor (fd per decode, fs per prefill; None is
        exact). Returns (grant order per decode as [(rid, r_j)], {rid: (decode, index)}, a sorted table per decode NIC,
        a sorted table per prefill NIC); a table is (sorted r_j, prefix sums)."""
        order_raw, src_raw = raw
        order = [[(rid, r * (fd[d] if fd else 1.0)) for rid, r in o] for d, o in enumerate(order_raw)]
        src = [[r * (fs[p] if fs else 1.0) for r in b] for p, b in enumerate(src_raw)]
        pos = {rid: (d, i) for d, o in enumerate(order) for i, (rid, _) in enumerate(o)}
        return order, pos, [_ps_table([r for _, r in o]) for o in order], [_ps_table(b) for b in src]

    def _net_raw(self):
        """The transfers that share each NIC: every granted request whose KV has not landed, with r_j its flows'
        remaining bits, or all its KV when no flow exists yet (handshake, a jit grant before prefill ends, an early
        grant before prefill). Returns ([(rid, r_j)] per decode by (grant time, rid), [r_j] per prefill).
        O(granted x units)."""
        m = self.m
        order, src_bits = [], [[] for _ in range(m.n_prefill)]
        for d in range(m.n_decode):
            items = []
            for rid in self.d_pending[d]:
                g = self.reqs[rid]
                if not math.isnan(g.t_net):
                    continue  # landed
                left = sum(f.remaining for f in g.flows) if g.flows else g.kv * 8
                items.append((g.t_grant, rid, left, g.p))
            items.sort()
            for _, _, left, p in items:
                if p >= 0:
                    src_bits[p].append(left)
            order.append([(rid, left) for _, rid, left, _ in items])
        return order, src_bits

    def _net_ps(self, q, net):
        """Seconds q's transfer takes if it starts now, under processor sharing: (b + sum_j min(r_j, b)) / C on each
        NIC it crosses, over the transfers sharing that NIC; the later of its decode's and its prefill's finish. Exact
        on one link under max-min sharing with no new arrivals; new arrivals and rates capped elsewhere make the real
        finish later. A heuristic for early grants (D139): a request not granted yet counts every granted transfer on
        its decode NIC at its full remaining bytes, including grants whose prefill has not started and may run after
        its own (priority order), so it can over-estimate and drop a request that would meet
        (test_lookahead_net_early_grant_behind_in_prefill_order). An early grant waiting for prefill shares its decode
        NIC with the grants before it only; an instance not chosen yet takes the smallest."""
        order, pos, dst, src = net
        b = q.kv * 8
        rid = q.r.rid
        if rid in pos:
            d, i = pos[rid]
            wd = b + sum(min(r, b) for _, r in order[d][:i])
        elif q.d >= 0:
            wd = _ps_bits(dst[q.d], b)
        else:
            wd = min(_ps_bits(t, b) for t in dst)
        ws = _ps_bits(src[q.p], b) if q.p >= 0 else min(_ps_bits(t, b) for t in src)
        return max(wd, ws) / self.m.nic_bps

    def _drop(self, q, fate):
        """Release everything a request holds, from any state before decoding (F5), and mark it."""
        rid = q.r.rid
        if q.state == "queued_prefill":
            key = self._p_key(q)
            i = bisect.bisect_left(self.p_queue, key)
            if i < len(self.p_queue) and self.p_queue[i] == key:
                self.p_queue.pop(i)
                self.pq_tokens -= q.r.tokens
        self._dequeue(q)
        self._unbind(q)
        if q.state == "loaded" and q.d >= 0:
            key = self._load_key(q)
            i = bisect.bisect_left(self.loaded[q.d], key)
            if i < len(self.loaded[q.d]) and self.loaded[q.d][i] == key:
                self.loaded[q.d].pop(i)
        if q.granted and q.d >= 0:
            self._release(q.d, q.peak)
            self.d_pending[q.d].discard(rid)
            if q.counted:
                self.d_inflight[q.d] -= 1
                q.counted = False
            if q.slot_held:
                self.d_slots[q.d] -= 1
                q.slot_held = False
        self._free_prefill(q)
        self._free_host(q)
        q.fate, q.state = fate, fate
        self._epoch += 1

    def _land_lb(self, q, now):
        """A lower bound on when a granted request's KV is in decode HBM (F9)."""
        m = self.m
        if q.state == "loaded":
            return now
        if q.state == "h2d":
            return self.pcie_d[q.d]  # its copy is queued; it ends no earlier than the queue's end
        if q.state == "transferring":
            return now + sum(f.remaining for f in q.flows) / m.nic_bps
        if q.state == "handshake":
            return q.t_xfer + q.kv * 8 / m.nic_bps
        if q.state == "granted":  # jit, granted while prefilling
            return max(q.t_pe_due, q.t_grant + m.handshake_s) + q.kv * 8 / m.nic_bps
        if q.state in ("queued_prefill", "prefilling", "pushing"):  # early reservation: prefill, then the last unit
            t_pe = q.t_pe_due if q.state != "queued_prefill" else now + m.prefill.time(q.r.tokens)
            return max(now, t_pe) + q.kv * 8 / m.units / m.nic_bps
        return now

    def _profile(self, d, now):
        """(free bytes now, release times, cumulative bytes released by each) on instance d, from lower bounds."""
        heap = self.ends[d]
        while heap and heap[0][1] in self.ended:
            heapq.heappop(heap)  # lazy deletion: only decodes whose end event ran have released (F10)
        tpot = self.m.tpot_s
        rel = []
        for end, rid in heap:
            if rid in self.ended:
                continue
            g = self.reqs[rid]
            if self.pol.predict == "mean":  # a running decode ends after its start plus the mean output, not before now
                end = max(now, g.t_start + max(g.out_est, 1) * tpot)
            rel.append((end, g.peak))
        for rid in self.d_pending[d]:
            g = self.reqs[rid]
            rel.append((max(self._land_lb(g, now), now) + max(g.out_est, 1) * tpot, g.peak))
        rel.sort()
        times, cum, acc = [], [], 0.0
        for end, b in rel:
            acc += b
            times.append(end)
            cum.append(acc)
        return self.m.decode_kv_bytes - self.d_reserved[d], times, cum

    def _free_at(self, d, t, need, profiles=None):
        """Earliest time >= t at which instance d has `need` bytes free; a lower bound when other waiting requests
        are ignored, so a prediction from it errs toward keeping a request."""
        now = self.engine.now
        if profiles is None:
            profiles = {}
        if d not in profiles:
            profiles[d] = self._profile(d, now)
        free, times, cum = profiles[d]
        if free >= need * (1 - REL):
            return t
        k = bisect.bisect_left(cum, need * (1 - REL) - free)
        return max(t, times[k]) if k < len(times) else math.inf

    def _earliest_start(self, q, now, profiles=None):
        cands = range(self.m.n_decode) if self.pol.bind == "grant" else [q.d]
        t = min(self._free_at(d, now, q.peak, profiles) for d in cands)
        return t + self.m.handshake_s + q.kv * 8 / self.m.nic_bps  # every grant after prefill pays the handshake

    def _predicted_ttft(self, q, now):
        """Prediction-based early rejection at arrival: the prefill backlog spread over the pool, this prefill, the
        last unit's transfer, the earliest room on the bound instance, the host-to-device copy behind the PCIe
        queue, and one decode step. Same information as every policy has."""
        m = self.m
        t_kv = now + self._prefill_wait(now) + m.prefill.time(q.r.tokens) + q.kv * 8 / m.units / m.nic_bps
        if self.pol.predict == "window1":  # beliefs only (D96 B1): believed size and room, any instance under a grant
            cands = range(m.n_decode) if self.pol.bind == "grant" else [q.d]
            profiles = {}
            t_mem = min(self._belief_free_at(d, t_kv, self._belief_peak(q), profiles, now) for d in cands)
        else:
            t_mem = self._free_at(q.d, t_kv, q.peak)
        if self.pol.reserve == "decode_host":
            t_mem = max(t_mem, self.pcie_d[q.d]) + q.kv * 8 / m.pcie_bps
        return t_mem + m.decode_step - q.r.arrival

    def _backlog(self, now):
        """Prefill seconds ahead of a new arrival: running prefills' remaining time plus every queued prefill."""
        m = self.m
        backlog = sum(max(0.0, self.p_end[p] - now) for p in range(m.n_prefill) if self.p_busy[p])
        backlog += sum(m.prefill.time(self.reqs[rid].r.tokens) for *_, rid in self.p_queue)
        return backlog

    def _prefill_wait(self, now, keys=None):
        """The predicted prefill wait of a new arrival behind the queued requests `keys` (default: all, in service
        order). pooled: running prefills' remaining time plus the queued prefill times, divided by the pool size.
        list (D107): each instance's free time (0 if idle, else its prefill end - now); each queued request in
        service order goes to the earliest-free instance; the wait is the earliest free time after that."""
        m = self.m
        keys = self.p_queue if keys is None else keys
        if self.pol.wait == "pooled":
            if keys is self.p_queue:
                return self._backlog(now) / m.n_prefill
            ahead = sum(max(0.0, self.p_end[p] - now) for p in range(m.n_prefill) if self.p_busy[p])
            ahead += sum(m.prefill.time(self.reqs[k[-1]].r.tokens) for k in keys)
            return ahead / m.n_prefill
        free = [max(0.0, self.p_end[p] - now) if self.p_busy[p] else 0.0 for p in range(m.n_prefill)]
        heapq.heapify(free)
        for k in keys:
            heapq.heapreplace(free, free[0] + m.prefill.time(self.reqs[k[-1]].r.tokens))
        return free[0]

    # ---- point 1: admission at arrival (admit; DESIGN_DEADLINE 4.4 and D96). Beliefs only: no true output.
    def _belief_peak(self, q):
        """The reservation a request is believed to need: prompt KV plus decode_growth x the window-1 mean."""
        return q.kv + self.m.decode_growth * self.pol.out_mean * self.m.kv_bytes_per_token

    def _belief_profile(self, d, now):
        """(believed free bytes now, release times, cumulative believed bytes) on instance d: every reservation held
        there (running decodes and granted requests not decoding yet) at its believed size, released the believed
        decode time (window-1 mean x tpot) after its start, or after a lower bound on its landing."""
        tpot = self.m.tpot_s
        dur = max(self.pol.out_mean, 1) * tpot
        heap = self.ends[d]
        while heap and heap[0][1] in self.ended:
            heapq.heappop(heap)  # lazy deletion, as _profile: the heap holds no state beyond it
        rel = [(max(now, self.reqs[rid].t_start + dur), self._belief_peak(self.reqs[rid]))
               for _, rid in self.ends[d] if rid not in self.ended]
        rel += [(max(self._land_lb(self.reqs[rid], now), now) + dur, self._belief_peak(self.reqs[rid]))
                for rid in self.d_pending[d]]
        rel.sort()
        times, cum, acc = [], [], 0.0
        for end, b in rel:
            acc += b
            times.append(end)
            cum.append(acc)
        return self.m.decode_kv_bytes - acc, times, cum

    def _belief_free_at(self, d, t, need, profiles, now):
        """Earliest time >= t at which instance d is believed to have `need` bytes free (other waiting requests
        ignored, as _free_at)."""
        if d not in profiles:
            profiles[d] = self._belief_profile(d, now)
        free, times, cum = profiles[d]
        if free >= need * (1 - REL):
            return t
        k = bisect.bisect_left(cum, need * (1 - REL) - free)
        return max(t, times[k]) if k < len(times) else math.inf

    def _feasible_ttft(self, q, now):
        """F's predicted TTFT from now: prefill wait (`_prefill_wait` over the queued requests ahead of q in the
        prefill queue's own order, D97.2: every queued request under FCFS, the tighter or earlier ones under
        prefill_order='priority') + T(n) + the transfer at NIC rate + the predicted grant
        wait from believed releases + one decode step."""
        m = self.m
        # q's key if it joined now (_p_key; t_pq would be now)
        mine = (q.r.slo, now, q.r.rid) if self.pol.prefill_order == "priority" else (q.r.arrival, q.r.rid)
        wait = self._prefill_wait(now, [k for k in self.p_queue if k < mine])
        t_prefill = m.prefill.time(q.r.tokens)
        t_pe = now + wait + t_prefill
        profiles, need = {}, self._belief_peak(q)
        t_free = min(self._belief_free_at(d, t_pe, need, profiles, now) for d in range(m.n_decode))
        return wait + t_prefill + q.kv * 8 / m.nic_bps + (t_free - t_pe) + m.decode_step

    def _admit_rejects(self, q, now):
        pol = self.pol
        if pol.admit == "queue_cap":  # per class: cap x budget / the largest budget (D96 M3)
            own = q.r.tokens if pol.cap_own else 0
            return self.pq_tokens + own > pol.admit_cap * q.r.slo / pol.cap_budget_s
        if pol.admit == "feasible":
            pred = self._feasible_ttft(q, now)
        elif pol.admit == "mooncake":
            pred = self._predicted_ttft(q, now) - (now - q.r.arrival)
        else:  # mooncake0: the literal Mooncake predictor, prefill queue plus prefill time
            pred = self._prefill_wait(now) + self.m.prefill.time(q.r.tokens)
        rejected = pred > q.r.deadline - now + pol.admit_theta
        self.admit_log.append((q.r.rid, pred, rejected))  # D99.1: prediction against the realized TTFT
        return rejected

    def _choose(self, q, cands):
        cands = list(cands)
        if self.pol.chooser == "rr":
            d = cands[self._rr % len(cands)]
            self._rr += 1
            return d
        load = {d: self.d_reserved[d] + self.d_bound[d] for d in cands}
        if self.pol.chooser == "least_reserved":
            return min(cands, key=lambda d: (load[d], d))
        fit = [d for d in cands if self.m.decode_kv_bytes - load[d] >= q.peak * (1 - REL)]
        return max(fit, key=lambda d: (load[d], -d)) if fit else min(cands, key=lambda d: (load[d], d))

    # ---- checks and output
    def _invariants(self):
        m = self.m
        for d in range(m.n_decode):
            assert self.d_reserved[d] <= m.decode_kv_bytes * (1 + 1e-9) + 1e-3, f"decode {d} memory over capacity"
            assert self.d_slots[d] <= m.batch_cap, f"decode {d} over its batch cap"
            assert 0 <= self.d_running[d] <= self.d_slots[d], f"decode {d} running count"
            assert self.d_inflight[d] >= 0, f"decode {d} negative in-flight count"
            if self.pol.inflight_cap:
                assert self.d_inflight[d] <= self.pol.inflight_cap, f"decode {d} over its in-flight cap"
        for p in range(m.n_prefill):
            assert self.p_used[p] <= m.prefill_kv_bytes * (1 + 1e-9) + 1e-3, f"prefill {p} HBM over capacity"
            assert self.host_used[p] <= m.host_kv_bytes * (1 + 1e-9) + 1e-3, f"prefill {p} host over capacity"
        assert self.pq_tokens == sum(self.reqs[k[-1]].r.tokens for k in self.p_queue), "queued prefill tokens"

    def records(self):
        out = []
        step = self.m.decode_step
        for q in sorted(self.reqs.values(), key=lambda q: q.r.rid):
            r = q.r
            served = q.fate == "served"
            ttft = q.t_start + step - r.arrival if served else math.inf
            out.append({"rid": r.rid, "klass": r.klass, "tokens": r.tokens, "output": q.out, "bytes": q.kv,
                        "reserved_bytes": q.peak, "arrival": r.arrival, "deadline": r.deadline,
                        "prefill_start": q.t_ps, "prefill_end": q.t_pe, "grant": q.t_grant,
                        "transfer_start": q.t_xfer, "kv_landed": q.t_net, "kv_in_hbm": q.t_load,
                        "decode_start": q.t_start, "decode_end": q.t_end, "prefill_stall": q.stall,
                        "parked": q.parked, "decode": q.d, "fate": q.fate, "ttft": ttft,
                        "met": served and ttft <= r.slo, "lost": None})
        return out


def simulate(requests, model, policy, check=False, sample_s=None):
    """Records, one per request, of one run (simulation)."""
    return Handoff(requests, model, policy, check=check, sample_s=sample_s).run()


def unlimited(model):
    """The same model with unlimited decode memory and batch: the reference for lost to the handoff."""
    return replace(model, decode_kv_bytes=math.inf, batch_cap=math.inf)


def lost_to_handoff(requests, model, policy, check=False, reference=None):
    """(records, reference records, lost share). Lost: meets the SLO in the reference (unlimited decode memory and
    batch, KV pushed during prefill; same arrivals, prefill model and prefill order, and network) and misses under the
    policy. Each policy record gets `lost`. `reference`: precomputed records of reference_policy(policy) for these
    requests and this model (optional)."""
    rec = simulate(requests, model, policy, check=check)
    ref = reference if reference is not None else simulate(requests, unlimited(model), reference_policy(policy),
                                                           check=check)
    for a, b in zip(rec, ref, strict=True):
        a["lost"] = bool(b["met"] and not a["met"])
    return rec, ref, sum(a["lost"] for a in rec) / max(len(rec), 1)
