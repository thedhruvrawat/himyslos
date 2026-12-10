"""Schemes: an ordering (class assignment), a path chooser and hopeless handling, behind one interface.

The engine sees only classes and paths. Classes are sortable keys, smallest first: an ordering maps a unit to a key
(for example (deadline, rid) for EDF), so strict priority across keys is preemptive EDF, FIFO or SRPT in the fluid
limit, and one shared key is fair sharing. The information model here is the oracle: choosers read exact queued bits
and current capacities on every finite link of a path (fabric and NIC) from the engine. Delayed and noisy views come
later behind the same `view` calls.

Chooser vocabulary: Q^>=(i) is the bits queued on a link by units of equal or higher urgency than unit
i. The predicted finish of b bits on a path is f_p = t + max over the path's finite links l of
(Q_l^>= + b) / C_l, a dead link giving infinity. The slack is s_p = d_i - f_p - decode_step. The slack rule takes the
smallest s_p >= 0 (best fit); with no such path the request is hopeless.

Hopeless handling (hopeless_cap_s set): a hopeless request moves to the scavenger class until now + cap, after which
its units return to their ordering's class. The same test applies after every chooser's pick, so every chooser can
carry the same hopeless handling (rule 9). Hopelessness is per request: later units of a scavenged request
join it until the cap ends.
"""
import bisect
import heapq
import math

ORDERINGS = ("fair", "fifo", "edf", "srpt", "llf", "nuska", "mh", "edf_backlog", "alg1_p2d", "nuska_bl", "aed")
BACKLOG = ("mh", "edf_backlog", "alg1_p2d")  # admission over the whole in-flight backlog, in reclassify (D37, D144)
MLU = ("nuska", "nuska_bl")  # Nuska's MLU urgency levels (D36); nuska_bl adds the backlog ahead (DESIGN_Q3V2 s. 5)
FULL_BACKLOG = ("mh", "edf_backlog", "nuska_bl", "alg1_p2d")  # may take R1's full backlog (DESIGN_Q3V2 s. 3)
PREFILL_END_FORM = ("edf_backlog", "nuska", "nuska_bl", "alg1_p2d")  # prefill_end_test (DESIGN_Q3V2 s. 10)
ALG1_INVOKE = ("arrivals_departures", "every_event")
CHOOSERS = ("pin", "spray", "rr", "least_backlog", "min_finish", "slack", "spill", "split")
SCAVENGER = (math.inf,)  # sorts after every finite key


def mix(*ints):
    """Deterministic 64-bit hash of integers (splitmix64 steps), for seeded per-request choices."""
    x = 0x9E3779B97F4A7C15
    for v in ints:
        x = (x ^ (int(v) & 0xFFFFFFFFFFFFFFFF)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        x = (x ^ (x >> 31)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 29
    return x


class Scheme:
    """ordering in ORDERINGS, chooser in CHOOSERS; hopeless_cap_s bounds the time a hopeless request spends in the
    scavenger class (None: hopeless requests keep their class). decode_step is the scheme's belief, used in its slack
    test; the TTFT metric uses the simulation's own decode step (kvsim.run.simulate). rate_bps is llf's assumed line
    rate (also nuska's, mh's and edf_backlog's); when it is None, kvsim.run.simulate sets the topology's total finite
    fabric capacity. mh_compute_test (mh only; D144 F2): False drops both uses of prefill_end from Moore-Hodgson's
    admission, so it reads what its rivals read (bits, deadline, rate, backlog).

    edf_backlog (D144 F1): EDF service; with hopeless_cap_s set, a request is hopeless once its remaining bits over the
    rate, plus the remaining bits of every earlier-deadline request in flight that is not hopeless, miss its
    deadline (less the decode step). It is the request itself that is dropped, never the largest: the same walk and
    backlog as Moore-Hodgson with mh_compute_test=False, differing only in the victim.

    DESIGN_Q3V2 v1.2 (section 14; docs/review/IMPL_Q3V2_2026-11-26.md). Every option below defaults to the earlier
    behavior, so frozen configs give identical records (tests/test_q3v2_frozen.py).
    - true_drop (A2; any ordering, needs hopeless_cap_s): a hopeless request is dropped instead of demoted. Its
      pending and in-flight units leave the engine (Engine.cancel) and it counts as missed.
    - full_backlog (R1; mh, edf_backlog, nuska_bl, alg1_p2d): every request with a started prefill and unsent bits
      joins the walk (or nuska_bl's backlog), not only requests with a unit in flight. kvsim.run passes the backlog.
    - alg1_p2d: Nuska's Algorithm 1 (arXiv 2603.17456 v2, Appendix B, p. 17) moved to P2D on one link. EDF service
      (RED order with one request per batch). At each invocation, walk the pool in deadline order; while the request
      just added would land late and fewer than alg1_budget requests were pruned in this invocation, prune the kept
      request with the most remaining bits into the scavenger class for hopeless_cap_s (true_drop: drop it).
      alg1_invoke: "arrivals_departures" (a request's first unit released, or its last unit landed; the paper's
      rate) or "every_event" (as MH). With alg1_budget None, cap 1e9 and every_event it equals MH v1.2.
    - nuska_bl: nuska with MLU_i = (rem_i + Q_i) / (time left x rate), Q_i the remaining bits of the non-dropped
      requests sorting ahead of i under the previous event's levels.
    - prefill_end_test (edf_backlog, nuska, nuska_bl, alg1_p2d): the prefill-end forms of the sensitivity. MH reads
      prefill_end through mh_compute_test as before.
    - prefill_m: a scheme's estimate of prefill end, prefill_start + T(n) x m (T(n) = prefill_end - prefill_start in
      the simulation); None or 1.0 read the exact prefill_end. The simulation's own timing is unchanged.
    - mh_victim (mh): "remaining" (default) or "total" bits pick the victim (ablation A1).
    - late_abort (mh, edf_backlog, alg1_p2d; exploratory, D279's bounded stay): G >= 0, a multiple of the request's
      SLO budget. A request whose last bit has not landed by its last-bit limit plus G x budget (the first instant
      at which landing now would mean now + decode_step - arrival > (1 + G) x slo) is aborted then, as a true drop,
      whatever its class. It reads only the deadline and the budget, never a rate, size or prefill end. None or
      infinity: never (the earlier behavior, bit for bit). The stay before it is the existing hopeless_cap_s:
      1 s promotes the request back into the walk when the stay ends (mh_stay), 1e9 never does (mh_demote).

    aed (EXPLORATORY proof of concept; docs/explore/BEYOND_ALG1_2026-11-27.md, follow-up b): Adaptive Earliest
    Deadline (Haritsa, Livny and Carey, UW-Madison TR1025, 1991, s. 3.5; docs/lit/OLD_IDEAS_A.md). It reads no rate
    and no size. A request "arrives" when its first unit is released at the pipe. It gets a seeded random key and joins
    the key-ordered list of requests in the system (arrived, neither landed nor discarded). If fewer than HITcapacity
    requests in the list have a smaller key, it joins HIT for good; otherwise MISS. HIT is served in deadline order
    ahead of MISS; MISS is served in key order. firm_deadline (aed only; the published AED sets it): a request whose
    last bit has not landed by deadline - decode_step is discarded then (a certain miss, so it changes no outcome of
    that request, only frees the link). Without it a late request still lands and counts as a miss when it does.
    Decisions read only the deadline (AUDIT_AED S1): never prefill_end, which mh_a2 and alg1_p2d do not read either.
    The feedback's outcome of a landed request is kvsim.run's own on-time test, a measurement after the fact.
    An aed_window larger than the run's request count never closes a batch, so HITcapacity stays infinite: that is
    EDF with the firm discard (the edf_firm arm).
    late_demote (aed with firm_deadline; D277, never abort): at the same firm-deadline instant the request is not
    discarded but moves to the scavenger class for good (served only when the link is otherwise idle) and still lands,
    late. Its outcome (a miss) is recorded then, and it leaves the key-ordered list, as a discarded request does.
    Feedback, after every aed_window outcomes (met or discarded) with the hit ratios of that batch:
    HITcapacity := HitRatio(HIT) x HITcapacity x 1.05; then, if HitRatio(ALL) < 0.95,
    HITcapacity := min(HITcapacity, HitRatio(ALL) x NumTrans x 1.25), NumTrans the requests in the system. A batch
    with no HIT outcome leaves step 1 out. HITcapacity starts infinite (EDF) and never falls below 1. AED itself has
    no predicted-miss test; a chooser's hopeless test (hopeless_cap_s) still applies as for any ordering, so an AED
    arm that reads no rate sets hopeless_cap_s None."""

    def __init__(self, ordering="edf", chooser="pin", hopeless_cap_s=None, decode_step=0.03, seed=0, rate_bps=None,
                 levels=8, ratio=4.0, top=0.5, mh_compute_test=True, true_drop=False, full_backlog=False,
                 prefill_end_test=False, prefill_m=None, alg1_budget=None, alg1_invoke="arrivals_departures",
                 mh_victim="remaining", aed_window=32, firm_deadline=False, late_demote=False, late_abort=None):
        if ordering not in ORDERINGS or chooser not in CHOOSERS:
            raise ValueError(f"unknown ordering {ordering} or chooser {chooser}")
        if not mh_compute_test and ordering != "mh":
            raise ValueError("mh_compute_test applies to ordering 'mh' only")
        if true_drop and hopeless_cap_s is None:
            raise ValueError("true_drop needs a hopeless rule (hopeless_cap_s set)")
        if full_backlog and ordering not in FULL_BACKLOG:
            raise ValueError(f"full_backlog applies to {FULL_BACKLOG} only")
        if prefill_end_test and ordering not in PREFILL_END_FORM:
            raise ValueError(f"prefill_end_test applies to {PREFILL_END_FORM} only (mh: mh_compute_test)")
        if prefill_m is not None and not (prefill_end_test or (ordering == "mh" and mh_compute_test)):
            raise ValueError("prefill_m needs a scheme that reads prefill_end")
        if prefill_m is not None and not (float(prefill_m) > 0 and math.isfinite(float(prefill_m))):
            raise ValueError(f"prefill_m must be positive and finite, got {prefill_m}")
        if alg1_invoke not in ALG1_INVOKE:
            raise ValueError(f"alg1_invoke must be one of {ALG1_INVOKE}")
        if ordering != "alg1_p2d" and (alg1_budget is not None or alg1_invoke != "arrivals_departures"):
            raise ValueError("alg1_budget and alg1_invoke apply to ordering 'alg1_p2d' only")
        if alg1_budget is not None and not (int(alg1_budget) == alg1_budget and alg1_budget >= 1):
            raise ValueError(f"alg1_budget must be a positive integer or None (no budget), got {alg1_budget}")
        if mh_victim not in ("remaining", "total") or (mh_victim != "remaining" and ordering != "mh"):
            raise ValueError("mh_victim is 'remaining' or 'total', and 'total' applies to ordering 'mh' only")
        if ordering != "aed" and (aed_window != 32 or firm_deadline or late_demote):
            raise ValueError("aed_window, firm_deadline and late_demote apply to ordering 'aed' only")
        if late_demote and not firm_deadline:
            raise ValueError("late_demote acts at the firm deadline; it needs firm_deadline")
        if late_abort is not None and (ordering not in BACKLOG or not float(late_abort) >= 0):
            raise ValueError(f"late_abort is a G >= 0 for {BACKLOG} only, got {late_abort} for {ordering}")
        if not (int(aed_window) == aed_window and aed_window >= 1):
            raise ValueError(f"aed_window must be a positive integer, got {aed_window}")
        if hopeless_cap_s is not None and chooser == "split":
            raise ValueError("split is the pooled-bound heuristic; it carries no hopeless handling")
        self.ordering, self.chooser = ordering, chooser
        hopeless_cap_s = None if hopeless_cap_s is None else float(hopeless_cap_s)  # YAML 1.1 reads 1.0e9 as text
        self.hopeless_cap_s, self.decode_step, self.seed, self.rate_bps = hopeless_cap_s, decode_step, seed, rate_bps
        self.name = f"{ordering}+{chooser}" + (f"+cap{hopeless_cap_s:g}" if hopeless_cap_s is not None else "")
        self.mh_compute_test = bool(mh_compute_test)
        if not self.mh_compute_test:
            self.name += "+nocompute"
        self.true_drop, self.full_backlog = bool(true_drop), bool(full_backlog)
        self.prefill_end_test = bool(prefill_end_test)
        self.prefill_m = None if prefill_m is None else float(prefill_m)
        self.alg1_budget = None if alg1_budget is None else int(alg1_budget)
        self.alg1_invoke, self.mh_victim = alg1_invoke, mh_victim
        if ordering == "alg1_p2d":
            self.name += f"+B{'inf' if self.alg1_budget is None else self.alg1_budget}+{alg1_invoke}"
        for flag, suffix in ((self.full_backlog, "+r1"), (self.prefill_end_test, "+pe"),
                             (self.prefill_m is not None, f"+m{self.prefill_m or 0:g}"),
                             (mh_victim == "total", "+total"), (self.true_drop, "+drop")):
            if flag:
                self.name += suffix
        self.dropped = set()  # true_drop: request ids dropped
        self.invoke_due = False  # alg1_p2d with arrivals_departures: set by kvsim.run at an arrival or departure
        self.scavenged = {}  # hopeless request id -> time its scavenger stay ends
        # nuska: K levels with thresholds Q_i = top * ratio^-i (E = 4, U = 0.5, K = 8 in the paper, p. 7)
        self.levels, self.thresholds = levels, [top * ratio ** -i for i in range(1, levels)]
        self.level_of = {}  # request id -> current Nuska level (1 is the highest); promotion only
        # aed state: HITcapacity, per request (key, group, firm deadline), the key-ordered list, the open batch
        self.aed_window, self.hit_capacity, self.firm_deadline = int(aed_window), math.inf, bool(firm_deadline)
        self.late_demote = bool(late_demote)
        g = None if late_abort is None or math.isinf(float(late_abort)) else float(late_abort)
        self.late_abort, self.la_req = g, {}  # la_req: rid -> request, released and neither landed nor dropped
        if g is not None:
            self.name += f"+abort{g:g}"
        self.aed_req, self.aed_keys, self.aed_batch, self.aed_engine = {}, [], [], None
        if ordering == "aed":
            self.name += f"+w{self.aed_window}" + ("+firm" if self.firm_deadline else "") + \
                ("+demote" if self.late_demote else "")

    # ordering ------------------------------------------------------------------------------------------------
    def mlu(self, req, bits, now):
        """Nuska's minimal link utilization: remaining bits over (time left x line rate); above 1 is infeasible."""
        t_left = req.deadline - self.decode_step - now
        rate = self.rate_bps or math.inf
        return math.inf if t_left <= 0 else bits / (t_left * rate)

    def key(self, req, remaining_bits=None, now=None):
        if self.ordering == "fair":
            return (0,)
        if self.ordering == "fifo":
            return (req.arrival, req.rid)
        if self.ordering == "aed":  # HIT in deadline order ahead of MISS in key order (s. 3.5); group fixed at arrival
            rkey, hit, _ = self.aed_req[req.rid]
            return (0, req.deadline, req.rid) if hit else (1, rkey, req.rid)
        if self.ordering in ("edf", "mh", "edf_backlog", "alg1_p2d"):  # backlog rules serve in EDF order; drops in
            # reclassify (alg1_p2d: RED order is EDF order with one request per batch, DESIGN_Q3V2 s. 6)
            return (req.deadline, req.rid)
        bits = remaining_bits if remaining_bits is not None else req.kv_bits
        if self.ordering in MLU:  # Nuska-P2D: MLU level (defer-and-promote, upward only), deadline inside a level
            u = self.mlu(req, bits, now)
            level = next((i for i, q in enumerate(self.thresholds, start=1) if u >= q), self.levels)
            level = min(level, self.level_of.get(req.rid, self.levels))
            self.level_of[req.rid] = level
            return (level, round(req.deadline * 1e9), req.rid)
        if self.ordering == "llf":  # least laxity first: deadline minus the time the rest needs at rate_bps
            rate = self.rate_bps or math.inf  # set by run.simulate from the topology when not given
            return (round((req.deadline - bits / rate) * 1e9), req.rid)  # whole ns, ties by rid
        return (round(bits), req.rid)  # srpt: whole bits, so float noise never decides a tie

    def class_at_release(self, flow, req, remaining_bits, engine):
        """The unit's class at release: its ordering key, or the scavenger class while its request is hopeless."""
        if self.late_abort is not None and req.rid not in self.la_req and req.rid not in self.dropped:
            self._la_arrive(req, engine)  # first unit at the pipe (a dropped request never returns)
        if engine.now < self.scavenged.get(req.rid, -math.inf):
            return SCAVENGER
        if self.ordering == "alg1_p2d" and req.rid in self.scavenged:  # D199 H1: an ended stay waits for an invocation
            return SCAVENGER
        if self.ordering == "aed" and req.rid not in self.aed_req:
            self._aed_arrive(req, engine)
        return self.key(req, remaining_bits, engine.now)

    # late_abort (the bounded stay) -------------------------------------------------------------------------
    def _la_in_time(self, req, now):
        return now + self.decode_step - req.arrival <= (1 + self.late_abort) * req.slo

    def _la_arrive(self, req, engine):
        """First unit at the pipe: remember the request and wake at the first instant it is past deadline + G."""
        self.la_req[req.rid] = req
        t = max(req.arrival + (1 + self.late_abort) * req.slo - self.decode_step, engine.now)
        while self._la_in_time(req, t):
            t = math.nextafter(t, math.inf)
        engine.wake(t)

    def _la_abort(self, engine):
        """Abort every remembered request past its limit (a true drop; its scavenger entry goes with it)."""
        for rid in [r for r, req in self.la_req.items() if r in self.dropped or not self._la_in_time(req, engine.now)]:
            del self.la_req[rid]
            if rid not in self.dropped:  # one the walk already dropped is not dropped twice
                self.scavenged.pop(rid, None)
                self.drop(rid, engine)

    # aed (Adaptive Earliest Deadline) ------------------------------------------------------------------------
    def _aed_arrive(self, req, engine):
        """Arrival at the pipe: a seeded random key, the group by the key's position among requests in the system,
        and a wake at the first float instant at which a landing would be late, so the discard happens on time."""
        self.aed_engine = engine  # forget() gets no engine; the outcome test reads engine.now there
        key = mix(self.seed, req.rid, 0xAED)
        position = bisect.bisect_left(self.aed_keys, (key, req.rid))
        bisect.insort(self.aed_keys, (key, req.rid))
        self.aed_req[req.rid] = (key, position < self.hit_capacity, req)
        if not self.firm_deadline:
            return
        dead = max(req.deadline - self.decode_step, engine.now)  # the first instant a landing would be late
        while self._aed_in_time(req, dead):
            dead = math.nextafter(dead, math.inf)
        engine.wake(dead)

    def _aed_in_time(self, req, now):
        """Decision test (deadline only): a last bit landing at `now` would still be on time."""
        return now + self.decode_step - req.arrival <= req.slo

    def _aed_met(self, req, now):
        """Outcome measurement of a landed request: kvsim.run's own on-time expression with the last bit at `now`."""
        return max(req.prefill_end, now) + self.decode_step - req.arrival <= req.slo

    def _aed_outcome(self, rid, met):
        """Record one outcome, leave the system, and run the feedback rule at the end of each batch."""
        key, hit, _ = self.aed_req.pop(rid)
        self.aed_keys.remove((key, rid))
        self.aed_batch.append((hit, met))
        if len(self.aed_batch) < self.aed_window:
            return
        hits = [m for h, m in self.aed_batch if h]
        ratio_all = sum(m for _, m in self.aed_batch) / len(self.aed_batch)
        if hits and math.isfinite(self.hit_capacity):  # step 1 (an infinite capacity stays infinite)
            self.hit_capacity = sum(hits) / len(hits) * self.hit_capacity * 1.05
        if ratio_all < 0.95:  # step 2, NumTrans = requests in the system now
            self.hit_capacity = min(self.hit_capacity, ratio_all * len(self.aed_keys) * 1.25)
        self.hit_capacity = max(1.0, self.hit_capacity)
        self.aed_batch = []

    def _aed_discard(self, engine):
        """Firm deadlines: discard every request in the system whose deadline less the decode step has passed."""
        for rid in [r for r, (_, _, req) in self.aed_req.items() if not self._aed_in_time(req, engine.now)]:
            if self.late_demote:  # D277: never abort; the scavenger class for good, so it still lands, late
                self.scavenged[rid] = math.inf
                for f in engine.active:
                    if f.owner[0] == rid:
                        f.klass = SCAVENGER
            else:
                self.drop(rid, engine)
            self._aed_outcome(rid, False)

    # path choice ---------------------------------------------------------------------------------------------
    def choose(self, flow, req, k, paths, engine, view):
        """Path for unit k of request req at its release; demotes the request if the pick cannot meet its deadline."""
        n = len(paths)
        if self.chooser == "slack":
            return self._slack(flow, req, paths, engine, view)
        if self.chooser == "spill":
            return self._spill(flow, req, paths, engine, view)
        if n == 1:
            p = paths[0]
        elif self.chooser in ("pin", "split"):
            p = paths[mix(self.seed, req.rid) % n]
        elif self.chooser == "spray":
            p = paths[mix(self.seed, req.rid, k) % n]
        elif self.chooser == "rr":
            p = paths[(mix(self.seed, req.rid) + k) % n]
        elif self.chooser == "least_backlog":
            p = min(paths, key=lambda q: (view.drain_time(q), view.index(q)))
        else:  # min_finish (TENT-style): every queued bit counts, whatever its urgency
            p = min(paths, key=lambda q: (view.finish_time(q, flow.size), view.index(q)))
        if self.hopeless_cap_s is not None and flow.klass != SCAVENGER and self.ordering not in BACKLOG:
            # (Moore-Hodgson and edf_backlog admit over the whole backlog in reclassify; a per-pick test would pre-empt)
            finish = engine.now + view.finish_time(p, flow.size, at_or_above=flow.klass)
            if req.deadline - finish - self.decode_step < 0:
                self.mark_hopeless(flow, engine)
        return p

    def _slack(self, flow, req, paths, engine, view):
        key = flow.klass
        slacks = [(req.deadline - (engine.now + view.finish_time(p, flow.size, at_or_above=key)) - self.decode_step,
                   view.index(p), p) for p in paths]
        feasible = [s for s in slacks if s[0] >= 0]
        if feasible:
            return min(feasible)[2]
        if flow.klass != SCAVENGER:
            self.mark_hopeless(flow, engine)
        return max(slacks)[2]  # the path with the least lateness

    def _spill(self, flow, req, paths, engine, view):
        """PR-9-style first-fit deadline spill (docs/SCOOP_MOONCAKE_DEADLINE_PATHS.md): stay on the pinned primary
        path unless the unit would miss its deadline there; then take the first other path in rank order that meets
        it. With none, the request is hopeless and the unit stays on the primary."""
        primary = paths[mix(self.seed, req.rid) % len(paths)]

        def meets(p):
            finish = engine.now + view.finish_time(p, flow.size, at_or_above=flow.klass)
            return req.deadline - finish - self.decode_step >= 0
        if meets(primary):
            return primary
        for p in paths:
            if p is not primary and meets(p):
                return p
        if flow.klass != SCAVENGER:
            self.mark_hopeless(flow, engine)
        return primary

    # hopeless handling ---------------------------------------------------------------------------------------
    def mark_hopeless(self, flow, engine):
        if self.hopeless_cap_s is not None:
            rid = flow.owner[0]
            if self.true_drop:
                self.drop(rid, engine, flow)
                return
            t_end = engine.now + self.hopeless_cap_s
            self.scavenged[rid] = t_end
            flow.klass = SCAVENGER
            for f in engine.active:  # the request is hopeless as a whole: its released units join the scavenger class
                if f.owner[0] == rid:
                    f.klass = SCAVENGER
            engine.wake(t_end)  # the stay ends on time, not at the next unrelated event

    def drop(self, rid, engine, releasing=None):
        """A2 (DESIGN_Q3V2 s. 4): remove every pending and in-flight unit of the request, including one being released
        now, so it never lands and counts as missed (kvsim.run). What it already carried stays carried."""
        self.dropped.add(rid)
        if self.ordering == "alg1_p2d":  # D199 M2: a drop is a departure (plan s. 6), so Algorithm 1 runs again
            self.invoke_due = True
        flows = [f for f in engine.active if f.owner[0] == rid] + [e[2] for e in engine.pending if e[2].owner[0] == rid]
        engine.cancel(flows + ([releasing] if releasing is not None else []))

    def _mark(self, rid, engine):
        """mark_hopeless by request id: a request with no unit in flight (R1's backlog) is marked by id alone."""
        flow = next((f for f in engine.active if f.owner[0] == rid), None)
        if flow is not None:
            self.mark_hopeless(flow, engine)
        elif self.hopeless_cap_s is not None:
            if self.true_drop:
                self.drop(rid, engine)
                return
            t_end = engine.now + self.hopeless_cap_s
            self.scavenged[rid] = t_end  # its units join the scavenger class at release (class_at_release)
            engine.wake(t_end)

    def _pe(self, req):
        """The scheme's estimate of prefill end: exact, or prefill_start + T(n) x prefill_m (the noise arm)."""
        if self.prefill_m is None or self.prefill_m == 1.0:
            return req.prefill_end
        return req.prefill_start + (req.prefill_end - req.prefill_start) * self.prefill_m

    def _pool(self, engine, requests_of, remaining_of, backlog):
        """Requests and remaining bits of the walk: those with a unit in flight, or with full_backlog (R1) the
        backlog kvsim.run passes (rid -> (request, remaining bits)); hopeless (scavenged) requests stay out."""
        reqs, rem = {}, {}
        if backlog is None:
            for f in engine.active:
                rid = f.owner[0]
                if rid not in self.scavenged and rid not in reqs:
                    reqs[rid], rem[rid] = requests_of(f), remaining_of(f)
        else:
            for rid, (req, bits) in backlog.items():
                if rid not in self.scavenged and rid not in self.dropped:  # dropped: within this event (D199 M2)
                    reqs[rid], rem[rid] = req, bits
        return reqs, rem

    def moore_hodgson(self, engine, requests_of, remaining_of, backlog=None):
        """Online Moore-Hodgson on one pipe (the textbook rule for fewest late jobs on one machine): walk the requests
        in flight in deadline order, adding their remaining bits at rate_bps; when one would land late (after its
        deadline less the decode step, or, with mh_compute_test, before its prefill ends), drop the largest kept so far
        and go on. With mh_compute_test a request late on compute alone is dropped first. edf_backlog uses the same
        walk and drops the late request itself instead (with prefill_end_test, the same two reads of prefill end as
        MH's compute test). With full_backlog the walk takes R1's backlog; mh_victim "total" ranks victims by total
        bits (A1)."""
        reqs, rem = self._pool(engine, requests_of, remaining_of, backlog)
        kept, t, rate = [], engine.now, self.rate_bps or math.inf
        compute = ((self.ordering == "mh" and self.mh_compute_test)  # D144 F2: the only reads of prefill_end
                   or (self.ordering == "edf_backlog" and self.prefill_end_test))
        for rid in sorted(reqs, key=lambda r: (reqs[r].deadline, r)):
            if compute and self._pe(reqs[rid]) + self.decode_step > reqs[rid].deadline:  # late on compute alone:
                self._mark(rid, engine)  # drop it, not a larger one
                continue
            if self.ordering == "edf_backlog":  # D144 F1: the same walk; the late request itself is dropped
                done = t + rem[rid] / rate
                if (max(done, self._pe(reqs[rid])) if compute else done) + self.decode_step > reqs[rid].deadline:
                    self._mark(rid, engine)
                else:
                    t += rem[rid] / rate
                continue
            t += rem[rid] / rate
            heapq.heappush(kept, (-(reqs[rid].kv_bits if self.mh_victim == "total" else rem[rid]), rid))
            if (max(t, self._pe(reqs[rid])) if compute else t) + self.decode_step > reqs[rid].deadline:
                big, victim = heapq.heappop(kept)
                if self.mh_victim == "total":
                    t -= rem[victim] / rate
                else:
                    t += big / rate  # big is minus the victim's bits
                self._mark(victim, engine)

    def alg1_prune(self, engine, requests_of, remaining_of, backlog=None):
        """One invocation of Nuska's Algorithm 1 (arXiv 2603.17456 v2, Appendix B, p. 17) on one link, each request
        its own batch (DESIGN_Q3V2 s. 6). H (the prunes of this invocation) starts empty; the pool P grows in deadline
        order. For each request i: add it (S += rem_i); while F_i = now + S / rate + decode_step > d_i (with
        prefill_end_test, F_i also takes max with the estimated prefill end + decode_step while i is kept) and
        |H| < alg1_budget and P is not empty, prune the kept request with the most remaining bits (its load on the
        one link; ties by the smaller id, as MH's heap) and recompute F_i. Pruned requests take the capped
        scavenger stay (true_drop: dropped). The arithmetic is MH's (cumulative t), so with no budget and every-event
        invocation the records equal MH v1.2's under demotion bit for bit."""
        reqs, rem = self._pool(engine, requests_of, remaining_of, backlog)
        kept, t, rate = [], engine.now, self.rate_bps or math.inf
        budget = math.inf if self.alg1_budget is None else self.alg1_budget
        pruned = 0
        for rid in sorted(reqs, key=lambda r: (reqs[r].deadline, r)):
            t += rem[rid] / rate
            heapq.heappush(kept, (-rem[rid], rid))
            pe = self._pe(reqs[rid]) if self.prefill_end_test else -math.inf  # -inf: no compute term
            while kept and pruned < budget and max(t, pe) + self.decode_step > reqs[rid].deadline:
                big, victim = heapq.heappop(kept)
                t += big / rate  # big is minus the victim's bits
                pruned += 1
                if victim == rid:  # an empty batch has no compute term (Algorithm 1 line 15: L_i less r*'s load)
                    pe = -math.inf
                self._mark(victim, engine)

    def _ahead(self, engine, requests_of, remaining_of, backlog):
        """nuska_bl's Q_i: remaining bits of the non-dropped requests that sort ahead of i under the previous event's
        levels (level, deadline, id); a request with no level yet sorts at the lowest level."""
        reqs, rem = self._pool(engine, requests_of, remaining_of, backlog)
        order = sorted(reqs, key=lambda r: (self.level_of.get(r, self.levels), round(reqs[r].deadline * 1e9), r))
        q, s = {}, 0.0
        for rid in order:
            q[rid] = s
            s += rem[rid]
        return q

    def reclassify(self, engine, requests_of, remaining_of, backlog=None):
        """Before each allocation: SRPT keys follow remaining bits; hopeless requests return when their stay ends.
        backlog: R1's full backlog (rid -> (request, remaining bits)) when full_backlog is set, else None.

        alg1_p2d (D199): a request whose stay has ended stays in the scavenger class until the next invocation, where
        it rejoins the pool (plan s. 6 step 4); a true drop is a departure, so the invocation repeats with a fresh
        budget until a pass drops nothing."""
        if self.ordering == "aed" and self.firm_deadline:
            self._aed_discard(engine)  # then the common path: ended scavenger stays (a chooser's hopeless test)
        if self.late_abort is not None:
            self._la_abort(engine)
        expired = [rid for rid, t_end in self.scavenged.items() if engine.now >= t_end]
        if self.ordering != "alg1_p2d":
            for rid in expired:
                del self.scavenged[rid]
        if self.ordering in BACKLOG and self.hopeless_cap_s is not None:
            if self.ordering != "alg1_p2d":
                self.moore_hodgson(engine, requests_of, remaining_of, backlog)
            elif self.alg1_invoke == "every_event" or self.invoke_due:
                for rid in expired:  # back in the pool at this invocation
                    del self.scavenged[rid]
                while True:
                    self.invoke_due, before = False, len(self.dropped)
                    self.alg1_prune(engine, requests_of, remaining_of, backlog)
                    if len(self.dropped) == before:
                        break
        self.invoke_due = False
        ahead = self._ahead(engine, requests_of, remaining_of, backlog) if self.ordering == "nuska_bl" else {}
        for f in engine.active:
            rid = f.owner[0]
            if rid in self.dropped:  # true_drop: a unit of a request dropped earlier in this loop
                continue
            if rid in self.scavenged:
                f.klass = SCAVENGER
            elif f.klass == SCAVENGER or self.ordering in ("srpt", "llf", "nuska", "nuska_bl"):
                req = requests_of(f)
                bits = remaining_of(f) + ahead.get(rid, 0.0) if self.ordering == "nuska_bl" else remaining_of(f)
                if (self.ordering in MLU and self.hopeless_cap_s is not None
                        and (self.mlu(req, bits, engine.now) > 1  # Nuska's feasibility demotion
                             or (self.prefill_end_test and self._pe(req) + self.decode_step > req.deadline))):
                    self.mark_hopeless(f, engine)
                    continue
                f.klass = self.key(req, bits, engine.now)

    def forget(self, rid):
        """Drop a finished request's hopeless entry and Nuska level (aed: record its outcome)."""
        if self.ordering == "aed" and rid in self.aed_req:
            self._aed_outcome(rid, self._aed_met(self.aed_req[rid][2], self.aed_engine.now))
        self.scavenged.pop(rid, None)
        self.level_of.pop(rid, None)
        self.la_req.pop(rid, None)


class OracleView:
    """Exact queued bits per link and current capacities, read from the engine (the oracle information model).

    Every finite link of a path counts, NIC links included; a dead link (capacity 0) gives an infinite time."""

    def __init__(self, engine, topology):
        self.engine, self.fabric = engine, topology.fabric

    def index(self, path):
        fab = [link for link in path if link in self.fabric]
        return (fab or list(path) or [0])[0]

    def _queued(self, link, at_or_above):
        return sum(f.remaining for f in self.engine.active
                   if link in f.path and (at_or_above is None or f.klass <= at_or_above))

    def finish_time(self, path, bits, at_or_above=None):
        """Seconds until `bits` more would clear the path's tightest finite link, counting queued bits of keys
        <= at_or_above (all keys if None)."""
        worst = 0.0
        for link in path:
            cap = self.engine.capacity[link]
            if cap == math.inf:
                continue
            if cap <= 0:
                return math.inf
            worst = max(worst, (self._queued(link, at_or_above) + bits) / cap)
        return worst

    def drain_time(self, path):
        """Seconds to drain what is queued on the path's tightest finite link (least_backlog's measure)."""
        return self.finish_time(path, 0.0)
