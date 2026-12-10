"""kvsim engine: an event-driven fluid model with piecewise-constant rates (the Python reference engine).

Links carry flows. A flow follows a fixed path (a tuple of link indices) and has a priority class (0 is highest).
At every event the engine recomputes all rates. Classes are served in strict priority order, and flows within a
class share max-min fairly the capacity that higher classes leave (progressive filling). A host NIC cap is a link
like any other. Events are flow releases, flow completions and link capacity changes; rates stay constant between
events.

Policies never live here. A caller sets each flow's path and class when the flow is
released (hook on_release), may change classes before every allocation (hook on_event), and may add flows when one
finishes (hook on_finish). Sizes are bits, times seconds, capacities bits per second; math.inf is allowed for a
capacity (the counterfactual runs).

Order of work at one instant: timers, capacity events (in input order), then releases, then on_event, then
allocation. A timer (Engine.wake) only makes the hooks run at its time.
When several flows finish at one instant, all are marked finished before any on_finish hook runs. Releases and
capacity events are due only when their time is at or before the clock, compared exactly, so no flow starts early.
"""
import heapq
import math
import operator
from collections import defaultdict, deque

REL_TOL = 1e-12  # relative tolerance for equal fair shares
ZERO_TOL = 1e-9  # a residual below this share of a link's capacity is float noise from a saturating class
EPS_BITS = 1e-6  # a flow with fewer bits left than this is finished
CLOCK_ULPS = 16  # a flow within this many float steps of the clock from finishing is finished (rounding of dt)


class Flow:
    """One fluid transfer. path and klass may be left unset until release; the engine fills the timing fields."""

    __slots__ = ("fid", "size", "release", "path", "klass", "owner", "remaining", "rate", "first_byte", "finish")

    def __init__(self, fid, size, release, path=None, klass=0, owner=None):
        if not (size >= 0 and release >= 0) or math.isinf(size) or math.isinf(release):
            raise ValueError("size and release must be finite and non-negative")
        self.fid, self.size, self.release = fid, float(size), float(release)
        self.path, self.klass, self.owner = (tuple(path) if path is not None else None), klass, owner
        self.remaining, self.rate = float(size), 0.0
        self.first_byte = None  # time the flow first had a positive rate
        self.finish = None

    def __repr__(self):
        return f"Flow({self.fid}, size={self.size}, release={self.release}, path={self.path}, klass={self.klass})"


def maxmin(paths, residual):
    """Max-min fair rates for flows on `paths` given per-link residual capacity (a list, updated in place).

    Progressive filling: find the links whose residual divided by their count of unfrozen flows is smallest,
    freeze every unfrozen flow crossing them at that share, subtract, and repeat. A link with infinite residual
    never bottlenecks; a flow whose links are all infinite gets an infinite rate.
    """
    rates = [0.0] * len(paths)
    count = defaultdict(int)
    members = defaultdict(list)
    for i, p in enumerate(paths):
        for link in p:
            count[link] += 1
            members[link].append(i)
    unfrozen = set(range(len(paths)))
    while unfrozen:
        best, best_links = math.inf, []
        for link, c in count.items():
            if c == 0 or residual[link] == math.inf:
                continue
            share = max(residual[link], 0.0) / c
            if share < best * (1 - REL_TOL) - 1e-300:
                best, best_links = share, [link]
            elif share <= best * (1 + REL_TOL):
                best_links.append(link)
        if best == math.inf:
            for i in unfrozen:
                rates[i] = math.inf
            break
        frozen = {i for link in best_links for i in members[link] if i in unfrozen}
        for i in frozen:
            rates[i] = best
            unfrozen.discard(i)
            for link in paths[i]:
                if residual[link] != math.inf:
                    residual[link] = max(residual[link] - best, 0.0)
                count[link] -= 1
    return rates


def allocate(flows, capacity):
    """Set flow.rate for every flow: strict priority across classes, max-min fair within a class.

    After each class, a finite link's residual below ZERO_TOL of its capacity is set to zero, so float noise from a
    saturating class never reaches a lower class. Returns the per-link load (bits per second in use)."""
    residual = list(capacity)
    by_class = defaultdict(list)
    for f in flows:
        by_class[f.klass].append(f)
    for klass in sorted(by_class):
        group = by_class[klass]
        for f, r in zip(group, maxmin([f.path for f in group], residual), strict=True):
            f.rate = r
        for link, cap in enumerate(capacity):
            if cap != math.inf and residual[link] <= ZERO_TOL * cap:
                residual[link] = 0.0
    load = [0.0] * len(capacity)
    for f in flows:
        for link in f.path:
            load[link] += f.rate
    return load


def _valid_capacity(c):
    c = float(c)
    if math.isnan(c) or c < 0:
        raise ValueError(f"capacity must be non-negative or inf, got {c}")
    return c


class Engine:
    """Run flows to completion on links with optional capacity changes.

    capacity: per-link capacity in bits per second. capacity_events: (time, link, new capacity) triples; events at
    one instant apply in input order. sample_s: if set, bits carried per link are accumulated in bins of this width
    (Engine.carried maps a bin index to bits per link; idle bins are absent). check: if True, assert after every
    allocation that no link exceeds its capacity.
    """

    def __init__(self, capacity, capacity_events=(), sample_s=None, check=False):
        self.capacity = [_valid_capacity(c) for c in capacity]
        n = len(self.capacity)
        events = []
        for t, link, c in capacity_events:
            t, link = float(t), int(link)
            if not (t >= 0) or math.isinf(t) or not 0 <= link < n:
                raise ValueError(f"bad capacity event {(t, link, c)}")
            events.append((t, link, _valid_capacity(c)))
        self.cap_events = deque(sorted(events, key=lambda e: e[0]))  # stable: input order within an instant
        if sample_s is not None and not (sample_s > 0 and math.isfinite(sample_s)):
            raise ValueError(f"sample_s must be positive and finite, got {sample_s}")
        self.sample_s, self.check = sample_s, check
        self.carried = {}  # bin index -> bits per link
        self.now = 0.0
        self.pending = []  # heap of (release, sequence, flow)
        self.active = []
        self.finished = []
        self.load = [0.0] * n
        self.timers = []  # heap of wake-up times (no-op events that let hooks run at a chosen time)
        self._seq = 0
        self.cancelled = []  # flows a policy removed (cancel), with the bits they had carried
        self._cancelled = set()  # their ids (the list keeps them alive, so ids stay unique)

    def add(self, flow):
        if flow.release < self.now:
            raise ValueError(f"flow {flow.fid} released at {flow.release} before now {self.now}")
        heapq.heappush(self.pending, (flow.release, self._seq, flow))
        self._seq += 1

    def wake(self, t):
        """Make sure the hooks run at time t (a policy timer, for example a cap on time in a scavenger class)."""
        if not t >= self.now:
            raise ValueError(f"wake time {t} is before now {self.now}")
        heapq.heappush(self.timers, float(t))

    def cancel(self, flows):
        """Remove flows from the run without finishing them (a policy's drop): a pending flow is never released, an
        active one stops with what it has carried (size - remaining), and a flow being released at this instant
        (inside on_release) is not activated. No hook runs for them; they never enter `finished`."""
        flows = list({id(f): f for f in flows if id(f) not in self._cancelled}.values())  # once each
        if not flows:
            return
        ids = {id(f) for f in flows}
        self.active = [f for f in self.active if id(f) not in ids]
        pending = [e for e in self.pending if id(e[2]) not in ids]
        if len(pending) != len(self.pending):
            heapq.heapify(pending)
            self.pending = pending
        for f in flows:
            f.rate = 0.0
            self.cancelled.append(f)
            self._cancelled.add(id(f))

    def _bin(self, b):
        return self.carried.setdefault(b, [0.0] * len(self.capacity))

    def _account(self, t0, t1):
        if not self.sample_s or t1 <= t0 or not any(self.load):
            return
        w = self.sample_s
        b = int(t0 // w)
        while b * w < t1:
            lo, hi = max(t0, b * w), min(t1, (b + 1) * w)
            if hi > lo:
                row = self._bin(b)
                for link, r in enumerate(self.load):
                    if r:
                        row[link] += r * (hi - lo)
            b += 1

    def _check_path(self, f):
        """Paths are tuples of integer link indices in range (NumPy integers are fine). An empty path crosses no
        link, so the flow gets an infinite rate and finishes at release (for example, a same-node transfer)."""
        if f.path is None:
            raise ValueError(f"flow {f.fid} has no path at release")
        try:
            links = tuple(operator.index(link) for link in f.path)
        except TypeError as err:
            raise ValueError(f"flow {f.fid} has a non-integer link in {f.path}") from err
        if any(not 0 <= link < len(self.capacity) for link in links):
            raise ValueError(f"flow {f.fid} has a link outside 0..{len(self.capacity) - 1}: {f.path}")
        f.path = links

    def run(self, on_release=None, on_event=None, on_finish=None, until=math.inf, keep_alive=False):
        """Advance until no flow is pending or active (or until `until`). Returns the finished flows.

        keep_alive: if True, pending timers also keep the run going, so hooks can drive a model whose network sits
        idle between events (kvsim.handoff). With no flow in the system the clock jumps to the next timer."""
        if until < self.now:
            raise ValueError(f"until {until} is before now {self.now}")
        while True:
            while self.timers and self.timers[0] <= self.now:
                heapq.heappop(self.timers)
            while self.cap_events and self.cap_events[0][0] <= self.now:
                _, link, c = self.cap_events.popleft()
                self.capacity[link] = c
            while self.pending and self.pending[0][0] <= self.now:
                f = heapq.heappop(self.pending)[2]
                if on_release:
                    on_release(f, self)
                    if self._cancelled and id(f) in self._cancelled:  # dropped while being released
                        continue
                self._check_path(f)
                self.active.append(f)
            if on_event:
                on_event(self)
            self.load = allocate(self.active, self.capacity) if self.active else [0.0] * len(self.capacity)
            if self.check:
                for link, (used, cap) in enumerate(zip(self.load, self.capacity, strict=True)):
                    assert used <= cap * (1 + 1e-9) + 1e-9, f"link {link} at {used} above capacity {cap}"
            # flows with an infinite rate, or nothing left, finish now; infinite-rate bits count in this bin
            done = [f for f in self.active if f.rate == math.inf or f.remaining <= EPS_BITS]
            if done:
                if self.sample_s:
                    for f in done:
                        if f.rate == math.inf and f.remaining > 0:
                            row = self._bin(int(self.now // self.sample_s))
                            for link in f.path:
                                row[link] += f.remaining
                self._complete(done, on_finish)
                continue
            for f in self.active:
                if f.rate > 0 and f.first_byte is None:
                    f.first_byte = self.now
            if not self.active and not self.pending and not (keep_alive and self.timers):
                return self.finished  # leftover timers and capacity events have nothing to act on
            t_next = until
            if self.timers:
                t_next = min(t_next, self.timers[0])
            if self.pending:
                t_next = min(t_next, self.pending[0][0])
            if self.cap_events:
                t_next = min(t_next, self.cap_events[0][0])
            for f in self.active:
                if f.rate > 0:
                    t_next = min(t_next, self.now + f.remaining / f.rate)
            if t_next == math.inf:
                if self.active:
                    raise RuntimeError(f"{len(self.active)} flows can never finish (zero rate, no future event)")
                return self.finished
            dt = t_next - self.now
            self._account(self.now, t_next)
            for f in self.active:
                if f.rate > 0:
                    f.remaining -= f.rate * dt
            self.now = t_next
            slack = CLOCK_ULPS * math.ulp(max(1.0, self.now))
            done = [f for f in self.active if f.remaining <= EPS_BITS or f.remaining <= f.rate * slack]
            if done:
                self._complete(done, on_finish)
            if self.now >= until:
                return self.finished

    def _complete(self, done, on_finish):
        ids = {id(f) for f in done}
        self.active = [f for f in self.active if id(f) not in ids]
        for f in done:  # mark every flow first, so each hook sees a consistent state
            f.remaining, f.finish = 0.0, self.now
            if f.first_byte is None:
                f.first_byte = self.now
            self.finished.append(f)
        if on_finish:
            for f in done:
                on_finish(f, self)
