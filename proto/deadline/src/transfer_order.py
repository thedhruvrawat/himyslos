"""Transfer order for SGLang 1b38828's Mooncake send queues (himyslos E5, D163 and D164).

Installed verbatim as python/sglang/srt/disaggregation/transfer_order.py by
proto/deadline/patches_1b38828/0006-transfer-order.patch; tests/test_transfer_order.py checks that the two copies
agree. Pure stdlib: readiness, room status, the failure call, the clock and the sleep are injected, so the queue logic
is tested on CPU without SGLang or torch.

Stock (mooncake/conn.py L466-L468 and L3377): each shard is a FIFO (`FastQueue`); its worker takes the head chunk and
blocks on that chunk's forward-completion event. `OrderedTransferQueue` is a drop-in for `FastQueue` (put, get, and
the None teardown sentinel, served after every chunk queued before it, as stock). One deque per room holds that room's
chunks in order; only each room's head is a candidate, so chunks of one request stay in order.
Orders (SGLANG_TRANSFER_ORDER):
- fifo: the global head by enqueue sequence, ready or not; the worker's stock synchronize() then blocks as before.
  This is stock order exactly, run through the patched path (D164 item 4).
- rfifo (E5b, D223): fifo among ready heads only: the earliest-enqueued ready head, with the readiness test the
  other non-fifo orders use. It skips a head that is not ready; with every head ready it is fifo's order.
- class: smallest request priority first (the client sends the class rank: short 0, long 1, very_long 2), FIFO within
  a class; no priority sorts last. The direction is fixed here and never follows SGLang's priority flags (D166 H1).
- srpt: least remaining request bytes first (request total minus pages already dequeued, so chunks not yet produced
  count).
- edf: earliest request deadline first (x-override-deadline, absolute Unix seconds); no deadline sorts last.
- mh: edf, plus Moore-Hodgson at each pick: walk the queued rooms in deadline order adding remaining bytes at the rate
  r; when one would land later than its deadline minus one decode step (SGLANG_TRANSFER_ORDER_DECODE_STEP_S, required
  for mh), fail the largest kept so far through the injected fail call (conclude_failure: mark the room Failed and
  tell decode) and go on. kvsim's mh with mh_compute_test=False. r is min(throttle, EWMA) with the throttle on (the
  throttle when no sample exists yet), else the EWMA; no failure before the first rate sample (D166 H3) unless
  SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS gives a prior.
- mh_opt (E5c, D249, D252) is mh with SGLANG_TRANSFER_ORDER_MH_RATE_BPS set: r is that fixed rate (the alone send
  rate, calibrated per testbed) instead of the EWMA. Order mh only, never with the throttle. The EWMA still runs and
  is logged in the send and window lines; nothing else changes. Unset, mh is exactly as before.
Non-fifo orders serve only ready heads (both events' query() is True, non-blocking), and a Failed room's head first,
so its chunks drain through the stock skip path. With no ready head the worker waits on the condition with a short
timeout (poll_s) and checks again; it never synchronizes on an unready chunk while another head is ready.

Throttle (SGLANG_TRANSFER_ORDER_THROTTLE_BPS, off by default): after a send of b bytes that started at t0, the worker
sleeps until t0 + b / rate before it concludes the chunk, so the queue's service rate is the throttle rate whenever
the real send is faster (a token bucket with no burst). The send that was slower than the throttle is logged as such.

Rate: the EWMA is smoothed bytes over smoothed send seconds, per send with alpha (default 0.2); this is the
implemented form, not DESIGN 12.4's 2 s half-life from 1.372 GB/s (D166). With no prior (the default) it starts at
the first sample. E5 v3 (D189 item 2): SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS seeds it with one pseudo-sample of one
second at that rate, so mh has a rate before the first send (0.477 GB/s, the loaded rate at compress 0.1 from E0), and
it stays online: each real send updates it as before.

Log lines (one per event, prefix TRANSFER_ORDER): pick, send (absolute t0 and t1), mh_fail, window (per log period
and at teardown: bytes, the span, busy and backlogged rates, the throttle-binding flag, polls, scan seconds, worker
CPU, picks without the arm's key).
"""

import heapq
import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

ORDERS = ("fifo", "class", "srpt", "edf", "mh", "rfifo")
ORDER_ENV = "SGLANG_TRANSFER_ORDER"  # default fifo
THROTTLE_ENV = "SGLANG_TRANSFER_ORDER_THROTTLE_BPS"  # bytes per second; unset, empty or 0 is off
ALPHA_ENV = "SGLANG_TRANSFER_ORDER_EWMA_ALPHA"  # default 0.2
POLL_ENV = "SGLANG_TRANSFER_ORDER_POLL_S"  # default 0.001
PERIOD_ENV = "SGLANG_TRANSFER_ORDER_LOG_PERIOD_S"  # default 10
STEP_ENV = "SGLANG_TRANSFER_ORDER_DECODE_STEP_S"  # mh only, required there: one decode step in seconds
EWMA_INIT_ENV = "SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS"  # optional prior of the rate EWMA, bytes per second (E5 v3)
MH_RATE_ENV = "SGLANG_TRANSFER_ORDER_MH_RATE_BPS"  # mh_opt (E5c): mh's fixed walk rate, bytes per second
LOG_PREFIX = "TRANSFER_ORDER"
BIND_TOL = 0.10  # throttle binding: busy rate within 10% of the throttle, ready-wait at most 10% of backlogged time
FAIL_PREFIX = "deadline_exceeded: transfer order mh"  # scorers match the 'deadline_exceeded' prefix

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    order: str = "fifo"
    throttle_bps: float | None = None
    alpha: float = 0.2
    poll_s: float = 0.001
    period_s: float = 10.0
    decode_step_s: float | None = None
    ewma_init_bps: float | None = None
    mh_rate_bps: float | None = None

    def __post_init__(self):
        if self.order not in ORDERS:
            raise ValueError(f"{ORDER_ENV} must be one of {ORDERS}, got {self.order!r}")
        if self.throttle_bps is not None and not (math.isfinite(self.throttle_bps) and self.throttle_bps > 0):
            raise ValueError(f"{THROTTLE_ENV} must be a positive finite number, got {self.throttle_bps!r}")
        if not 0 < self.alpha <= 1:
            raise ValueError(f"{ALPHA_ENV} must be in (0, 1], got {self.alpha!r}")
        if not self.poll_s > 0 or not self.period_s > 0:
            raise ValueError(f"{POLL_ENV} and {PERIOD_ENV} must be positive")
        if self.order == "mh" and self.decode_step_s is None:
            raise ValueError(f"order mh needs {STEP_ENV}")
        if self.decode_step_s is not None and not (math.isfinite(self.decode_step_s) and self.decode_step_s >= 0):
            raise ValueError(f"{STEP_ENV} must be a finite number >= 0, got {self.decode_step_s!r}")
        if self.ewma_init_bps is not None and not (math.isfinite(self.ewma_init_bps) and self.ewma_init_bps > 0):
            raise ValueError(f"{EWMA_INIT_ENV} must be a positive finite number, got {self.ewma_init_bps!r}")
        if self.mh_rate_bps is not None:
            if not (math.isfinite(self.mh_rate_bps) and self.mh_rate_bps > 0):
                raise ValueError(f"{MH_RATE_ENV} must be a positive finite number, got {self.mh_rate_bps!r}")
            if self.order != "mh":
                raise ValueError(f"{MH_RATE_ENV} is allowed only with order mh, got {self.order!r}")
            if self.throttle_bps is not None:
                raise ValueError(f"{MH_RATE_ENV} cannot be combined with {THROTTLE_ENV}")

    @classmethod
    def from_env(cls, environ=os.environ) -> "Config":
        """Raises ValueError on a bad value, so a mistyped arm fails start-up instead of running stock."""
        throttle = environ.get(THROTTLE_ENV, "").strip()
        throttle_bps = float(throttle) if throttle else None
        return cls(order=environ.get(ORDER_ENV, "fifo").strip().lower(),
                   throttle_bps=throttle_bps or None,
                   alpha=float(environ.get(ALPHA_ENV, "0.2")),
                   poll_s=float(environ.get(POLL_ENV, "0.001")),
                   period_s=float(environ.get(PERIOD_ENV, "10")),
                   decode_step_s=float(environ[STEP_ENV]) if environ.get(STEP_ENV, "").strip() else None,
                   ewma_init_bps=float(environ[EWMA_INIT_ENV]) if environ.get(EWMA_INIT_ENV, "").strip() else None,
                   mh_rate_bps=float(environ[MH_RATE_ENV]) if environ.get(MH_RATE_ENV, "").strip() else None)


def _fmt(x) -> str:
    return "nan" if x is None else f"{x:.6f}" if isinstance(x, float) else str(x)


def event_ready(ev) -> bool:
    """Non-blocking: None, or an event whose query() says its work is done. An event without query() counts as
    ready, and the worker's stock synchronize() then blocks on it as before (logged once)."""
    if ev is None:
        return True
    query = getattr(ev, "query", None)
    if query is None:
        if not getattr(event_ready, "_warned", False):
            event_ready._warned = True
            logger.warning(f"{LOG_PREFIX} event without query(); the worker blocks on it as stock")
        return True
    return bool(query())


def chunk_ready(chunk) -> bool:
    """A chunk may be read once its forward (wait_event) and its host-index copy (indices_event) are done."""
    return event_ready(chunk.wait_event) and event_ready(chunk.indices_event)


@dataclass
class RoomMeta:
    deadline: float | None
    class_key: float
    total_pages: int
    sent_pages: int = 0


class MetaTable:
    """Per-room order data, written by the scheduler thread (note) and read by the workers. Bounded, so rooms that
    fail before their last chunk do not grow it without limit."""

    def __init__(self, cap: int = 100_000):
        self._d: dict = {}
        self._cap = cap
        self._lock = threading.Lock()

    def note(self, room: int, *, deadline, priority, total_tokens: int, page_size: int) -> None:
        """Idempotent; the first call per room wins (send_kv_chunk calls it before every send). The class key is the
        request's priority as sent, smaller first, whatever SGLang's priority flags say."""
        with self._lock:
            if room in self._d:
                return
            if len(self._d) >= self._cap:
                self._d.pop(next(iter(self._d)))
            ck = math.inf if priority is None else float(priority)
            dl = None if deadline is None or not math.isfinite(float(deadline)) else float(deadline)
            self._d[room] = RoomMeta(dl, ck, max(0, -(-int(total_tokens) // max(1, int(page_size)))))

    def get(self, room: int):
        with self._lock:
            return self._d.get(room)

    def __len__(self) -> int:
        return len(self._d)

    def pop(self, room: int) -> None:
        with self._lock:
            self._d.pop(room, None)


class RateMeter:
    """Send rate: EWMA of bytes over EWMA of send seconds (a ratio of smoothed sums, so the fixed handshake of small
    chunks does not dominate), over sends with bytes > 0. Window sums feed the per-period summary line."""

    def __init__(self, alpha: float, now: float, init_bps: float | None = None):
        self.alpha = alpha
        self._b = self._s = None
        if init_bps is not None:  # one pseudo-sample: init_bps bytes over one second (E5 v3)
            self._b, self._s = float(init_bps), 1.0
        self.reset_window(now)

    def reset_window(self, now: float, cpu: float = 0.0) -> None:
        self.w_start, self.w_bytes, self.w_send_s, self.w_busy_s, self.w_sends = now, 0, 0.0, 0.0, 0
        self.w_first_t0 = self.w_last_t1 = None  # absolute (clock) start of the first and end of the last send
        self.w_polls, self.w_poll_s, self.w_scan_s, self.w_cpu0 = 0, 0.0, 0.0, cpu
        self.w_ready_wait_s, self.w_nokey = 0.0, 0  # gaps between slots while a chunk waited; picks without a key

    def add(self, nbytes: int, send_s: float, busy_s: float, t0_abs: float | None = None,
            t1_abs: float | None = None) -> None:
        if nbytes <= 0 or send_s <= 0:
            return
        if t0_abs is not None:
            self.w_first_t0 = t0_abs if self.w_first_t0 is None else self.w_first_t0
            self.w_last_t1 = t1_abs
        a = self.alpha
        self._b = nbytes if self._b is None else a * nbytes + (1 - a) * self._b
        self._s = send_s if self._s is None else a * send_s + (1 - a) * self._s
        self.w_bytes += nbytes
        self.w_send_s += send_s
        self.w_busy_s += busy_s
        self.w_sends += 1

    @property
    def ewma(self) -> float | None:
        return None if self._b is None else self._b / self._s


class OrderedTransferQueue:
    """Drop-in for FastQueue on one shard. put() runs on the scheduler thread; get() and after_send() on the shard's
    worker thread only (readiness queries and the fail call stay on the device-bound worker)."""

    def __init__(self, cfg: Config, *, page_bytes: int, meta: MetaTable, ready_fn=chunk_ready, failed_fn=None,
                 fail_fn=None, shard: int = 0, clock=time.time, perf=time.perf_counter, sleep=time.sleep,
                 log=None, cpu=time.thread_time):
        self.cfg, self.page_bytes, self.meta, self.shard = cfg, int(page_bytes), meta, shard
        self.ready_fn = ready_fn
        self.failed_fn = failed_fn or (lambda room: False)
        self.fail_fn = fail_fn or (lambda room, reason: None)
        self.clock, self.perf, self.sleep, self.cpu = clock, perf, sleep, cpu
        self.log = log or logger.info
        self.rate = RateMeter(cfg.alpha, perf(), cfg.ewma_init_bps)
        self._cpu_started = False  # thread_time is per thread: the window's CPU base is taken on the worker
        self._slot_end = None  # perf time the last send slot ended
        self._backlogged = False  # the last pick found a servable chunk at once (fifo: any chunk; else a ready head)
        self._rooms: dict = {}  # room -> deque of [seq, pages, chunk], in insertion order
        self._queued_pages: dict = {}
        self._seq = 0
        self._stops: deque = deque()  # sequence numbers of None sentinels, in order
        self._mh_failed: set = set()
        self._cond = threading.Condition()

    # ---- FastQueue interface
    def put(self, item) -> None:
        with self._cond:
            if item is None:
                self._stops.append(self._seq)  # stock: the sentinel waits behind what is queued before it
                self._seq += 1
            else:
                self._put(item)
            self._cond.notify()

    def _put(self, chunk) -> None:
        room, pages = chunk.room, len(chunk.prefill_kv_indices)
        q = self._rooms.setdefault(room, deque())
        requeue = getattr(chunk, "_himyslos_picked", None)
        if requeue is not None and self.cfg.order != "fifo":
            q.appendleft([requeue, pages, chunk])  # staging re-put: back to its room's front, original sequence
        else:
            q.append([self._seq, pages, chunk])  # fifo re-put goes to the tail, as stock
            self._seq += 1
        if requeue is not None:
            m = self.meta.get(room)
            if m is not None:
                m.sent_pages = max(0, m.sent_pages - pages)
            chunk._himyslos_picked = None
        self._queued_pages[room] = self._queued_pages.get(room, 0) + pages

    def _start_cpu(self) -> None:
        if not self._cpu_started:  # first call on the worker thread
            self._cpu_started = True
            self.rate.w_cpu0 = self.cpu()

    def get(self):
        self._start_cpu()
        waited = False
        while True:
            victims = []
            with self._cond:
                if self._stops and all(q[0][0] > self._stops[0] for q in self._rooms.values()):
                    self._stops.popleft()
                    self.summary()  # teardown: flush the last window
                    return None
                if not self._rooms:
                    waited = True
                    self._cond.wait()
                    continue
                if self.cfg.order == "fifo":
                    room = min(self._rooms, key=lambda r: self._rooms[r][0][0])
                    chunk, line = self._pop(room, ready=None)
                    self._backlogged = not waited
                    break
                t_scan = self.perf()
                if self.cfg.order == "mh":
                    victims = self._mh_victims()
                room, n_ready = (None, 0) if victims else self._best_ready()
                self.rate.w_scan_s += self.perf() - t_scan
                if not victims:
                    if room is not None:
                        chunk, line = self._pop(room, ready=n_ready)
                        self._backlogged = not waited
                        break
                    waited = True
                    t_wait = self.perf()
                    self._cond.wait(self.cfg.poll_s)
                    self.rate.w_polls += 1
                    self.rate.w_poll_s += self.perf() - t_wait
                    continue
            for room, rem, deadline, rate, late_room, t_late in victims:  # outside the lock: conclude_failure
                self._mh_failed.add(room)  # sends over ZMQ
                self.log(f"{LOG_PREFIX} mh_fail shard={self.shard} room={room} remaining={rem} "
                         f"deadline={_fmt(deadline)} rate={_fmt(rate)} step={_fmt(self.cfg.decode_step_s)} "
                         f"now={_fmt(self.clock())} late_room={late_room} t_late={_fmt(t_late)}")
                reason = f"{FAIL_PREFIX} (remaining {rem} B, deadline {_fmt(deadline)}, rate {_fmt(rate)} B/s)"
                self.fail_fn(room, reason)
        self.log(line)  # outside the lock, so put() never waits on log I/O
        return chunk

    # ---- order logic (callers hold the lock)
    def remaining_bytes(self, room: int) -> int:
        queued = self._queued_pages.get(room, 0)
        m = self.meta.get(room)
        pages = queued if m is None else max(m.total_pages - m.sent_pages, queued)
        return pages * self.page_bytes

    def _key(self, room: int) -> tuple:
        seq = self._rooms[room][0][0]
        if self.failed_fn(room):
            return (0, 0, seq)  # drain a Failed room's chunks first, through the stock skip path
        if self.cfg.order == "rfifo":
            return (1, seq)  # E5b: enqueue order among ready heads
        m = self.meta.get(room)
        if self.cfg.order == "class":
            return (1, math.inf if m is None else m.class_key, seq)
        if self.cfg.order == "srpt":
            return (1, self.remaining_bytes(room), seq)
        deadline = None if m is None else m.deadline
        return (1, math.inf if deadline is None else deadline, seq)  # edf, mh

    def _best_ready(self):
        ready = [r for r, q in self._rooms.items() if self.failed_fn(r) or self.ready_fn(q[0][2])]
        if not ready:
            return None, 0
        return min(ready, key=self._key), len(ready)

    def mh_rate(self):
        """mh_opt: the fixed rate. Else min(throttle, EWMA) with the throttle on (a throttle that does not bind is
        handled), else the EWMA."""
        if self.cfg.mh_rate_bps is not None:
            return self.cfg.mh_rate_bps
        ewma, throttle = self.rate.ewma, self.cfg.throttle_bps
        if throttle is None or ewma is None:
            return throttle if throttle is not None else ewma
        return min(throttle, ewma)

    def _mh_victims(self) -> list:
        """kvsim Scheme.moore_hodgson (mh_compute_test=False, decode_step = the configured step) over this shard's
        queued rooms. The worker is idle while it picks, so the walk starts at now."""
        rate = self.mh_rate()
        if rate is None:
            return []
        rooms = []
        for r, q in self._rooms.items():
            if r in self._mh_failed or self.failed_fn(r):
                continue
            m = self.meta.get(r)
            deadline = None if m is None else m.deadline
            rooms.append((math.inf if deadline is None else deadline, q[0][0], r, deadline))
        rooms.sort()
        t = self.clock()
        step = self.cfg.decode_step_s or 0.0
        kept, victims = [], []
        for _, _, r, deadline in rooms:
            rem = self.remaining_bytes(r)
            t += rem / rate
            heapq.heappush(kept, (-rem, self._rooms[r][0][0], r, deadline))  # kvsim's (-bits, rid) tie order
            if deadline is not None and t + step > deadline:
                t_late = t
                neg, _, victim, v_deadline = heapq.heappop(kept)
                t += neg / rate
                victims.append((victim, -neg, v_deadline, rate, r, t_late))
        return victims

    def _pop(self, room: int, ready) -> tuple:
        remaining = self.remaining_bytes(room)  # before this chunk leaves: it counts
        q = self._rooms[room]
        seq, pages, chunk = q.popleft()
        if not q:
            del self._rooms[room]
        self._queued_pages[room] -= pages
        if room not in self._rooms:  # a zero-page chunk can leave the count at 0 with chunks still queued
            self._queued_pages.pop(room)
        m = self.meta.get(room)
        if m is not None:
            m.sent_pages += pages
        chunk._himyslos_picked = seq
        if (self.cfg.order == "class" and (m is None or m.class_key == math.inf)) or (
                self.cfg.order in ("edf", "mh") and (m is None or m.deadline is None)):
            self.rate.w_nokey += 1  # the arm's key is missing: a preflight fails such a run (D166 H1)
        # A last chunk ends the room. A Failed room's later chunks are never queued (add_transfer_request returns
        # early), so its entries go once its queue is empty (fifo never reads failed_fn).
        if chunk.is_last_chunk or (room not in self._rooms and self.cfg.order != "fifo" and self.failed_fn(room)):
            self.meta.pop(room)
            self._mh_failed.discard(room)
        line = (f"{LOG_PREFIX} pick shard={self.shard} order={self.cfg.order} room={room} seq={seq} "
                f"bytes={pages * self.page_bytes} remaining={remaining} "
                f"deadline={_fmt(None if m is None else m.deadline)} "
                f"class={_fmt(None if m is None else m.class_key)} rate={_fmt(self.mh_rate())} "
                f"rooms={len(self._rooms)} ready={_fmt(ready)} "
                f"last={int(chunk.is_last_chunk)} now={_fmt(self.clock())} thread={threading.current_thread().name}")
        return chunk, line

    # ---- after each send (worker thread)
    def after_send(self, chunk, t0: float) -> None:
        """Called once per destination send of `chunk`, right after its ret check and before the chunk concludes:
        records the rate sample, paces to the throttle rate, logs the send and, once per period, the window."""
        self._start_cpu()
        nbytes = len(chunk.prefill_kv_indices) * self.page_bytes
        t1, t1_abs = self.perf(), self.clock()
        send_s = t1 - t0
        t0_abs = t1_abs - send_s  # t0 is stock's start_ts, taken after the event wait and the status check
        paced = 0.0
        if self.cfg.throttle_bps is not None and nbytes > 0:
            paced = max(0.0, t0 + nbytes / self.cfg.throttle_bps - t1)
            if paced > 0:
                self.sleep(paced)
        t2 = self.perf()  # the real end of the slot, sleep overshoot included
        if self._backlogged and self._slot_end is not None and t0 > self._slot_end:
            self.rate.w_ready_wait_s += t0 - self._slot_end  # idle between slots although a chunk was servable
        self._slot_end = t2
        self.rate.add(nbytes, send_s, t2 - t0, t0_abs, t1_abs + (t2 - t1))
        self.log(f"{LOG_PREFIX} send shard={self.shard} room={chunk.room} last={int(chunk.is_last_chunk)} "
                 f"bytes={nbytes} t0={t0_abs:.6f} t1={t1_abs:.6f} send_s={send_s:.6f} paced_s={paced:.6f} "
                 f"slot_s={t2 - t0:.6f} slower_than_throttle="
                 f"{int(self.cfg.throttle_bps is not None and nbytes > 0 and paced == 0)} "
                 f"ewma={_fmt(self.rate.ewma)} thread={threading.current_thread().name}")
        self.maybe_summary()

    def maybe_summary(self) -> None:
        if self.perf() - self.rate.w_start >= self.cfg.period_s:
            self.summary()

    def summary(self) -> None:
        """The window line (D166 N1). rate_span is bytes over the absolute span from the first send's start to the last
        slot's end, idle time included. rate_busy is bytes over the summed send slots. ready_wait_s sums the gaps
        between a slot's end and the next send's start when the next chunk was servable at once (fifo: any queued
        chunk, readiness unread; other orders: a ready head). binding = 1 when the throttle is on, rate_busy is
        within BIND_TOL of it, and ready_wait_s is at most BIND_TOL of (busy_s + ready_wait_s); idle time without a
        servable chunk does not count against it."""
        now, r, cpu = self.perf(), self.rate, self.cpu()
        wall = now - r.w_start
        span = None if r.w_first_t0 is None else r.w_last_t1 - r.w_first_t0
        rate_busy = r.w_bytes / r.w_busy_s if r.w_busy_s > 0 else None
        backlog_s = r.w_busy_s + r.w_ready_wait_s
        binding = None
        if self.cfg.throttle_bps is not None and rate_busy is not None:
            binding = int(abs(rate_busy / self.cfg.throttle_bps - 1) <= BIND_TOL
                          and r.w_ready_wait_s <= BIND_TOL * backlog_s)
        self.log(f"{LOG_PREFIX} window shard={self.shard} wall_s={wall:.3f} sends={r.w_sends} bytes={r.w_bytes} "
                 f"send_s={r.w_send_s:.6f} busy_s={r.w_busy_s:.6f} first_t0={_fmt(r.w_first_t0)} "
                 f"last_t1={_fmt(r.w_last_t1)} span_s={_fmt(span)} "
                 f"rate_span={_fmt(r.w_bytes / span if span else None)} "
                 f"rate_send={_fmt(r.w_bytes / r.w_send_s if r.w_send_s > 0 else None)} "
                 f"rate_busy={_fmt(rate_busy)} ready_wait_s={r.w_ready_wait_s:.6f} "
                 f"rate_backlog={_fmt(r.w_bytes / backlog_s if backlog_s > 0 else None)} binding={_fmt(binding)} "
                 f"rate_wall={_fmt(r.w_bytes / wall if wall > 0 else None)} ewma={_fmt(r.ewma)} "
                 f"throttle={_fmt(self.cfg.throttle_bps)} polls={r.w_polls} poll_s={r.w_poll_s:.6f} "
                 f"scan_s={r.w_scan_s:.6f} cpu_s={cpu - r.w_cpu0:.6f} meta={len(self.meta)} "
                 f"mh_failed={len(self._mh_failed)} nokey={r.w_nokey} now={_fmt(self.clock())}")
        r.reset_window(now, cpu)
