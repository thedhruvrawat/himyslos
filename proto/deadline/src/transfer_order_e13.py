"""Transfer order for SGLang 1b38828's Mooncake send queues (himyslos E5, D163 and D164), with E9's serve-late arms
and E13's never-drop orders.

E13 (D487; docs/explore/HOT_FIRST_DESIGN.md section 2 for the rule and section 4 for this patch). This file is a copy of
proto/deadline/src/transfer_order_e9.py (sha256 c5217897...2a03). Every E9 order keeps its picks, failures and log
lines; tests/test_transfer_order_e13.py checks that on seeded streams. Three additions, none of which calls fail_fn:
- hot_first: needs SGLANG_TRANSFER_ORDER_DECODE_STEP_S (delta) and SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS (so the rate is
  never None); refuses MH_RATE_BPS and THROTTLE_BPS. Once per pick: r = the RateMeter EWMA, Q = remaining bytes of
  every queued, not Failed room of the shard (ready or not), now = clock(). Per ready head with deadline d and class
  budget B: no d or B: (5, seq); past the cap (now + delta > d + CAP_K B): (1, cap, seq); else p = max(b, 1) / r,
  f = now + p + delta, W = max(0, Q - b) / r, h = (V(f) - V(f + W)) / p with V(t) = 1 if t <= d else
  exp(-(t - d) / (TAU_MULT B)); h > 0: (2, -h, seq); f <= d: (3, d, seq); else (4, (f - d) / B, seq).
- srpt_cap: needs DECODE_STEP_S; reads no rate. No d or B: (5, seq); past the cap: (1, cap, seq); else
  (2, remaining bytes, seq).
- mh_scav on the EWMA (D490 B3): SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS without MH_RATE_BPS; the walk then reads
  mh_rate(), the EWMA. It refuses neither rate. With both set (E9's mh_reorder form, demote_ropt; D498) the fixed rate
  takes precedence in mh_rate(), as in E9, and the EWMA is only logged. The background order mh needs the fixed rate.
- mh_scav's background orders least_late (Cascade's late order; D492 Q2: raw seconds of lateness, (now - d, seq),
  now read once per pick) and edf (Niyama's late order: (d, seq)); no deadline sorts last; any SCAV_G.
Failed rooms drain first under every order ((0, 0, seq)).
Audit fields (HOT_FIRST_DESIGN 4(d), D492 Q4), appended after every other field of the pick line:
- hot_first: ` tier= h= W= r= d= B= b= Q= key_now= failed= key= alt= alt_room= alt_seq= alt_d= alt_B= alt_b=
  alt_failed= nready= pick_s= ready_ids=`;
- srpt_cap: ` tier= d= B= b= Q= key_now= failed= key= alt= alt_room= alt_seq= alt_d= alt_B= alt_b= alt_failed=
  nready= pick_s= ready_ids=`; failed (D498 N4) is the picked room's Failed state, logged, never inferred;
- mh_scav (every background order and G), after E9's ` bg= kept_ready=`: ` key_now= d= failed= key= alt= alt_room=
  alt_seq= alt_d= alt_class= alt_b= alt_bg= alt_failed= nready= pick_s= ready_ids=`;
- fifo (D493 W2, W14): ` nready= pick_s=`; nready counts the heads whose events are done at the pick (a non-blocking
  scan; the pick itself is stock FIFO, unchanged). fifo_late and fifo_mh lines are unchanged.
ready_ids (D494 N7) lists the scan's candidates (ready heads and Failed rooms) by room id, comma-joined, or none.
key is the picked key and alt the runner-up's (the designer's alt_key); nready is the scan's ready-head count (equal
to E9's ready= on the non-fifo orders).
The alt_* fields are the runner-up's key inputs (D493 W8); they share key_now, Q and r with the pick.
tier 0 is a Failed room's drain. key_now is the clock read once for the pick's keys (the line's own now= is read
later, when the line is built). alt is the smallest key among the other ready candidates of that scan, written as the
tuple's elements joined by commas (repr floats), or none. pick_s is the scan that chose the pick (readiness queries
and keys). The other orders' lines are unchanged; their scan time stays in the window line's scan_s.

E9 alternative S (DESIGN_ENGINE_SHED "E9 alternative S", S.2 and S.7; D334). Proof of concept, not yet reviewed.
This file is E5's module (proto/deadline/src/transfer_order.py at its E5c hash d3180c11) plus the orders mh_scav and
edf_late. It is installed as python/sglang/srt/disaggregation/transfer_order.py by
proto/deadline/patches_1b38828_e9/0006-transfer-order-e9.patch; tests/test_transfer_order_e9.py checks the copy and
that fifo, rfifo, class, srpt, edf, mh and mh_opt run exactly as in E5's module on seeded streams. Pure stdlib:
readiness, room status, the failure call, the clock and the sleep are injected, so the queue logic is tested on CPU
without SGLang or torch.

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
E9 (S.2, S.7):
- mh_scav: mh_opt's walk, rate (SGLANG_TRANSFER_ORDER_MH_RATE_BPS, required) and victim rule, but a victim is never
  failed at the walk. It moves for good to a background class (logged `scav`), whose heads sort after every kept
  room's ready head and after Failed rooms' drain, so it is sent only when no kept room has a ready head; a started
  chunk runs to its end; it is never promoted. Background rooms are ordered among themselves by one function,
  `_bg_key`, chosen by SGLANG_TRANSFER_ORDER_SCAV_ORDER (D334's candidates):
  arrival (a): oldest arrival first, arrival = deadline - class budget;
  cap (b): earliest cap first, cap = deadline + G x class budget (Jackson's rule on the caps);
  srpt (c): fewest remaining bytes first;
  mh (d): Moore-Hodgson over the caps at the fixed rate, the walk starting after every kept room's remaining bytes;
          its victims are sent after the others (never failed before their cap); recomputed at each pick.
  Ties go to the head's enqueue sequence.
- The cap (both arms): at each pick, before the walk, any queued room of this shard (kept or background) that is
  not Failed is failed when now + decode_step > deadline + G x budget, through the injected fail call, with an
  mh_fail line ending kind=cap (mh_scav) or kind=late (edf_late, G = 0) and a reason starting with FAIL_PREFIX.
  G is SGLANG_TRANSFER_ORDER_SCAV_G for mh_scav (1, 2 or inf, required) and 0 for edf_late. G = inf is the arm
  mh_reorder (D336 I1): no cap, so the module never fails a request. The orders cap and mh are undefined without a
  cap and are refused at G = inf; run_e5.sh's mh_reorder then runs arrival (D336 ruling 3). The budget comes from the
  room's class rank through RANK_BUDGET, the slices' class table (make_slice.CLASSES; a test pins it). A room with
  no deadline is never capped; under mh_scav a room with no class rank is never capped either (and counts nokey).
- edf_late: edf's key and pick, plus the cap at G = 0 (kind=late). No walk, no background, no rate.
- fifo_late (E9 amendment A1, D343): fifo's pick exactly (the global head by enqueue sequence, ready or not; a re-put
  goes to the tail), plus the same late scan at G = 0 before each pick (kind=late): a room past its deadline minus one
  decode step is failed, so a request already late at prefill end is dropped at its first pick, and one that becomes
  late while queued at the first pick after that. Late shedding.
- fifo_mh (D344): fifo's pick exactly, plus mh_opt's walk before each pick (EDF order over the queued rooms at the
  fixed rate SGLANG_TRANSFER_ORDER_MH_RATE_BPS, required; the same victim rule, mh_fail line and reason, no kind=):
  FIFO send order with mh_opt's drop rule. Predictive shedding without order.
- No abort cancels a chunk already in flight, under any order.
- The background wait (D336 I3; mh_scav only): a shard has one worker, so a background chunk is in flight from its
  pick (bg_t0) until the worker's next get() call (bg_t1). At that pick no kept head was ready, else a kept head would
  have gone first. So the kept heads that are ready at the first readiness scan after bg_t1 are exactly those that
  became ready while it was in flight (or in the microseconds before that scan). Each of them, when picked, logs
  `bgwait shard= room= seq= bg_room= bg_t0= bg_t1= head= wait_ub_s= now=` just before its pick line: head is when
  that chunk became its room's head, and wait_ub_s = bg_t1 - max(bg_t0, head), an upper bound on how long it was
  ready while the background chunk was in flight (readiness is only seen at a scan; the lower bound is 0). Every
  other kept pick waited 0 behind a background chunk and logs nothing. A staging re-put that returns a chunk to its
  room's front keeps the room's head time if one is held, else takes the re-put time. The held time was set for the
  next chunk when the re-put chunk was popped, so that chunk's wait_ub_s can be slightly small; re-puts are rare.
- Pick-line fields (S.7 v0.4; mh_scav only, appended at the end): `bg=0|1` (1 when the picked room is in the
  background set and not Failed) and `kept_ready=N` (kept, not Failed rooms of the shard with a ready head, counted in
  the scan that chose the pick). A Failed room's drain picks carry bg=0.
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

ORDERS = ("fifo", "class", "srpt", "edf", "mh", "rfifo", "mh_scav", "edf_late", "fifo_late", "fifo_mh", "hot_first",
          "srpt_cap")
CAP_ORDERS = ("hot_first", "srpt_cap")  # E13: the never-drop cap tier
AUDIT_ORDERS = CAP_ORDERS + ("mh_scav",)  # E13: pick lines carry the audit fields (HOT_FIRST_DESIGN 4(d))
CAP_K = 2.0  # E13 cap c = d + CAP_K x budget (E9's G = 2; HOT_FIRST_DESIGN section 2)
TAU_MULT = 1.0  # hot_first value decay tau = TAU_MULT x budget; 1 is the frozen rule, tests set it near 0 (section 2.2)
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
SCAV_ORDER_ENV = "SGLANG_TRANSFER_ORDER_SCAV_ORDER"  # mh_scav only, required: the background order (D334)
SCAV_G_ENV = "SGLANG_TRANSFER_ORDER_SCAV_G"  # mh_scav only, required: the cap in class budgets, 1, 2 or inf (D336)
SCAV_ORDERS = ("arrival", "cap", "srpt", "mh", "least_late", "edf")  # D334 (a) to (d); E13 Cascade's and Niyama's
SCAV_GS = (1.0, 2.0, math.inf)  # inf: mh_reorder (D336 I1), no cap, the module never fails a request
# class rank (the client's priority: short 0, long 1, very_long 2) -> budget in seconds; make_slice.CLASSES (S.2)
RANK_BUDGET = {0: 2.0, 1: 6.0, 2: 10.0}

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
    scav_order: str | None = None
    scav_g: float | None = None

    def __post_init__(self):
        if self.order not in ORDERS:
            raise ValueError(f"{ORDER_ENV} must be one of {ORDERS}, got {self.order!r}")
        if self.throttle_bps is not None and not (math.isfinite(self.throttle_bps) and self.throttle_bps > 0):
            raise ValueError(f"{THROTTLE_ENV} must be a positive finite number, got {self.throttle_bps!r}")
        if not 0 < self.alpha <= 1:
            raise ValueError(f"{ALPHA_ENV} must be in (0, 1], got {self.alpha!r}")
        if not self.poll_s > 0 or not self.period_s > 0:
            raise ValueError(f"{POLL_ENV} and {PERIOD_ENV} must be positive")
        if (self.order in ("mh", "mh_scav", "edf_late", "fifo_late", "fifo_mh") + CAP_ORDERS
                and self.decode_step_s is None):
            raise ValueError(f"order {self.order} needs {STEP_ENV}")
        if self.decode_step_s is not None and not (math.isfinite(self.decode_step_s) and self.decode_step_s >= 0):
            raise ValueError(f"{STEP_ENV} must be a finite number >= 0, got {self.decode_step_s!r}")
        if self.ewma_init_bps is not None and not (math.isfinite(self.ewma_init_bps) and self.ewma_init_bps > 0):
            raise ValueError(f"{EWMA_INIT_ENV} must be a positive finite number, got {self.ewma_init_bps!r}")
        if self.mh_rate_bps is not None:
            if not (math.isfinite(self.mh_rate_bps) and self.mh_rate_bps > 0):
                raise ValueError(f"{MH_RATE_ENV} must be a positive finite number, got {self.mh_rate_bps!r}")
            if self.order not in ("mh", "mh_scav", "fifo_mh"):
                raise ValueError(f"{MH_RATE_ENV} is allowed only with order mh, mh_scav or fifo_mh, got {self.order!r}")
            if self.throttle_bps is not None:
                raise ValueError(f"{MH_RATE_ENV} cannot be combined with {THROTTLE_ENV}")
        if self.order == "fifo_mh" and self.mh_rate_bps is None:
            raise ValueError(f"order fifo_mh needs {MH_RATE_ENV} (D344)")
        if self.order == "mh_scav":
            if self.mh_rate_bps is None and self.ewma_init_bps is None:  # E13 (D490 B3, D498): a rate source
                raise ValueError(f"order mh_scav needs {MH_RATE_ENV} (S.7) or {EWMA_INIT_ENV} (E13)")
            if self.scav_order == "mh" and self.mh_rate_bps is None:
                raise ValueError(f"{SCAV_ORDER_ENV}=mh needs {MH_RATE_ENV} (its walk reads the fixed rate)")
            if self.scav_order not in SCAV_ORDERS:
                raise ValueError(f"order mh_scav needs {SCAV_ORDER_ENV} in {SCAV_ORDERS}, got {self.scav_order!r}")
            if self.scav_g not in SCAV_GS:
                raise ValueError(f"order mh_scav needs {SCAV_G_ENV} in (1, 2, inf), got {self.scav_g!r}")
            if self.scav_g == math.inf and self.scav_order in ("cap", "mh"):
                raise ValueError(f"{SCAV_ORDER_ENV}={self.scav_order} is undefined without a cap ({SCAV_G_ENV}=inf): "
                                 "mh_reorder uses arrival then (D336 ruling 3)")
        elif self.scav_order is not None or self.scav_g is not None:
            raise ValueError(f"{SCAV_ORDER_ENV} and {SCAV_G_ENV} are for order mh_scav only, got {self.order!r}")
        if self.order == "hot_first" and self.ewma_init_bps is None:
            raise ValueError(f"order hot_first needs {EWMA_INIT_ENV} (HOT_FIRST_DESIGN section 4)")
        if self.order in ("edf_late", "fifo_late", "fifo_mh", "mh_scav") + CAP_ORDERS and self.throttle_bps is not None:
            raise ValueError(f"order {self.order} cannot run with {THROTTLE_ENV}")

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
                   mh_rate_bps=float(environ[MH_RATE_ENV]) if environ.get(MH_RATE_ENV, "").strip() else None,
                   scav_order=environ[SCAV_ORDER_ENV].strip().lower() if environ.get(SCAV_ORDER_ENV, "").strip()
                   else None,
                   scav_g=float(environ[SCAV_G_ENV]) if environ.get(SCAV_G_ENV, "").strip() else None)


def _fmt(x) -> str:
    return "nan" if x is None else f"{x:.6f}" if isinstance(x, float) else str(x)


def _full(x) -> str:
    """E13 pick fields: repr precision (h can be 1e-5 or smaller), nan for None."""
    return "nan" if x is None else repr(float(x))


def _key_str(key) -> str:
    """E13 audit: a key tuple as its elements joined by commas (repr floats), or none."""
    return "none" if key is None else ",".join(repr(float(x)) if isinstance(x, float) else str(x) for x in key)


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
        self._scav: set = set()  # mh_scav: rooms moved for good to the background class
        self._bg_late: set = set()  # mh_scav, background order mh: this pick's second-walk victims
        self._pending: list = []  # scav lines, logged outside the lock before the next pick line
        self._head_t: dict = {}  # mh_scav: room -> clock() when its current head became head (I3)
        self._bg_pick = None  # mh_scav: (room, clock()) of the last pick when it was a background chunk (I3)
        self._bg_end = None  # mh_scav: (room, bg_t0, bg_t1) until the first readiness scan after bg_t1 (I3)
        self._bg_wait: dict = {}  # mh_scav: (room, seq) of kept heads ready at that scan -> (room, bg_t0, bg_t1, head)
        self._ready: list = []  # the rooms with a ready head at the last scan (_best_ready)
        self._now = self._r = self._q = None  # E13: per-pick clock, rate and queued bytes (_pick_context)
        self._alt = self._alt_room = None  # E13: the smallest other ready key of the last scan, and its room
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
        if self.cfg.order == "mh_scav" and (not q or room not in self._head_t):
            self._head_t[room] = self.clock()  # I3: this chunk becomes the head (a re-put keeps a held time)
        requeue = getattr(chunk, "_himyslos_picked", None)
        if requeue is not None and self.cfg.order not in ("fifo", "fifo_late", "fifo_mh"):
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
        if self._bg_pick is not None:  # I3: the background chunk picked last was in flight until now
            self._bg_end, self._bg_pick = self._bg_pick + (self.clock(),), None
        while True:
            victims, caps = [], []
            with self._cond:
                if self._stops and all(q[0][0] > self._stops[0] for q in self._rooms.values()):
                    self._stops.popleft()
                    self.summary()  # teardown: flush the last window
                    return None
                if not self._rooms:
                    waited = True
                    self._cond.wait()
                    continue
                if self.cfg.order == "fifo" or (
                        self.cfg.order == "fifo_late" and not (caps := self._cap_victims())) or (
                        self.cfg.order == "fifo_mh" and not (victims := self._mh_victims())):
                    t_fifo = self.perf()
                    room = min(self._rooms, key=lambda r: self._rooms[r][0][0])
                    tags = ""
                    if self.cfg.order == "fifo":  # E13 (D493 W2, W14): ready depth and pick time; the pick is unchanged
                        n_ready = sum(1 for q in self._rooms.values() if self.ready_fn(q[0][2]))
                        tags = f" nready={n_ready} pick_s={self.perf() - t_fifo:.6f}"
                    chunk, line = self._pop(room, ready=None)
                    line += tags
                    self._backlogged = not waited
                    break
                t_scan = self.perf()
                if self.cfg.order in ("mh_scav", "edf_late"):
                    caps = self._cap_victims()  # S.7: the cap scan first
                    if not caps and self.cfg.order == "mh_scav":
                        self._scavenge()
                if self.cfg.order == "mh":
                    victims = self._mh_victims()
                if self.cfg.order in AUDIT_ORDERS:
                    self._pick_context()  # E13: now, r and Q once per pick
                room, n_ready = (None, 0) if victims or caps else self._best_ready()
                if self._bg_end is not None and not (victims or caps):
                    self._capture_bgwait()  # I3: the first readiness scan after a background chunk
                scan_s = self.perf() - t_scan
                self.rate.w_scan_s += scan_s
                if not victims and not caps:
                    if room is not None:
                        tags = ""
                        if self.cfg.order in CAP_ORDERS:  # E13: appended, so the other orders' lines stay identical
                            tags = (self._cap_tags(room) + f" nready={n_ready} pick_s={scan_s:.6f}"
                                    + self._ready_ids())
                        if self.cfg.order == "mh_scav":
                            self._note_bgwait(room)
                            tags = (f" bg={int(room in self._scav and not self.failed_fn(room))} kept_ready="
                                    f"{sum(r not in self._scav and not self.failed_fn(r) for r in self._ready)}"
                                    f" key_now={_full(self._now)} d={_full(self._deadline_of(room))}"
                                    f" failed={int(bool(self.failed_fn(room)))}"
                                    f" key={_key_str(self._key(room))} alt={_key_str(self._alt)}"
                                    + self._alt_fields()
                                    + f" nready={n_ready} pick_s={scan_s:.6f}"
                                    + self._ready_ids())  # E13 audit fields, appended
                        chunk, line = self._pop(room, ready=n_ready)
                        line += tags  # S.7 v0.4: mh_scav's pick lines only, so the other orders stay identical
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
            self._flush_pending()
            for room, rem, deadline, cap, g in caps:  # outside the lock, as mh's failures
                kind = "late" if self.cfg.order in ("edf_late", "fifo_late") else "cap"
                self.log(f"{LOG_PREFIX} mh_fail shard={self.shard} room={room} order={self.cfg.order} "
                         f"remaining={rem} deadline={_fmt(deadline)} cap={_fmt(cap)} g={_fmt(g)} "
                         f"step={_fmt(self.cfg.decode_step_s)} now={_fmt(self.clock())} kind={kind}")
                self.fail_fn(room, f"{FAIL_PREFIX} {kind} (remaining {rem} B, deadline {_fmt(deadline)}, "
                                   f"cap {_fmt(cap)})")
        self._flush_pending()
        self.log(line)  # outside the lock, so put() never waits on log I/O
        return chunk

    def _flush_pending(self) -> None:
        if self._pending:
            lines, self._pending = self._pending, []
            for x in lines:
                self.log(x)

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
        if room in self._scav:
            return (2,) + self._bg_key(room, seq)  # mh_scav: the background class, after every kept head
        m = self.meta.get(room)
        if self.cfg.order == "class":
            return (1, math.inf if m is None else m.class_key, seq)
        if self.cfg.order == "srpt":
            return (1, self.remaining_bytes(room), seq)
        if self.cfg.order in CAP_ORDERS:
            return self._cap_key(room, m, seq)[0]
        deadline = None if m is None else m.deadline
        return (1, math.inf if deadline is None else deadline, seq)  # edf, mh, mh_scav's kept rooms, edf_late

    def _best_ready(self):
        ready = [r for r, q in self._rooms.items() if self.failed_fn(r) or self.ready_fn(q[0][2])]
        self._ready = ready
        if not ready:
            return None, 0
        if self.cfg.order in AUDIT_ORDERS:  # E13: the pick and the smallest other key (keys are unique: seq), O(n)
            two = heapq.nsmallest(2, ((self._key(r), i) for i, r in enumerate(ready)))
            self._alt = two[1][0] if len(two) > 1 else None
            self._alt_room = ready[two[1][1]] if len(two) > 1 else None
            return ready[two[0][1]], len(ready)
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
            if r in self._mh_failed or r in self._scav or self.failed_fn(r):  # _scav is empty outside mh_scav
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

    # ---- E9 (S.2, S.7): the cap, the background class and its order
    def _budget(self, m) -> float | None:
        if m is None or not math.isfinite(m.class_key):
            return None
        return RANK_BUDGET.get(int(m.class_key)) if m.class_key == int(m.class_key) else None

    def _cap_of(self, m) -> float | None:
        """deadline + G x budget; G = 0 for edf_late. None when the room has no deadline, or (G > 0) no budget."""
        if m is None or m.deadline is None:
            return None
        g = 0.0 if self.cfg.order in ("edf_late", "fifo_late") else self.cfg.scav_g
        if g == 0:
            return m.deadline
        b = self._budget(m)
        return None if b is None else m.deadline + g * b

    def _cap_victims(self) -> list:
        """Queued rooms of this shard, kept or background, not Failed, with now + step past their cap."""
        now, step = self.clock(), self.cfg.decode_step_s or 0.0
        out = []
        for r in self._rooms:
            if r in self._mh_failed or self.failed_fn(r):
                continue
            m = self.meta.get(r)
            cap = self._cap_of(m)
            if cap is not None and now + step > cap:
                out.append((r, self.remaining_bytes(r), m.deadline, cap,
                            0.0 if self.cfg.order in ("edf_late", "fifo_late") else self.cfg.scav_g))
        for r, *_ in out:
            self._mh_failed.add(r)
            self._scav.discard(r)
        return out

    def _scavenge(self) -> None:
        """mh_opt's walk over the kept rooms; each victim moves to the background for good (never failed here)."""
        for victim, rem, deadline, rate, late_room, t_late in self._mh_victims():
            self._scav.add(victim)
            self._pending.append(f"{LOG_PREFIX} scav shard={self.shard} room={victim} remaining={rem} "
                                 f"deadline={_fmt(deadline)} rate={_fmt(rate)} now={_fmt(self.clock())} "
                                 f"late_room={late_room} t_late={_fmt(t_late)} bg={self.cfg.scav_order}")
        self._scav &= set(self._rooms) | {r for r in self._scav if self.meta.get(r) is not None}
        if self.cfg.scav_order == "mh":
            self._bg_walk()

    def _bg_walk(self) -> None:
        """Background order (d): Moore-Hodgson over the background rooms' caps at the fixed rate, starting after every
        kept room's remaining bytes (the background is served only behind them). Victims are sent last."""
        rate, step = self.cfg.mh_rate_bps, self.cfg.decode_step_s or 0.0
        t = self.clock() + sum(self.remaining_bytes(r) for r in self._rooms
                               if r not in self._scav and not self.failed_fn(r)) / rate
        rooms = []
        for r in self._scav:
            if r not in self._rooms or self.failed_fn(r):
                continue
            cap = self._cap_of(self.meta.get(r))
            rooms.append((math.inf if cap is None else cap, self._rooms[r][0][0], r, cap))
        rooms.sort()
        kept, late = [], set()
        for _, seq, r, cap in rooms:
            rem = self.remaining_bytes(r)
            t += rem / rate
            heapq.heappush(kept, (-rem, seq, r))
            if cap is not None and t + step > cap:
                neg, _, victim = heapq.heappop(kept)
                t += neg / rate
                late.add(victim)
        self._bg_late = late

    def _bg_key(self, room: int, seq: int) -> tuple:
        """The background order: one function, chosen by SGLANG_TRANSFER_ORDER_SCAV_ORDER (D334 (a) to (d))."""
        m = self.meta.get(room)
        order = self.cfg.scav_order
        if order == "srpt":
            return (self.remaining_bytes(room), seq)
        cap = self._cap_of(m)
        if order == "cap":
            return (math.inf if cap is None else cap, seq)
        if order == "mh":
            return (int(room in self._bg_late), math.inf if cap is None else cap, seq)
        if order == "least_late":  # E13 (Cascade's late order, D492 Q2): least lateness in seconds first
            return (math.inf if m is None or m.deadline is None else self._now - m.deadline, seq)
        if order == "edf":  # E13 (Niyama's late order): earliest deadline first
            return (math.inf if m is None or m.deadline is None else m.deadline, seq)
        b = self._budget(m)  # arrival: deadline - budget
        return (math.inf if m is None or m.deadline is None or b is None else m.deadline - b, seq)

    # ---- E13: hot_first and srpt_cap (HOT_FIRST_DESIGN section 4); callers hold the lock
    def _pick_context(self) -> None:
        """Once per pick: now; for hot_first the rate r; for hot_first and srpt_cap Q, the remaining bytes of every
        queued, not Failed room of this shard, ready or not (O(n))."""
        self._now, self._alt, self._alt_room = self.clock(), None, None
        if self.cfg.order == "hot_first":
            self._r = self.rate.ewma  # never None: hot_first requires the EWMA prior
        if self.cfg.order in CAP_ORDERS:
            self._q = sum(self.remaining_bytes(r) for r in self._rooms if not self.failed_fn(r))

    def _cap_key(self, room: int, m, seq: int) -> tuple:
        """(key, h, W) of a ready head under hot_first or srpt_cap; h and W are None where the tier does not use them.
        Never fails a room."""
        b = self._budget(m)
        if m is None or m.deadline is None or b is None:
            return (5, seq), None, None
        d, step = m.deadline, self.cfg.decode_step_s
        cap = d + CAP_K * b
        if self._now + step > cap:
            return (1, cap, seq), None, None
        rem = self.remaining_bytes(room)
        if self.cfg.order == "srpt_cap":
            return (2, rem, seq), None, None
        r, tau = self._r, TAU_MULT * b
        p = max(rem, 1) / r
        f = self._now + p + step
        w = max(0, self._q - rem) / r

        def value(t):
            return 1.0 if t <= d else math.exp(-(t - d) / tau)

        h = (value(f) - value(f + w)) / p
        if h > 0:
            return (2, -h, seq), h, w
        if f <= d:
            return (3, d, seq), h, w
        return (4, (f - d) / b, seq), h, w

    def _cap_tags(self, room: int) -> str:
        """The picked room's tier (0: a Failed room's drain), its key's inputs (d, B, b, Q, key_now; for hot_first
        also h, W and r) and alt, the smallest key among the other ready candidates. Full precision, for the audit."""
        m = self.meta.get(room)
        if self.failed_fn(room):
            key, h, w = (0, 0, self._rooms[room][0][0]), None, None
        else:
            key, h, w = self._cap_key(room, m, self._rooms[room][0][0])
        tier = key[0]
        inputs = (f" d={_full(None if m is None else m.deadline)} B={_full(self._budget(m))} "
                  f"b={self.remaining_bytes(room)} Q={self._q} key_now={_full(self._now)} "
                  f"failed={int(bool(self.failed_fn(room)))} key={_key_str(key)} "
                  f"alt={_key_str(self._alt)}" + self._alt_fields())
        if self.cfg.order == "srpt_cap":
            return f" tier={tier}" + inputs
        return f" tier={tier} h={_full(h)} W={_full(w)} r={_full(self._r)}" + inputs

    def _ready_ids(self) -> str:
        """D494 N7: the scan's candidates (rooms whose head is ready, or Failed), in scan order, or none."""
        return " ready_ids=" + (",".join(str(r) for r in self._ready) if self._ready else "none")

    def _deadline_of(self, room: int):
        m = self.meta.get(room)
        return None if m is None else m.deadline

    def _alt_fields(self) -> str:
        """D493 W8: the runner-up's key inputs (the room behind alt), so an auditor can recompute alt independently:
        hot_first and srpt_cap ` alt_room= alt_seq= alt_d= alt_B= alt_b= alt_failed=`; mh_scav ` alt_room= alt_seq=
        alt_d= alt_class= alt_b= alt_bg= alt_failed=`. Every field is none when there is no other ready head."""
        mh = self.cfg.order == "mh_scav"
        names = ("alt_room", "alt_seq", "alt_d", "alt_class" if mh else "alt_B", "alt_b") + (
            ("alt_bg", "alt_failed") if mh else ("alt_failed",))
        r = self._alt_room
        if r is None:
            return "".join(f" {k}=none" for k in names)
        m, failed = self.meta.get(r), int(bool(self.failed_fn(r)))
        vals = [r, self._rooms[r][0][0], _full(None if m is None else m.deadline),
                _full(None if m is None else m.class_key) if mh else _full(self._budget(m)), self.remaining_bytes(r)]
        vals += [int(r in self._scav and not failed), failed] if mh else [failed]
        return "".join(f" {k}={v}" for k, v in zip(names, vals, strict=True))

    def _capture_bgwait(self) -> None:
        """I3 (lock held): the kept heads ready at the first scan after a background chunk's bg_t1."""
        bg_room, t0, t1 = self._bg_end
        self._bg_end = None
        self._bg_wait = {(r, self._rooms[r][0][0]): (bg_room, t0, t1, self._head_t.get(r, t0)) for r in self._ready
                         if r not in self._scav and not self.failed_fn(r)}

    def _note_bgwait(self, room: int) -> None:
        """I3, before the pick of `room` (lock held): its bgwait line if it is a kept head captured after a background
        chunk; a background pick starts its own interval."""
        seq = self._rooms[room][0][0]
        w = self._bg_wait.pop((room, seq), None)
        if room in self._scav and not self.failed_fn(room):
            self._bg_wait = {}  # every captured kept head still ready went first; the rest are left behind
            self._bg_pick = (room, self.clock())
        elif w is not None and not self.failed_fn(room):
            bg_room, t0, t1, head = w
            self._pending.append(f"{LOG_PREFIX} bgwait shard={self.shard} room={room} seq={seq} bg_room={bg_room} "
                                 f"bg_t0={_fmt(t0)} bg_t1={_fmt(t1)} head={_fmt(head)} "
                                 f"wait_ub_s={_fmt(max(0.0, t1 - max(t0, head)))} now={_fmt(self.clock())}")

    def _pop(self, room: int, ready) -> tuple:
        remaining = self.remaining_bytes(room)  # before this chunk leaves: it counts
        q = self._rooms[room]
        seq, pages, chunk = q.popleft()
        if not q:
            del self._rooms[room]
        if self.cfg.order == "mh_scav":  # I3: the next chunk, if any, is the head from now
            if q:
                self._head_t[room] = self.clock()
            else:
                self._head_t.pop(room, None)
        self._queued_pages[room] -= pages
        if room not in self._rooms:  # a zero-page chunk can leave the count at 0 with chunks still queued
            self._queued_pages.pop(room)
        m = self.meta.get(room)
        if m is not None:
            m.sent_pages += pages
        chunk._himyslos_picked = seq
        if (self.cfg.order == "class" and (m is None or m.class_key == math.inf)) or (
                self.cfg.order in ("edf", "mh", "mh_scav", "edf_late", "fifo_late", "fifo_mh")
                and (m is None or m.deadline is None)) or (
                self.cfg.order == "mh_scav" and self._budget(m) is None) or (
                self.cfg.order in CAP_ORDERS and (m is None or m.deadline is None or self._budget(m) is None)):
            self.rate.w_nokey += 1  # the arm's key is missing: a preflight fails such a run (D166 H1)
        # A last chunk ends the room. A Failed room's later chunks are never queued (add_transfer_request returns
        # early), so its entries go once its queue is empty (fifo never reads failed_fn).
        if chunk.is_last_chunk or (room not in self._rooms and self.cfg.order != "fifo" and self.failed_fn(room)):
            self.meta.pop(room)
            self._mh_failed.discard(room)
            self._scav.discard(room)
            self._bg_late.discard(room)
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
