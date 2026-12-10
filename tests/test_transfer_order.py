"""E5's transfer order for SGLang 1b38828's Mooncake send queues (proto/deadline/src/transfer_order.py, patch 0006).

Queue logic in isolation, on fake chunks and events: fifo equals stock FastQueue order (A/A by construction), chunks of
one room stay in order, only ready heads are served outside fifo, the srpt, edf and class keys, Moore-Hodgson against
kvsim's own Scheme.moore_hodgson on a stub, the throttle pacing, the rate meter and the config. Nothing from SGLang or
torch is imported or run.
"""

import importlib.util
import math
import random
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvsim.policies import Scheme

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "proto" / "deadline" / "src" / "transfer_order.py"
PATCH = ROOT / "proto" / "deadline" / "patches_1b38828" / "0006-transfer-order.patch"
INSTALLED = "python/sglang/srt/disaggregation/transfer_order.py"

_spec = importlib.util.spec_from_file_location("transfer_order", SRC)
to = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(to)

PAGE = 1000  # bytes per page


class Ev:
    def __init__(self, done=True):
        self.done = done

    def query(self):
        return self.done


def chunk(room, pages, last=False, ready=True):
    return SimpleNamespace(room=room, prefill_kv_indices=list(range(pages)), is_last_chunk=last,
                           wait_event=Ev(ready), indices_event=None)


def make(order="fifo", throttle=None, failed=None, fail_log=None, step=None, **kw):
    meta = to.MetaTable()
    failed = failed if failed is not None else set()
    fails = fail_log if fail_log is not None else []

    def fail_fn(room, reason):
        fails.append((room, reason))
        failed.add(room)

    step = (0.0 if order == "mh" else None) if step is None else step
    cfg = to.Config(order=order, throttle_bps=throttle, poll_s=0.001, decode_step_s=step)
    q = to.OrderedTransferQueue(cfg, page_bytes=PAGE,
                                meta=meta, failed_fn=lambda r: r in failed, fail_fn=fail_fn, log=lambda s: None, **kw)
    return q, meta, failed, fails


def note(meta, room, deadline=None, klass=None, tokens=10):
    meta.note(room, deadline=deadline, priority=klass, total_tokens=tokens, page_size=1)


# ---- fifo: stock order exactly


class StockFastQueue:
    """SGLang 1b38828 disaggregation/common/utils.py FastQueue, without the blocking (gets only when non-empty)."""

    def __init__(self):
        self._buf = deque()

    def put(self, item):
        self._buf.append(item)

    def get(self):
        return self._buf.popleft()


def test_fifo_equals_stock_fastqueue_on_random_streams():
    rng = random.Random(1)
    for _ in range(200):
        stock, (ours, *_ ) = StockFastQueue(), make("fifo")
        ours.ready_fn = lambda c: pytest.fail("fifo must not consult readiness")
        n_in, out_s, out_o, picked = 0, [], [], []
        for _ in range(60):
            r = rng.random()
            if r < 0.5:
                c = chunk(rng.randrange(5), rng.randrange(1, 4), ready=rng.random() < 0.5)
                stock.put(c)
                ours.put(c)
                n_in += 1
            elif r < 0.6 and picked:  # staging re-put of a chunk just served (mooncake/conn.py L764)
                c = picked.pop()
                stock.put(c)
                ours.put(c)
                n_in += 1
            elif n_in:
                a, b = stock.get(), ours.get()
                out_s.append(a)
                out_o.append(b)
                picked.append(b)
                n_in -= 1
        while n_in:
            out_s.append(stock.get())
            out_o.append(ours.get())
            n_in -= 1
        assert [id(c) for c in out_s] == [id(c) for c in out_o]


# ---- rfifo (E5b, D223): fifo among ready heads


def test_rfifo_skips_a_not_ready_head_then_serves_it():
    q, *_ = make("rfifo")
    a, b, c = chunk(1, 1, ready=False), chunk(2, 1), chunk(3, 1)
    for x in (a, b, c):
        q.put(x)
    assert q.get() is b  # fifo would take a (and block on it)
    a.wait_event.done = True
    assert q.get() is a and q.get() is c  # once ready, the earliest-enqueued ready head goes first


def test_rfifo_equals_fifo_when_every_chunk_is_ready():
    rng = random.Random(3)
    for _ in range(200):
        (f, *_), (r, *_) = make("fifo"), make("rfifo")
        n_in, out_f, out_r = 0, [], []
        for _ in range(60):
            if rng.random() < 0.55:
                c = chunk(rng.randrange(5), rng.randrange(1, 4), last=rng.random() < 0.2)
                f.put(c)
                r.put(c)
                n_in += 1
            elif n_in:
                out_f.append(f.get())
                out_r.append(r.get())
                n_in -= 1
        while n_in:
            out_f.append(f.get())
            out_r.append(r.get())
            n_in -= 1
        assert [id(c) for c in out_f] == [id(c) for c in out_r]


def test_rfifo_uses_the_readiness_test_edf_uses():
    seen = {}
    for order in ("edf", "rfifo"):
        q, *_ = make(order)
        calls = []
        q.ready_fn = lambda ch, calls=calls: calls.append(ch.room) or True
        q.put(chunk(1, 1))
        q.put(chunk(2, 1))
        q.get()
        seen[order] = sorted(calls)
    assert seen["edf"] == seen["rfifo"] == [1, 2]
    assert make("rfifo")[0].ready_fn is make("edf")[0].ready_fn is to.chunk_ready  # the same default test


def test_teardown_sentinel_waits_behind_queued_chunks_as_stock():
    q, *_ = make("fifo")
    a, b = chunk(1, 1), chunk(2, 1)
    q.put(a)
    q.put(None)
    q.put(b)
    assert q.get() is a and q.get() is None and q.get() is b
    q2, *_ = make("edf")
    q2.put(None)
    assert q2.get() is None


# ---- ordered modes: readiness and per-room order


@pytest.mark.parametrize("order", ["class", "srpt", "edf", "mh", "rfifo"])
def test_room_order_kept_and_only_ready_heads_served(order):
    rng = random.Random(7)
    for _ in range(100):
        q, meta, failed, _ = make(order)
        q.rate.add(10**9, 1.0, 1.0)  # a fast rate so mh drops nothing here
        chunks, nxt = [], {}
        for room in range(6):
            note(meta, room, deadline=1e12 + rng.random(), klass=rng.randrange(3), tokens=40)
            for k in range(rng.randrange(1, 4)):
                c = chunk(room, rng.randrange(1, 5), ready=rng.random() < 0.6)
                c.k = k
                chunks.append(c)
        rng.shuffle(chunks)
        chunks.sort(key=lambda c: (c.room, c.k))  # enqueue order inside a room is the send order
        order_in = list(chunks)
        rng.shuffle(order_in)
        by_room = {}
        for c in chunks:
            by_room.setdefault(c.room, []).append(c)
        for c in sorted(order_in, key=lambda c: (c.k, rng.random())):
            q.put(c)
        for _ in range(len(chunks)):
            heads = {r: cs[0] for r, cs in by_room.items() if cs}
            if not any(c.wait_event.done for c in heads.values()):
                rng.choice(list(heads.values())).wait_event.done = True
            got = q.get()
            assert got is by_room[got.room][0], "a room's chunks left out of order"
            assert got.wait_event.done, "an unready chunk was served while a ready head waited"
            by_room[got.room].pop(0)
            for c in chunks:  # forwards finish over time
                if rng.random() < 0.2:
                    c.wait_event.done = True
            nxt[got.room] = nxt.get(got.room, 0) + 1


def test_worker_waits_without_blocking_until_a_chunk_is_ready():
    q, *_ = make("edf")
    c = chunk(1, 1, ready=False)
    q.put(c)
    out = []
    t = threading.Thread(target=lambda: out.append(q.get()), daemon=True)
    t.start()
    t.join(0.05)
    assert t.is_alive() and not out  # polling, not served
    c.wait_event.done = True
    t.join(1.0)
    assert out == [c]


def test_unready_head_does_not_block_a_ready_room_and_failed_rooms_drain_first():
    q, meta, failed, _ = make("edf")
    note(meta, 1, deadline=10.0)
    note(meta, 2, deadline=20.0)
    note(meta, 3, deadline=30.0)
    a, b, c = chunk(1, 1, ready=False), chunk(2, 1), chunk(3, 1, ready=False)
    for x in (a, b, c):
        q.put(x)
    assert q.get() is b
    failed.add(3)
    assert q.get() is c  # a Failed room's head is served first, ready or not, for the stock skip path


@pytest.mark.parametrize("order", ["fifo", "edf"])
def test_zero_page_last_chunk_after_a_full_one(order):
    """Stock sends zero-page chunks (len(prefill_kv_indices) == 0, conn.py L3533); the room's count must survive."""
    q, meta, *_ = make(order)
    note(meta, 1, deadline=5.0, tokens=5)
    a, b = chunk(1, 5), chunk(1, 0, last=True)
    q.put(a)
    q.put(b)
    assert q.get() is a and q.get() is b
    assert not q._rooms and not q._queued_pages


def test_srpt_counts_chunks_not_yet_produced():
    q, meta, *_ = make("srpt")
    note(meta, 1, tokens=30_000)  # a long prompt whose first chunk is small
    note(meta, 2, tokens=2_000)
    q.put(chunk(1, 500))
    q.put(chunk(2, 2_000, last=True))
    assert q.get().room == 2
    assert q.remaining_bytes(1) == 30_000 * PAGE


def test_srpt_remaining_falls_with_sent_pages():
    q, meta, *_ = make("srpt")
    note(meta, 1, tokens=10)
    q.put(chunk(1, 4))
    q.put(chunk(1, 6, last=True))
    assert q.remaining_bytes(1) == 10 * PAGE
    q.get()
    assert q.remaining_bytes(1) == 6 * PAGE


def test_edf_and_class_keys():
    q, meta, *_ = make("edf")
    note(meta, 1, deadline=None)
    note(meta, 2, deadline=50.0)
    note(meta, 3, deadline=40.0)
    for r in (1, 2, 3):
        q.put(chunk(r, 1, last=True))
    assert [q.get().room for _ in range(3)] == [3, 2, 1]
    q, meta, *_ = make("class")
    for room, k in ((1, 2), (2, 0), (3, 1), (4, 0), (5, None)):
        note(meta, room, klass=k)
        q.put(chunk(room, 1, last=True))
    assert [q.get().room for _ in range(5)] == [2, 4, 3, 1, 5]  # FIFO inside a class, no class last


def test_staging_reput_returns_to_its_room_front():
    q, meta, *_ = make("edf")
    note(meta, 1, deadline=5.0, tokens=3)
    a, b = chunk(1, 1), chunk(1, 2, last=True)
    q.put(a)
    q.put(b)
    assert q.get() is a
    q.put(a)  # deferred
    assert q.remaining_bytes(1) == 3 * PAGE
    assert q.get() is a and q.get() is b


def test_bad_order_and_config_fail_startup():
    with pytest.raises(ValueError):
        to.Config.from_env({to.ORDER_ENV: "lifo"})
    with pytest.raises(ValueError):
        to.Config.from_env({to.THROTTLE_ENV: "-3"})
    assert to.Config.from_env({}) == to.Config()
    assert to.Config.from_env({to.THROTTLE_ENV: "0"}).throttle_bps is None
    with pytest.raises(ValueError):  # mh needs its decode step
        to.Config.from_env({to.ORDER_ENV: "mh"})
    with pytest.raises(ValueError):
        to.Config.from_env({to.ORDER_ENV: "mh", to.STEP_ENV: "-0.01"})
    assert (to.Config.from_env({to.ORDER_ENV: " MH ", to.THROTTLE_ENV: "3e8", to.STEP_ENV: "0.012"})
            == to.Config("mh", 3e8, decode_step_s=0.012))


# ---- Moore-Hodgson against kvsim


def kvsim_mh_victims(rooms, rate, now, step):
    """kvsim Scheme.moore_hodgson (mh, mh_compute_test=False) on a stub engine; rooms are (rid, deadline,
    remaining) and rid is the tie order."""
    sch = Scheme(ordering="mh", hopeless_cap_s=1.0, decode_step=step, rate_bps=rate, mh_compute_test=False)
    flows = [SimpleNamespace(owner=(rid,), klass=None) for rid, _, _ in rooms]
    reqs = {rid: SimpleNamespace(deadline=d, prefill_end=-math.inf) for rid, d, _ in rooms}
    rem = {rid: b for rid, _, b in rooms}
    engine = SimpleNamespace(active=flows, now=now, wake=lambda t: None)
    sch.moore_hodgson(engine, lambda f: reqs[f.owner[0]], lambda f: rem[f.owner[0]])
    return set(sch.scavenged)


def test_mh_victims_match_kvsim():
    rng = random.Random(3)
    for _ in range(300):
        now, rate, step = 1000.0, rng.choice([1e5, 3e5, 1e6]), rng.choice([0.0, 0.012, 0.03])
        q, meta, failed, fails = make("mh", throttle=rate, step=step, clock=lambda: 1000.0)
        rooms = []
        for rid in range(rng.randrange(1, 9)):
            pages = rng.randrange(1, 400)
            deadline = now + rng.uniform(0.0, 2.0)
            note(meta, rid, deadline=deadline, tokens=pages)
            q.put(chunk(rid, pages, last=True, ready=rng.random() < 0.7))
            rooms.append((rid, deadline, pages * PAGE))
        victims = {v[0] for v in q._mh_victims()}
        assert victims == kvsim_mh_victims(rooms, rate, now, step)


def test_mh_decode_step_drops_a_room_landing_exactly_at_its_deadline():
    for step, dropped in ((0.0, []), (0.01, [1])):
        q, meta, *_ = make("mh", throttle=1e6, step=step, clock=lambda: 0.0)
        note(meta, 1, deadline=0.1, tokens=100)  # lands at 0.1 s exactly
        q.put(chunk(1, 100, last=True))
        assert [v[0] for v in q._mh_victims()] == dropped


def test_mh_fails_largest_through_fail_fn_then_drains_it():
    now = 100.0
    q, meta, failed, fails = make("mh", throttle=1e6, clock=lambda: now)  # 1000 pages per second
    note(meta, 1, deadline=now + 0.5, tokens=100)  # 0.1 s
    note(meta, 2, deadline=now + 0.6, tokens=800)  # 0.8 s: with 1, both cannot land
    q.put(chunk(1, 100, last=True, ready=False))
    q.put(chunk(2, 800, last=True, ready=False))
    out = []
    t = threading.Thread(target=lambda: out.append(q.get()), daemon=True)
    t.start()
    t.join(1.0)
    assert [r for r, _ in fails] == [2] and fails[0][1].startswith("deadline_exceeded")
    assert out and out[0].room == 2  # the Failed room's chunk is served first, for the stock skip path
    assert len(fails) == 1  # never failed twice


def test_mh_needs_a_rate_and_takes_min_of_throttle_and_ewma():
    now = 0.0
    q, meta, _, fails = make("mh", clock=lambda: now)
    note(meta, 1, deadline=-1.0, tokens=5)  # already late
    q.put(chunk(1, 5, last=True))
    assert q.mh_rate() is None and q._mh_victims() == []  # no sample yet: no failure
    q.rate.add(5000, 1.0, 1.0)
    assert q.mh_rate() == 5000 and [v[0] for v in q._mh_victims()] == [1]
    q2, *_ = make("mh", throttle=7e8)
    assert q2.mh_rate() == 7e8  # throttle on, no sample yet
    q2.rate.add(5000, 1.0, 1.0)
    assert q2.mh_rate() == 5000  # the throttle does not bind: the measured rate (D166 H3)
    q3, *_ = make("mh", throttle=3e3)
    q3.rate.add(5000, 1.0, 1.0)
    assert q3.mh_rate() == 3e3


# ---- throttle and rate


def test_throttle_paces_to_rate_and_flags_slow_sends():
    t = [0.0]
    slept, lines = [], []
    q, *_ = make("fifo", throttle=1e6, perf=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    q.log = lines.append
    c = chunk(1, 100)  # 1e5 bytes -> 0.1 s at the throttle
    t[0] = 0.02  # the real send took 0.02 s
    q.after_send(c, 0.0)
    assert slept == [pytest.approx(0.08)] and "slower_than_throttle=0" in lines[-1]
    t0 = t[0]
    t[0] += 0.3  # slower than the throttle: no sleep
    q.after_send(c, t0)
    assert len(slept) == 1 and "slower_than_throttle=1" in lines[-1]
    assert q.rate.w_busy_s == pytest.approx(0.1 + 0.3)


def test_rate_is_ewma_of_bytes_over_ewma_of_seconds():
    m = to.RateMeter(alpha=0.5, now=0.0)
    m.add(1000, 1.0, 1.0)
    m.add(3000, 1.0, 1.0)
    m.add(0, 1.0, 1.0)  # ignored
    assert m.ewma == pytest.approx(2000 / 1.0)
    m.add(1000, 3.0, 3.0)
    assert m.ewma == pytest.approx(1500 / 2.0)


def test_window_summary_line():
    t = [0.0]
    lines = []
    q, *_ = make("fifo", perf=lambda: t[0])
    q.cfg = to.Config(period_s=1.0)
    q.log = lines.append
    t[0] = 0.5
    q.after_send(chunk(1, 10), 0.4)
    assert not any(" window " in s for s in lines)
    t[0] = 1.5
    q.after_send(chunk(1, 10), 1.4)
    w = [s for s in lines if " window " in s]
    assert len(w) == 1 and "bytes=20000" in w[0] and "sends=2" in w[0]


def test_send_line_absolute_times_and_span_rate():
    """D166: absolute send times in every send line; the window's rate_span (bytes over the absolute span) shows a
    gap between sends that rate_busy cannot."""
    t = [100.0]
    lines = []
    q, *_ = make("fifo", throttle=1e6, perf=lambda: t[0], clock=lambda: t[0] + 1e9,
                 sleep=lambda x: t.__setitem__(0, t[0] + x))
    q.cfg = to.Config(throttle_bps=1e6, period_s=1.0)
    q.log = lines.append
    t[0] = 100.02
    q.after_send(chunk(1, 100), 100.0)  # paced to a 0.1 s slot
    send = lines[-1]
    assert "t0=1000000100.000000" in send and "t1=1000000100.020000" in send and "slot_s=0.100000" in send
    t[0] = 101.02  # 0.9 s idle gap, then a send of 0.02 s
    q.after_send(chunk(1, 100), 101.0)
    w = [x for x in lines if " window " in x][-1]
    assert "rate_busy=1000000.000000" in w  # equals the throttle by construction
    field = {k: v for k, v in (x.split("=", 1) for x in w.split()[2:])}
    assert float(field["span_s"]) == pytest.approx(1.1) and float(field["rate_span"]) == pytest.approx(2e5 / 1.1)


def _window_fields(lines):
    w = [x for x in lines if " window " in x][-1]
    return dict(x.split("=", 1) for x in w.split()[2:])


def _paced_run(gaps, backlogged, send_s=0.02, throttle=1e6, pages=100):
    """Sends of `pages` pages (1e5 B, a 0.1 s slot at 1e6 B/s), each taking send_s, separated by the given gaps;
    `backlogged` says whether a servable chunk waited during each gap (get() sets this flag; see the next test)."""
    t = [0.0]
    lines = []
    q, *_ = make("edf", throttle=throttle, perf=lambda: t[0], clock=lambda: t[0],
                 sleep=lambda x: t.__setitem__(0, t[0] + x))
    q.cfg = to.Config(order="edf", throttle_bps=throttle, period_s=1e9)
    q.log = lines.append
    for gap, bl in zip(gaps, backlogged, strict=True):
        t[0] += gap
        t0 = t[0]
        q._backlogged = bl
        t[0] += send_s
        q.after_send(chunk(1, pages), t0)
    q.summary()
    return _window_fields(lines)


def test_binding_paced_exactly_at_the_throttle():
    f = _paced_run([0.0] * 5, [True] * 5)
    assert float(f["rate_busy"]) == pytest.approx(1e6) and f["binding"] == "1"


def test_binding_survives_idle_without_backlog():
    """D166 N1's repro: paced sends 5 s apart with an empty queue between them; rate_span is far below the throttle
    but the throttle still binds."""
    f = _paced_run([0.0, 5.0, 5.0], [True, False, False])
    assert float(f["rate_span"]) < 0.1 * 1e6 and f["binding"] == "1"


def test_not_binding_when_a_ready_chunk_waits_between_slots():
    f = _paced_run([0.0, 0.5, 0.5], [True, True, True])  # idle-heavy, with chunks waiting
    assert float(f["ready_wait_s"]) == pytest.approx(1.0) and f["binding"] == "0"
    assert float(f["rate_backlog"]) == pytest.approx(3e5 / 1.3)


def test_not_binding_when_sends_are_slower_than_the_throttle():
    f = _paced_run([0.0] * 3, [True] * 3, send_s=0.2)  # 0.5e6 B/s real sends
    assert float(f["rate_busy"]) == pytest.approx(5e5) and f["binding"] == "0"


def test_binding_is_nan_without_throttle():
    t = [0.0]
    lines = []
    q, *_ = make("fifo", perf=lambda: t[0])
    q.log = lines.append
    t[0] = 0.1
    q.after_send(chunk(1, 10), 0.0)
    q.summary()
    assert _window_fields(lines)["binding"] == "nan"


def test_get_sets_backlogged_flag():
    q, *_ = make("edf")
    q.put(chunk(1, 1))
    q.get()
    assert q._backlogged is True
    out = []
    th = threading.Thread(target=lambda: out.append(q.get()), daemon=True)
    th.start()
    th.join(0.03)  # the queue is empty: get() waits
    q.put(chunk(2, 1))
    th.join(1.0)
    assert out and q._backlogged is False


def test_nokey_counts_picks_without_the_arm_key():
    lines = []
    q, meta, *_ = make("edf")
    q.log = lines.append
    note(meta, 1, deadline=5.0)
    q.put(chunk(1, 1, last=True))
    q.put(chunk(2, 1, last=True))  # no meta: no deadline
    q.get()
    q.get()
    q.summary()
    assert _window_fields(lines)["nokey"] == "1"


def test_polls_counted_and_teardown_flushes_a_window():
    lines = []
    q, *_ = make("edf")
    q.log = lines.append
    c = chunk(1, 1, ready=False)
    q.put(c)
    out = []
    th = threading.Thread(target=lambda: (out.append(q.get()), out.append(q.get())), daemon=True)
    th.start()
    th.join(0.05)
    c.wait_event.done = True
    th.join(0.5)
    assert out[:1] == [c]
    q.put(None)
    th.join(1.0)
    assert out == [c, None]
    w = [x for x in lines if " window " in x]
    assert len(w) == 1 and int(w[0].split("polls=")[1].split()[0]) > 0 and "cpu_s=" in w[0]


def test_failed_pruned_when_a_failed_room_drains():
    q, meta, failed, _ = make("edf")
    note(meta, 1, deadline=1.0, tokens=10)
    q.put(chunk(1, 5))
    failed.add(1)
    q._mh_failed.add(1)
    q.get()
    assert meta.get(1) is None and not q._mh_failed


def test_failed_fn_reads_status_once():
    """D166 H2: the patch's failed_fn is one dict read with a Failed default, so a room the scheduler clears between
    reads cannot raise in the worker."""
    conn = _added("python/sglang/srt/disaggregation/mooncake/conn.py")
    assert "failed_fn=lambda room: self.request_status.get(room, KVPoll.Failed)" in conn
    assert "self.check_status(room)" not in conn


class _Status(dict):
    """A request_status that loses the room right after the first read, as sender.clear() can."""

    def get(self, key, default=None):
        v = super().get(key, default)
        self.pop(key, None)
        return v


def test_failed_fn_form_survives_a_cleared_room():
    failed_val = "Failed"
    status = _Status({1: "Transferring"})
    failed_fn = lambda room: status.get(room, failed_val) == failed_val  # noqa: E731  the patch's expression
    q = to.OrderedTransferQueue(to.Config(order="edf"), page_bytes=PAGE, meta=to.MetaTable(),
                                failed_fn=failed_fn, log=lambda s: None)
    q.put(chunk(1, 1, ready=False))
    q.put(chunk(2, 1))
    assert q.get().room in (1, 2)  # no KeyError; room 1 now reads as Failed and drains


# ---- the E5 client (D166 H1)


def _replay_direct():
    import sys

    spec = importlib.util.spec_from_file_location("replay", ROOT / "proto" / "deadline" / "replay.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    sys.modules.setdefault("replay", rep)  # replay_direct imports the copy that sits beside it on the node
    spec = importlib.util.spec_from_file_location("replay_direct", ROOT / "proto" / "engine_shed" / "replay_direct.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _deadline_shed():
    spec = importlib.util.spec_from_file_location("deadline_shed", ROOT / "proto" / "deadline" / "src" /
                                                  "deadline_shed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("order", ["class", "edf", "mh"])
def test_replayed_requests_give_class_edf_and_mh_real_keys(order):
    """A replayed row's body fields, through patch 0001's request_fields (the scheduler) and the prefill hook's
    note, give every room a finite deadline and class key, and the orders follow them."""
    rd, ds = _replay_direct(), _deadline_shed()
    t0 = 1.8e9
    rows = [{"rid": 0, "klass": "very_long", "arrival_s": 0.0, "slo": 10.0},
            {"rid": 1, "klass": "long", "arrival_s": 0.1, "slo": 6.0},
            {"rid": 2, "klass": "short", "arrival_s": 0.2, "slo": 2.0}]
    q, meta, *_ = make(order, clock=lambda: t0)
    q.rate.add(10**12, 1.0, 1.0)  # fast: mh drops nothing
    for room, row in enumerate(rows):
        body = rd.order_fields(row, t0)
        deadline, mode, _ = ds.request_fields(body["deadline"], None, None)  # what 0001 sets on Req
        assert mode == "off" and deadline == t0 + row["arrival_s"] + row["slo"]
        meta.note(room, deadline=deadline, priority=body["priority"], total_tokens=10, page_size=1)
        m = meta.get(room)
        assert m.deadline is not None and math.isfinite(m.class_key)
        q.put(chunk(room, 1, last=True))
    assert [q.get().room for _ in rows] == [2, 1, 0]  # short first: smaller rank, earlier deadline


def test_replay_direct_order_keys_flag():
    src = (ROOT / "proto" / "engine_shed" / "replay_direct.py").read_text()
    assert '"--order-keys"' in src and "body.update(order_fields(row, t0))" in src


@pytest.mark.parametrize("order", ["class", "srpt", "edf", "mh"])
def test_replay_direct_refuses_a_non_fifo_arm_without_keys(order, tmp_path):
    rd = _replay_direct()
    assert set(rd.TRANSFER_ORDERS) == set(to.ORDERS) | {"edfl"}  # edfl: the E8 module (test_transfer_order_e8.py)
    with pytest.raises(SystemExit):
        rd.main(["--slice", str(tmp_path / "none.jsonl"), "--arm", "ref", "--out", str(tmp_path),
                 "--transfer-order", order])
    rd.check_order_keys(order, True, pytest.fail)  # with keys: accepted
    rd.check_order_keys("fifo", False, pytest.fail)
    rd.check_order_keys(None, False, pytest.fail)  # E0 and other non-E5 runs are unchanged


def test_meta_is_idempotent_and_bounded():
    m = to.MetaTable(cap=2)
    m.note(1, deadline=1.0, priority=0, total_tokens=17, page_size=16)
    m.note(1, deadline=9.0, priority=5, total_tokens=1, page_size=1)
    assert m.get(1).deadline == 1.0 and m.get(1).total_pages == 2
    m.note(2, deadline=None, priority=None, total_tokens=1, page_size=1)
    m.note(3, deadline=float("nan"), priority=None, total_tokens=1, page_size=1)
    assert m.get(1) is None and m.get(3).deadline is None and m.get(2).class_key == math.inf


# ---- the patch


def _added(path):
    text = PATCH.read_text()
    start = text.index(f"diff --git a/{path} b/{path}\n")
    end = text.find("\ndiff --git ", start + 1)
    body = text[start:] if end < 0 else text[start:end + 1]
    lines = body.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("@@")) + 1
    return "".join(line[1:] + "\n" for line in lines[first:] if line.startswith("+"))


def test_installed_module_equals_src():
    assert _added(INSTALLED) == SRC.read_text()


def test_worker_hooks_in_patch():
    conn = _added("python/sglang/srt/disaggregation/mooncake/conn.py")
    assert "tord.OrderedTransferQueue(" in conn and "for i in range(transfer_queue_size)" in conn
    assert conn.count("queue.after_send(kv_chunk, start_ts)") == 1
    assert "queue.get()" not in conn  # the worker's own get() line is stock
    pre = _added("python/sglang/srt/disaggregation/prefill.py")
    assert 'getattr(sender.kv_mgr, "note_transfer_order_meta", None)' in pre


# ---- E5 v3: the EWMA prior (D189 item 2)


def test_ewma_prior_from_env_seeds_mh_rate_and_stays_online():
    cfg = to.Config.from_env({to.ORDER_ENV: "mh", to.STEP_ENV: "0.01", to.EWMA_INIT_ENV: "4.77e8"})
    assert cfg.ewma_init_bps == 4.77e8 and to.Config.from_env({}).ewma_init_bps is None
    with pytest.raises(ValueError):
        to.Config.from_env({to.EWMA_INIT_ENV: "0"})
    m = to.RateMeter(alpha=0.5, now=0.0, init_bps=4.77e8)
    assert m.ewma == pytest.approx(4.77e8)
    m.add(2e9, 1.0, 1.0)  # one real sample moves it: (0.5 * 2e9 + 0.5 * 4.77e8) / (0.5 + 0.5)
    assert m.ewma == pytest.approx(0.5 * 2e9 + 0.5 * 4.77e8)
    assert to.RateMeter(alpha=0.5, now=0.0).ewma is None  # no prior: unchanged default
    q = to.OrderedTransferQueue(cfg, page_bytes=PAGE, meta=to.MetaTable())
    assert q.mh_rate() == pytest.approx(4.77e8)  # mh has a rate before the first send
