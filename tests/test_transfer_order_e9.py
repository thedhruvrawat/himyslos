"""E9 alternative S's transfer order (proto/deadline/src/transfer_order_e9.py, patch 0006-transfer-order-e9.patch):
mh_scav and edf_late (DESIGN_ENGINE_SHED "E9 alternative S", S.2 and S.7; D334). Proof of concept.

Checked here:
- fifo, rfifo, class, srpt, edf, mh and mh_opt run exactly as in E5's module (transfer_order.py at its E5c hash) on
  seeded streams: picks, failures and every log line (E5d's stream generator);
- mh_scav: a walk victim is moved to the background (a scav line) and never failed before its cap; a background head
  is served only when no kept head is ready; the cap abort (kind=cap) at the first pick past deadline + G x budget,
  background or kept; each of the four background orders (D334 (a) to (d)) on a hand case; seeded streams in which
  every failure is a cap abort past its cap;
- edf_late: edf's picks, no walk, no scav line, the late abort (kind=late) only past the deadline;
- the config (required and refused settings) and from_env;
- the rank-to-budget constant against make_slice's class table, replay_direct's ranks and a slice meta;
- E5's scorer counts a cap or late abort as an order drop;
- the patch: E5's conn.py and prefill.py hunks byte for byte, the module copy, the regenerator, the application on
  1b38828 (the local clone);
- run_e5.sh: the two arms' server environment, the client's order, the provenance and the refusals (stub servers).
"""

import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from stub_lab import lab  # noqa: E402,F401  (run_e5.sh's stub lab)

SRC_E5 = ROOT / "proto" / "deadline" / "src" / "transfer_order.py"
SRC_E9 = ROOT / "proto" / "deadline" / "src" / "transfer_order_e9.py"
PATCH_E5 = ROOT / "proto" / "deadline" / "patches_1b38828" / "0006-transfer-order.patch"
PATCH_DIR_E9 = ROOT / "proto" / "deadline" / "patches_1b38828_e9"
PATCH_E9 = PATCH_DIR_E9 / "0006-transfer-order-e9.patch"
INSTALLED = "python/sglang/srt/disaggregation/transfer_order.py"
COMMIT = "1b38828feaae401bf1efeca6bf920cb609b7d009"
FROZEN = ("fifo", "rfifo", "class", "srpt", "edf", "mh", "mh_opt")
E5C_HASH = "d3180c1139bf0727d81015b859059525684ffee42996aacc2105727f007b9a93"  # transfer_order.py at 5efc204


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e5 = _load("transfer_order_e5_ref_e9", SRC_E5)
e9 = _load("transfer_order_e9", SRC_E9)
PAGE = 1000  # bytes per page in these tests


# ---- the seeded-stream generator and helpers, copied from tests/test_transfer_order_e5d.py (E5d's; that file is
# not tracked, so this one does not import it)

class Ev:
    def __init__(self, done=True):
        self.done = done

    def query(self):
        return self.done


def chunk(room, pages, last=False, ev=None, tag=None):
    return SimpleNamespace(room=room, prefill_kv_indices=list(range(pages)), is_last_chunk=last,
                           wait_event=ev if ev is not None else Ev(), indices_event=None, tag=tag)


def make(mod, order, step=None, throttle=None, clock=lambda: 0.0, lines=None, cfg_kw=None, **kw):
    meta, failed, fails = mod.MetaTable(), set(), []

    def fail_fn(room, reason):
        fails.append((room, reason))
        failed.add(room)

    if step is None and order in ("mh", "mh_rw"):
        step = 0.0
    cfg = mod.Config(order=order, throttle_bps=throttle, poll_s=0.001, decode_step_s=step, **(cfg_kw or {}))
    q = mod.OrderedTransferQueue(cfg, page_bytes=PAGE, meta=meta, failed_fn=lambda r: r in failed, fail_fn=fail_fn,
                                 clock=clock, log=(lines.append if lines is not None else lambda s: None), **kw)
    return q, meta, failed, fails


def note(meta, room, deadline=None, klass=None, tokens=10):
    meta.note(room, deadline=deadline, priority=klass, total_tokens=tokens, page_size=1)




def _run_stream(mod, arm, seed):
    """One seeded stream of puts, staging re-puts, readiness changes, sends and gets (fake clocks)."""
    rng = random.Random(seed)
    t = [1000.0]
    lines = []
    order, cfg_kw, throttle = arm, {}, rng.choice([None, 2e5])
    if arm == "mh_opt":
        order, cfg_kw, throttle = "mh", {"mh_rate_bps": rng.choice([2e5, 1e6, 2e6])}, None
    q, meta, failed, fails = make(mod, order, step=rng.choice([0.0, 0.01, 0.05]), lines=lines, throttle=throttle,
                                  cfg_kw=cfg_kw, clock=lambda: t[0], perf=lambda: t[0],
                                  sleep=lambda s: t.__setitem__(0, t[0] + s), cpu=lambda: 0.0)
    events, picked, out, n_in, tag = {}, [], [], 0, 0
    if rng.random() < 0.5:
        q.rate.add(3e5, 1.0, 1.0)  # a slow rate, so mh fails rooms
    for _ in range(80):
        r = rng.random()
        t[0] += rng.uniform(0.0, 0.05)
        if r < 0.45:
            room = rng.randrange(8)
            if rng.random() < 0.8:
                note(meta, room, deadline=t[0] + rng.uniform(-0.1, 2.0) if rng.random() < 0.9 else None,
                     klass=rng.choice([0, 1, 2, None]), tokens=rng.randrange(1, 300))
            ev = Ev(rng.random() < 0.6)
            events[tag] = ev
            q.put(chunk(room, rng.randrange(0, 40), last=rng.random() < 0.3, ev=ev, tag=tag))
            tag += 1
            n_in += 1
        elif r < 0.5 and picked:  # staging re-put of a chunk just served
            q.put(picked.pop())
            n_in += 1
        elif r < 0.6:
            for ev in events.values():
                if rng.random() < 0.3:
                    ev.done = True
        elif n_in:
            heads = [d[0][2] for d in q._rooms.values()]
            if not any(h.wait_event.done or h.room in failed for h in heads):
                rng.choice(heads).wait_event.done = True  # get() never blocks
            c = q.get()
            out.append(c.tag)
            n_in -= 1
            if rng.random() < 0.7:
                t0 = t[0]
                t[0] += rng.uniform(0.001, 0.2)
                q.after_send(c, t0)
            picked.append(c)
    q.summary()
    return out, fails, lines



def _module_from_patch(text):
    body = text.split("+++ b/" + INSTALLED + "\n", 1)[1]
    lines = body.splitlines(keepends=True)[1:]  # skip the @@ line
    return "".join(x[1:] for x in lines if x.startswith("+"))



def test_e5_module_is_at_its_e5c_hash():
    import hashlib
    assert hashlib.sha256(SRC_E5.read_bytes()).hexdigest() == E5C_HASH


@pytest.mark.parametrize("arm", FROZEN)
def test_frozen_arms_and_mh_opt_equal_e5_module_on_seeded_streams(arm):
    for seed in range(150):
        assert _run_stream(e5, arm, seed) == _run_stream(e9, arm, seed), f"arm {arm} seed {seed}"


def test_seeded_streams_exercise_mh_and_mh_opt_failures():
    """The equality above is not vacuous: mh and mh_opt fail rooms on these streams."""
    for arm in ("mh", "mh_opt"):
        assert sum(len(_run_stream(e5, arm, s)[1]) for s in range(150)) > 20, arm


def test_frozen_orders_keep_their_names_and_constants():
    assert e9.ORDERS[:len(e5.ORDERS)] == e5.ORDERS
    assert e9.ORDERS[len(e5.ORDERS):] == ("mh_scav", "edf_late", "fifo_late", "fifo_mh")
    for name in ("FAIL_PREFIX", "LOG_PREFIX", "STEP_ENV", "MH_RATE_ENV", "ORDER_ENV", "THROTTLE_ENV",
                 "EWMA_INIT_ENV"):
        assert getattr(e9, name) == getattr(e5, name), name


# ---- helpers

def scav(order="cap", g=1.0, rate=1000.0, step=0.0, clock=None, lines=None):
    t = clock or [0.0]
    q, meta, failed, fails = make(e9, "mh_scav", step=step, clock=lambda: t[0], lines=lines,
                                     cfg_kw={"mh_rate_bps": rate, "scav_order": order, "scav_g": g})
    return q, meta, failed, fails, t


def note9(meta, room, deadline, klass, pages):
    meta.note(room, deadline=deadline, priority=klass, total_tokens=pages, page_size=1)


# ---- mh_scav

def test_victim_moves_to_background_and_is_never_failed_before_its_cap():
    lines = []
    q, meta, failed, fails, t = scav(lines=lines)
    note9(meta, "A", 1.0, 0, 10)  # 10,000 B at 1,000 B/s lands at 10 s, past its 1 s deadline: a walk victim
    note9(meta, "B", 100.0, 0, 2)
    q.put(chunk("A", 5))
    q.put(chunk("B", 2, last=True))
    assert q.get().room == "B"  # the kept room first
    assert "A" in q._scav and fails == []
    assert any(x.startswith("TRANSFER_ORDER scav shard=0 room=A remaining=10000 ") and " bg=cap" in x for x in lines)
    t[0] = 2.99  # before the cap, 1.0 + 1 x 2.0 = 3.0
    assert q.get().room == "A" and fails == []  # served late, from the background
    q.put(chunk("A", 5, last=True))
    assert q.get().room == "A" and fails == [] and "A" not in q._scav  # its last chunk clears it
    assert not any(" mh_fail " in x for x in lines)


def test_cap_abort_at_the_first_pick_past_the_cap_background_or_kept():
    lines = []
    q, meta, failed, fails, t = scav(g=2.0, step=0.01, lines=lines)
    note9(meta, "A", 1.0, 1, 10)  # cap 1.0 + 2 x 6.0 = 13.0
    q.put(chunk("A", 5))
    assert q.get().room == "A" and "A" in q._scav
    q.put(chunk("A", 2))
    t[0] = 12.99  # 12.99 + 0.01 = 13.0: not past the cap
    assert q.get().room == "A" and fails == []
    q.put(chunk("A", 2))
    t[0] = 12.995  # 13.005 > 13.0
    c = q.get()
    assert c.room == "A" and [r for r, _ in fails] == ["A"]  # failed, then its chunk drains first
    assert fails[0][1].startswith(e9.FAIL_PREFIX + " cap ")
    line = next(x for x in lines if " mh_fail " in x)
    assert re.search(r"mh_fail shard=0 room=A order=mh_scav remaining=\d+ deadline=1\.000000 cap=13\.000000 g=2\.0+ "
                     r"step=0\.010000 now=12\.995000 kind=cap$", line), line
    assert "A" not in q._scav
    # a kept room, never scavenged, past its cap when its first chunk is picked: the cap scan runs before the walk
    note9(meta, "K", -20.0, 0, 1)  # cap -20 + 2 x 2 = -16
    q.put(chunk("K", 1, last=True))
    q.get()
    assert ("K", fails[-1][1]) == fails[-1] and fails[-1][0] == "K"
    assert not any("scav shard=0 room=K" in x for x in lines)


def test_background_head_waits_for_every_ready_kept_head():
    q, meta, failed, fails, t = scav()
    note9(meta, "S", 100.0, 0, 3)
    note9(meta, "K", 200.0, 0, 3)
    q._scav.add("S")
    ev = Ev(False)
    q.put(chunk("K", 1, ev=ev))
    q.put(chunk("S", 1))
    q.put(chunk("S", 1))
    assert q.get().room == "S"  # no kept head is ready
    ev.done = True
    assert q.get().room == "K"  # a ready kept head goes before the background
    assert q.get().room == "S"


@pytest.mark.parametrize("order,want", [("arrival", ["R1", "R3", "R2"]), ("cap", ["R2", "R3", "R1"]),
                                        ("srpt", ["R2", "R1", "R3"]), ("mh", ["R2", "R1", "R3"])])
def test_background_orders_on_a_hand_case(order, want):
    """R1: very_long, deadline 4.5 (arrival -5.5, cap 14.5), 7 pages; R2: short, deadline 4 (arrival 2, cap 6),
    1 page; R3: long, deadline 3 (arrival -3, cap 9), 8 pages. At 1 page/s from 0, the cap walk keeps R2 (lands 1)
    and R3 (lands 9, at its cap), then R1 lands 16 past 14.5: the largest kept, R3, is the second walk's victim, sent
    last. With R2 gone the walk is redone at the next pick: R3 lands 8, R1 15 past 14.5, so R3 is again the victim.
    Every room is in the background already."""
    q, meta, failed, fails, t = scav(order=order)
    for room, dl, klass, pages in (("R1", 4.5, 2, 7), ("R2", 4.0, 0, 1), ("R3", 3.0, 1, 8)):
        note9(meta, room, dl, klass, pages)
        q.put(chunk(room, pages, last=True))
        q._scav.add(room)
    assert [q.get().room for _ in range(3)] == want and fails == []
    if order == "mh":
        assert q._bg_late == set()  # R3 cleared at its last chunk


def test_mh_background_order_is_cap_order_when_nothing_is_late():
    q, meta, failed, fails, t = scav(order="mh", rate=1e9)
    for room, dl, klass in (("R1", 5.0, 2), ("R2", 4.0, 0), ("R3", 3.0, 1)):
        note9(meta, room, dl, klass, 1)
        q.put(chunk(room, 1, last=True))
        q._scav.add(room)
    assert [q.get().room for _ in range(3)] == ["R2", "R3", "R1"]


def test_no_class_rank_means_no_cap_and_counts_nokey():
    q, meta, failed, fails, t = scav(step=0.0)
    note9(meta, "N", -100.0, None, 1)
    q.put(chunk("N", 1, last=True))
    assert q.get().room == "N" and fails == [] and q.rate.w_nokey == 1


def _scav_stream(order, g, seed):
    rng = random.Random(seed)
    t, lines = [1000.0], []
    q, meta, failed, fails = make(e9, "mh_scav", step=rng.choice([0.0, 0.01]), lines=lines,
                                     cfg_kw={"mh_rate_bps": rng.choice([2e4, 1e5, 1e6]), "scav_order": order,
                                             "scav_g": g},
                                     clock=lambda: t[0], perf=lambda: t[0], sleep=lambda s: None, cpu=lambda: 0.0)
    caps, n_in = {}, 0
    for _ in range(120):
        t[0] += rng.uniform(0.0, 0.3)
        if rng.random() < 0.5:
            room = rng.randrange(10)
            if room not in caps:
                klass = rng.choice([0, 1, 2])
                dl = t[0] + rng.uniform(-3.0, 3.0)
                note9(meta, room, dl, klass, rng.randrange(1, 60))
                caps[room] = dl + g * e9.RANK_BUDGET[klass]
            q.put(chunk(room, rng.randrange(0, 20), last=rng.random() < 0.3))
            n_in += 1
        elif n_in:
            c = q.get()
            n_in -= 1
            if c.is_last_chunk:
                caps.pop(c.room, None)
    return lines, fails, caps


@pytest.mark.parametrize("order", e9.SCAV_ORDERS)
@pytest.mark.parametrize("g", (1.0, 2.0))
def test_seeded_streams_fail_only_at_the_cap(order, g):
    n_scav = n_cap = 0
    for seed in range(40):
        lines, fails, _ = _scav_stream(order, g, seed)
        fail_lines = [x for x in lines if " mh_fail " in x]
        assert len(fail_lines) == len(fails)
        for x in fail_lines:
            f = dict(re.findall(r"(\w+)=(\S+)", x))
            assert f["kind"] == "cap" and float(f["now"]) + float(f["step"]) > float(f["cap"])
        n_scav += sum(" scav " in x for x in lines)
        n_cap += len(fails)
    assert n_scav > 20 and n_cap > 5  # not vacuous


@pytest.mark.parametrize("order", ("arrival", "srpt"))  # cap and mh are refused at G = inf (D336 ruling 3)
def test_mh_reorder_g_inf_never_fails_a_request_on_seeded_streams(order):
    """D336 I1: mh_scav at G = inf (run_e5.sh's mh_reorder) has no cap, so the module fails nothing."""
    assert math.inf in e9.SCAV_GS
    n_scav = 0
    for seed in range(40):
        lines, fails, _ = _scav_stream(order, math.inf, seed)
        assert fails == [] and not any(" mh_fail " in x for x in lines)
        n_scav += sum(" scav " in x for x in lines)
    assert n_scav > 20  # victims do move to the background


# ---- the pick-line fields bg= and kept_ready= (S.7 v0.4)

PICK_TAGS = re.compile(r" pick .* room=(\S+) .* last=(\d) now=\S+ thread=\S+ bg=(\d) kept_ready=(\d+)$")


@pytest.mark.parametrize("g", (2.0, math.inf))
def test_pick_tags_no_background_send_while_a_kept_head_is_ready_and_no_return_to_kept(g):
    n_bg = 0
    for order in ("arrival", "srpt") if g == math.inf else e9.SCAV_ORDERS:
        for seed in range(40):
            lines, _, _ = _scav_stream(order, g, seed)
            state = {}  # room -> "bg" after its scav line, "failed" after its mh_fail line
            for x in lines:
                f = dict(re.findall(r"(\w+)=(\S+)", x))
                if " scav " in x:
                    state[f["room"]] = "bg"
                elif " mh_fail " in x:
                    state[f["room"]] = "failed"
                elif " pick " in x:
                    m = PICK_TAGS.search(x)
                    assert m, x  # every mh_scav pick line carries both fields
                    room, last, bg, kr = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
                    assert not (bg and kr), x  # a background send only when no kept head is ready
                    if state.get(room) == "bg":
                        assert bg == 1, x  # never back to kept
                    if state.get(room) == "failed":
                        assert bg == 0, x  # a Failed room's drain
                    n_bg += bg
                    if last == "1":
                        state.pop(room, None)  # the request ends; the id may be reused
    assert n_bg > 50  # not vacuous


def test_pick_tags_on_a_hand_case():
    lines = []
    q, meta, failed, fails, t = scav(lines=lines)
    note9(meta, "S", 100.0, 0, 3)
    note9(meta, "K", 200.0, 0, 3)
    q._scav.add("S")
    ev = Ev(False)
    q.put(chunk("K", 1, ev=ev, last=True))
    q.put(chunk("S", 1, last=True))
    assert q.get().room == "S"
    ev.done = True
    assert q.get().room == "K"
    picks = [x for x in lines if " pick " in x]
    assert picks[0].endswith(" bg=1 kept_ready=0") and picks[1].endswith(" bg=0 kept_ready=1")


def test_frozen_arms_pick_lines_have_no_tags():
    for arm in FROZEN:
        assert not any(" kept_ready=" in x for x in _run_stream(e9, arm, 3)[2])


# ---- the background wait (D336 I3)

class CountEv:
    """Not ready for the first n queries, then ready."""
    def __init__(self, n):
        self.n = n

    def query(self):
        self.n -= 1
        return self.n < 0


BGWAIT = re.compile(r"^TRANSFER_ORDER bgwait shard=0 room=(\S+) seq=(\d+) bg_room=(\S+) bg_t0=(\S+) bg_t1=(\S+) "
                    r"head=(\S+) wait_ub_s=(\S+) now=(\S+)$")


def _bgwait(lines):
    return [BGWAIT.match(x).groups() for x in lines if " bgwait " in x]


def test_bgwait_after_a_background_chunk_bounds_the_kept_head_wait():
    lines = []
    q, meta, failed, fails, t = scav(lines=lines)
    note9(meta, "S", 100.0, 0, 3)
    note9(meta, "K", 200.0, 0, 3)
    q._scav.add("S")
    ev = Ev(False)
    t[0] = 0.5
    q.put(chunk("K", 1, ev=ev))  # K's head enqueued at 0.5, not ready
    q.put(chunk("S", 1))
    q.put(chunk("S", 1))
    t[0] = 1.0
    assert q.get().room == "S" and _bgwait(lines) == []  # background pick at 1.0
    ev.done = True
    t[0] = 3.0  # the worker comes back at 3.0: S's chunk was in flight over [1, 3]
    assert q.get().room == "K"
    assert _bgwait(lines) == [("K", "0", "S", "1.000000", "3.000000", "0.500000", "2.000000", "3.000000")]
    i = next(j for j, x in enumerate(lines) if " bgwait " in x)
    assert " pick " in lines[i + 1] and "room=K" in lines[i + 1]  # logged just before its pick line
    assert q.get().room == "S" and len(_bgwait(lines)) == 1  # a background pick logs nothing
    # a head that arrives during the background send: the bound starts when it became head
    t[0] = 3.2  # S's second chunk went out at 3.0
    q.put(chunk("K", 1))
    t[0] = 4.0
    assert q.get().room == "K"
    assert _bgwait(lines)[-1][5:7] == ("3.200000", "0.800000")


def test_bgwait_for_every_kept_head_ready_behind_one_background_chunk():
    lines = []
    q, meta, failed, fails, t = scav(lines=lines)
    note9(meta, "S", 100.0, 0, 3)
    note9(meta, "K1", 150.0, 0, 3)
    note9(meta, "K2", 200.0, 0, 3)
    q._scav.add("S")
    e1, e2 = Ev(False), Ev(False)
    q.put(chunk("K1", 1, ev=e1, last=True))
    t[0] = 0.2
    q.put(chunk("K2", 1, ev=e2, last=True))
    q.put(chunk("S", 1))
    t[0] = 1.0
    assert q.get().room == "S"
    e1.done = e2.done = True
    t[0] = 2.0
    assert [q.get().room for _ in range(2)] == ["K1", "K2"]
    got = _bgwait(lines)
    assert [g[0] for g in got] == ["K1", "K2"] and {g[6] for g in got} == {"1.000000"}


def test_no_bgwait_for_a_rooms_next_chunk_that_became_head_after_the_background_send():
    lines = []
    q, meta, failed, fails, t = scav(lines=lines)
    note9(meta, "S", 100.0, 0, 3)
    note9(meta, "K", 200.0, 0, 3)
    q._scav.add("S")
    e1 = Ev(False)
    q.put(chunk("K", 1, ev=e1))
    q.put(chunk("K", 1, last=True))  # queued early and ready, but only head once the first chunk leaves
    q.put(chunk("S", 1))
    t[0] = 1.0
    assert q.get().room == "S"
    e1.done = True
    t[0] = 2.0
    assert [q.get().room for _ in range(2)] == ["K", "K"]
    assert [g[1] for g in _bgwait(lines)] == ["0"]  # the first chunk only


def test_no_bgwait_when_the_worker_waited_or_the_last_pick_was_kept():
    lines = []
    q, meta, failed, fails, t = scav(lines=lines)
    note9(meta, "S", 100.0, 0, 3)
    note9(meta, "K", 200.0, 0, 5)
    q._scav.add("S")
    q.put(chunk("K", 1, ev=CountEv(2)))  # not ready at the next two scans
    q.put(chunk("S", 1))
    assert q.get().room == "S"
    t[0] = 1.0
    assert q.get().room == "K"  # found only after a condition wait: it was not ready when S's chunk ended
    q.put(chunk("K", 1))
    assert q.get().room == "K"  # kept after kept
    assert _bgwait(lines) == []


def test_frozen_arms_never_log_bgwait():
    for arm in FROZEN:
        for seed in range(30):
            assert not any(" bgwait " in x for x in _run_stream(e9, arm, seed)[2])


def test_bgwait_on_seeded_streams_is_bounded_by_the_background_send():
    n = 0
    for order in e9.SCAV_ORDERS:
        for seed in range(40):
            lines, _, _ = _scav_stream(order, 1.0, seed)
            for *_, t0, t1, _enq, ub, _now in _bgwait(lines):  # a reused room id may follow its own last chunk
                assert 0.0 <= float(ub) <= float(t1) - float(t0) + 2e-6
                n += float(ub) > 0
    assert n > 20  # not vacuous


# ---- edf_late

def test_edf_late_picks_as_edf_and_aborts_only_past_the_deadline():
    lines = []
    t = [0.0]
    q, meta, failed, fails = make(e9, "edf_late", step=0.01, clock=lambda: t[0], lines=lines)
    note9(meta, "a", 5.0, 0, 1)
    note9(meta, "b", 3.0, 2, 1)
    note9(meta, "c", 0.5, 1, 1)
    for r in ("a", "b", "c"):
        q.put(chunk(r, 1, last=True))
    t[0] = 0.49  # 0.50: not past c's deadline
    assert q.get().room == "c" and fails == []
    q.put(chunk("d", 1, last=True))
    note9(meta, "d", 0.495, 0, 1)
    t[0] = 0.49  # 0.50 > 0.495
    c = q.get()
    assert [r for r, _ in fails] == ["d"] and c.room == "d"
    assert fails[0][1].startswith(e9.FAIL_PREFIX + " late ")
    assert [q.get().room for _ in range(2)] == ["b", "a"]
    assert any(x.endswith("kind=late") and "order=edf_late" in x and "g=0.000000" in x for x in lines)
    assert not any(" scav " in x for x in lines)


# ---- fifo_late (E9 amendment A1, D343)

def test_fifo_late_picks_the_global_head_and_drops_a_late_room_at_its_first_pick():
    lines = []
    t = [0.0]
    q, meta, failed, fails = make(e9, "fifo_late", step=0.01, clock=lambda: t[0], lines=lines)
    note9(meta, "a", 5.0, 2, 2)
    note9(meta, "b", 0.5, 0, 1)
    note9(meta, "c", 5.0, 1, 1)
    q.put(chunk("a", 1, ev=Ev(False)))  # not ready: fifo serves it anyway (the worker then blocks, as stock)
    q.put(chunk("b", 1, last=True))
    q.put(chunk("c", 1, last=True))
    t[0] = 0.49  # 0.50 is not past b's deadline
    assert q.get().room == "a" and fails == []
    t[0] = 0.495  # 0.505 > 0.5: b is failed at the pick, then picked (the stock skip path drains it)
    assert q.get().room == "b" and [r for r, _ in fails] == ["b"]
    assert fails[0][1].startswith(e9.FAIL_PREFIX + " late ")
    line = next(x for x in lines if " mh_fail " in x)
    assert re.search(r"mh_fail shard=0 room=b order=fifo_late remaining=\d+ deadline=0\.500000 cap=0\.500000 "
                     r"g=0\.000000 step=0\.010000 now=0\.495000 kind=late$", line), line
    assert q.get().room == "c" and len(fails) == 1
    q.put(chunk("a", 1, last=True))
    t[0] = 4.995  # a's deadline 5.0: 5.005 > 5.0
    assert q.get().room == "a" and [r for r, _ in fails] == ["b", "a"]
    assert not any(" scav " in x or " bgwait " in x or "kept_ready=" in x for x in lines)


def _late_stream(order, seed, far=False):
    rng = random.Random(seed)
    t, lines = [100.0], []
    q, meta, failed, fails = make(e9, order, step=0.01, lines=lines, clock=lambda: t[0], perf=lambda: t[0],
                                  sleep=lambda s: None, cpu=lambda: 0.0)
    picks, n_in, picked = [], 0, []
    for _ in range(150):
        t[0] += rng.uniform(0.0, 0.2)
        r = rng.random()
        if r < 0.5:
            room = rng.randrange(8)
            note9(meta, room, 1e9 if far else t[0] + rng.uniform(-0.5, 2.0), rng.choice([0, 1, 2]),
                  rng.randrange(1, 40))
            q.put(chunk(room, rng.randrange(0, 10), last=rng.random() < 0.3, ev=Ev(rng.random() < 0.5)))
            n_in += 1
        elif r < 0.55 and picked:
            q.put(picked.pop())
            n_in += 1
        elif n_in:
            c = q.get()
            picks.append((c.room, c.is_last_chunk))
            picked.append(c)
            n_in -= 1
    return picks, fails, lines


def test_fifo_late_is_fifo_when_no_room_is_late_and_fails_only_past_the_deadline():
    for seed in range(60):
        p_f, _, l_f = _late_stream("fifo", seed, far=True)
        p_l, f_l, l_l = _late_stream("fifo_late", seed, far=True)
        assert p_f == p_l and f_l == []
        assert [x.replace("order=fifo_late", "order=fifo") for x in l_l if " pick " in x] == \
            [x for x in l_f if " pick " in x]
    n = 0
    for seed in range(60):
        _, fails, lines = _late_stream("fifo_late", seed)
        fl = [x for x in lines if " mh_fail " in x]
        assert len(fl) == len(fails)
        for x in fl:
            f = dict(re.findall(r"(\w+)=(\S+)", x))
            assert f["kind"] == "late" and float(f["now"]) + float(f["step"]) > float(f["deadline"])
        n += len(fails)
    assert n > 20  # not vacuous


# ---- fifo_mh (D344)

def _state(order, seed):
    """One queue state: up to 12 rooms with chunks queued, all ready, random deadlines, at a slow fixed rate."""
    rng = random.Random(seed)
    lines = []
    q, meta, failed, fails = make(e9, order, step=0.01, lines=lines, clock=lambda: 100.0,
                                  cfg_kw={"mh_rate_bps": rng.choice([2e4, 1e5])})
    for room in range(rng.randrange(2, 13)):
        note9(meta, room, 100.0 + rng.uniform(-0.2, 3.0) if rng.random() < 0.9 else None, rng.choice([0, 1, 2]),
              rng.randrange(1, 60))
        for _ in range(rng.randrange(1, 3)):
            q.put(chunk(room, rng.randrange(1, 20)))
    return q, fails, lines


def test_fifo_mh_fails_exactly_mh_opts_victims_and_sends_in_fifo_order():
    n = 0
    for seed in range(200):
        qa, fa, la = _state("mh", seed)
        qb, fb, lb_ = _state("fifo_mh", seed)
        head = min(qb._rooms, key=lambda r: qb._rooms[r][0][0])
        qa.get()
        cb = qb.get()
        assert fa == fb  # the same victims, the same reasons
        assert [x for x in la if " mh_fail " in x] == [x for x in lb_ if " mh_fail " in x]  # kind unset in both
        assert cb.room == head  # FIFO's send order: the global head, failed or not (the stock path drains it)
        n += len(fa)
    assert n > 50  # not vacuous


def test_fifo_mh_picks_the_global_head_ready_or_not():
    lines = []
    q, meta, failed, fails = make(e9, "fifo_mh", step=0.01, clock=lambda: 0.0, lines=lines,
                                  cfg_kw={"mh_rate_bps": 1e9})
    note9(meta, "a", 9.0, 2, 1)
    note9(meta, "b", 1.0, 0, 1)
    q.put(chunk("a", 1, last=True, ev=Ev(False)))
    q.put(chunk("b", 1, last=True))
    assert [q.get().room, q.get().room] == ["a", "b"] and fails == []
    assert all("order=fifo_mh" in x for x in lines if " pick " in x)
    assert not any("kept_ready=" in x or " scav " in x for x in lines)


# ---- config

def test_config_requirements_and_refusals():
    ok = dict(order="mh_scav", mh_rate_bps=2.16e9, decode_step_s=0.01, scav_order="cap", scav_g=1.0)
    e9.Config(**ok)
    for bad in ({"mh_rate_bps": None}, {"decode_step_s": None}, {"scav_order": None}, {"scav_order": "lifo"},
                {"scav_g": None}, {"scav_g": 3.0}, {"throttle_bps": 3e8}):
        with pytest.raises(ValueError):
            e9.Config(**(ok | bad))
    e9.Config(order="edf_late", decode_step_s=0.01)
    for bad in ({"decode_step_s": None}, {"throttle_bps": 3e8}, {"mh_rate_bps": 2e9}, {"scav_g": 1.0},
                {"scav_order": "cap"}):
        with pytest.raises(ValueError):
            e9.Config(**({"order": "edf_late", "decode_step_s": 0.01} | bad))
    for order in ("fifo", "edf", "mh", "fifo_late"):
        with pytest.raises(ValueError):
            e9.Config(order=order, decode_step_s=0.01, scav_g=1.0)
    e9.Config(order="fifo_late", decode_step_s=0.01)
    e9.Config(order="fifo_mh", decode_step_s=0.01, mh_rate_bps=2.16e9)
    for bad in ({"decode_step_s": None}, {"mh_rate_bps": None}, {"throttle_bps": 3e8}, {"scav_g": 2.0}):
        with pytest.raises(ValueError):
            e9.Config(**({"order": "fifo_mh", "decode_step_s": 0.01, "mh_rate_bps": 2.16e9} | bad))
    for bad in ({"decode_step_s": None}, {"throttle_bps": 3e8}, {"mh_rate_bps": 2e9}, {"scav_order": "arrival"}):
        with pytest.raises(ValueError):
            e9.Config(**({"order": "fifo_late", "decode_step_s": 0.01} | bad))
    e9.Config(order="mh", decode_step_s=0.01, mh_rate_bps=2e9)  # mh_opt as in E5
    e9.Config(**(ok | {"scav_g": math.inf, "scav_order": "arrival"}))  # mh_reorder (D336 I1)
    e9.Config(**(ok | {"scav_g": math.inf, "scav_order": "srpt"}))
    for order in ("cap", "mh"):  # undefined without a cap (D336 ruling 3)
        with pytest.raises(ValueError, match="undefined without a cap"):
            e9.Config(**(ok | {"scav_g": math.inf, "scav_order": order}))
    assert e9.Config.from_env({"SGLANG_TRANSFER_ORDER": "mh_scav", "SGLANG_TRANSFER_ORDER_MH_RATE_BPS": "2.16e9",
                               "SGLANG_TRANSFER_ORDER_DECODE_STEP_S": "0.0100",
                               "SGLANG_TRANSFER_ORDER_SCAV_ORDER": "arrival",
                               "SGLANG_TRANSFER_ORDER_SCAV_G": "inf"}).scav_g == math.inf


def test_config_from_env_and_its_line():
    env = {"SGLANG_TRANSFER_ORDER": "mh_scav", "SGLANG_TRANSFER_ORDER_MH_RATE_BPS": "2160000000.0",
           "SGLANG_TRANSFER_ORDER_DECODE_STEP_S": "0.0100", "SGLANG_TRANSFER_ORDER_SCAV_ORDER": "Arrival",
           "SGLANG_TRANSFER_ORDER_SCAV_G": "2", "SGLANG_TRANSFER_ORDER_THROTTLE_BPS": ""}
    c = e9.Config.from_env(env)
    assert (c.order, c.scav_order, c.scav_g, c.mh_rate_bps) == ("mh_scav", "arrival", 2.0, 2.16e9)
    assert "scav_order='arrival', scav_g=2.0" in repr(c)
    c = e9.Config.from_env({"SGLANG_TRANSFER_ORDER": "fifo", "SGLANG_TRANSFER_ORDER_SCAV_ORDER": "",
                            "SGLANG_TRANSFER_ORDER_SCAV_G": ""})
    assert c.scav_order is None and c.scav_g is None  # run_e5.sh sets both empty on every other arm


# ---- the rank-to-budget constant (S.2)

def test_rank_budget_matches_the_slice_class_table():
    ms = _load("make_slice_e9", ROOT / "proto" / "deadline" / "make_slice.py")
    rank = {"short": 0, "long": 1, "very_long": 2}
    src = (ROOT / "proto" / "engine_shed" / "replay_direct.py").read_text()
    assert 'RANK = {"short": 0, "long": 1, "very_long": 2}' in src
    assert e9.RANK_BUDGET == {rank[name]: budget for name, budget, _ in ms.CLASSES}
    metas = sorted((ROOT / "results" / "engine_e5" / "v3" / "slices" / "v3").glob("c0.1_w*.jsonl.meta.json"))
    for m in metas:  # git-ignored; checked when present
        assert e9.RANK_BUDGET == {rank[n]: b for n, b, _ in json.loads(m.read_text())["classes"]}, m


# ---- E5's scorer reads the abort lines as order drops

def test_e5_scorer_counts_cap_and_late_aborts_as_order_drops():
    S = _load("e5_score_e9", ROOT / "proto" / "engine_shed" / "e5_score.py")
    log = ("TRANSFER_ORDER mh_fail shard=0 room=11 order=mh_scav remaining=5 deadline=1.0 cap=3.0 g=1.0 step=0.01 "
           "now=3.0 kind=cap\nTRANSFER_ORDER mh_fail shard=0 room=12 order=edf_late remaining=5 deadline=1.0 "
           "cap=1.0 g=0.0 step=0.01 now=1.0 kind=late\n")
    recs = [{"room": 11, "error": e9.FAIL_PREFIX + " cap (...)", "http_status": 200, "finish": "abort"},
            {"room": 12, "error": "x", "http_status": 200, "finish": "abort"}]
    assert S.classify(recs, log)["order_drop"] == 2


# ---- the patch

def _sections(text):
    return re.findall(r"^diff --git a/(\S+) b/", text, flags=re.M)


def test_patch_module_equals_source_and_head_equals_e5s_0006():
    text = PATCH_E9.read_text()
    assert _module_from_patch(text) == SRC_E9.read_text()
    marker = "diff --git a/" + INSTALLED
    assert text.split(marker, 1)[0] == PATCH_E5.read_text().split(marker, 1)[0]
    assert _sections(text) == _sections(PATCH_E5.read_text())


def test_regenerator_reproduces_the_patch():
    before = PATCH_E9.read_text()
    subprocess.run([sys.executable, str(PATCH_DIR_E9 / "make_patch.py")], check=True, capture_output=True)
    assert PATCH_E9.read_text() == before


def test_patch_dirs_do_not_mix():
    assert sorted(p.name for p in PATCH_DIR_E9.glob("*.patch")) == ["0006-transfer-order-e9.patch"]
    readme = (PATCH_DIR_E9 / "README.md").read_text()
    assert all(n in readme for n in ("0001-engine-deadline-field.patch", "0005-shed-late.patch",
                                     "0006-transfer-order-e9.patch"))


def _clone():
    for path in (os.environ.get("HIMYSLOS_SGLANG_1B38828"), str(ROOT / "proto" / "deadline" / "upstream" / "sglang")):
        if path and Path(path, ".git").exists():
            ok = subprocess.run(["git", "-C", path, "cat-file", "-t", COMMIT], capture_output=True, text=True)
            if ok.returncode == 0 and ok.stdout.strip() == "commit":
                return Path(path)
    return None


@pytest.mark.skipif(_clone() is None or shutil.which("git") is None, reason="no git clone holding 1b38828")
def test_e9_patch_applies_on_1b38828_after_0001_and_0005(tmp_path):
    import ast
    clone = _clone()
    pdir = ROOT / "proto" / "deadline" / "patches_1b38828"
    patches = [pdir / "0001-engine-deadline-field.patch", pdir / "0005-shed-late.patch", PATCH_E9]
    new_files = {"python/sglang/srt/disaggregation/deadline_shed.py", INSTALLED}
    files = sorted({p for patch in patches for p in _sections(patch.read_text())} - new_files)
    for f in files:
        dst = tmp_path / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(subprocess.run(["git", "-C", str(clone), "show", f"{COMMIT}:{f}"], check=True,
                                       capture_output=True).stdout)
    for p in patches:
        subprocess.run(["git", "apply", "--check", str(p)], cwd=tmp_path, check=True)
        subprocess.run(["git", "apply", str(p)], cwd=tmp_path, check=True)
    for f in files + sorted(new_files):
        ast.parse((tmp_path / f).read_text(), filename=f)
    assert (tmp_path / INSTALLED).read_text() == SRC_E9.read_text()


# ---- run_e5.sh (stub servers, the stub lab)

def _e9_tree(lb):
    to = lb.home / "himyslos-gpu" / "engine" / "sglang_e5" / "sglang" / "srt" / "disaggregation" / "transfer_order.py"
    to.write_text(SRC_E9.read_text())


def _run(lb, *items, **env):
    e = {"HOME": str(lb.home), "PATH": lb.path} | env
    return subprocess.run(["bash", str(lb.src / "run_e5.sh"), "dry", *items], env=e, capture_output=True,
                          text=True, timeout=60)


def test_run_e5_e9_arms_environment(lab):  # noqa: F811
    _e9_tree(lab)
    items = ["run:mh_scav:e9s_c0.1_w0_mh_scav:e5c/c0.1_x0.jsonl", "run:edf_late:e9s_c0.1_w0_edf_late:e5c/c0.1_x0.jsonl",
             "run:mh_opt:e9s_c0.1_w0_mh_opt:e5c/c0.1_x0.jsonl", "run:fifo:e9s_c0.1_w0_fifo:e5c/c0.1_x0.jsonl"]
    r = _run(lab, *items, R_OPT="2160000000.0", SCAV_ORDER="cap", SCAV_G="1")
    assert r.returncode == 0, r.stdout + r.stderr
    d = lab.runs / "dry"
    env = (d / "e9s_c0.1_w0_mh_scav" / "server_env.txt").read_text()
    for want in ("SGLANG_TRANSFER_ORDER=mh_scav\n", "SGLANG_TRANSFER_ORDER_MH_RATE_BPS=2160000000.0\n",
                 "SGLANG_TRANSFER_ORDER_SCAV_ORDER=cap\n", "SGLANG_TRANSFER_ORDER_SCAV_G=1\n",
                 "SGLANG_TRANSFER_ORDER_DECODE_STEP_S=0.0100\n", "SGLANG_TRANSFER_ORDER_THROTTLE_BPS=\n"):
        assert want in env, want
    assert "--transfer-order mh " in (d / "e9s_c0.1_w0_mh_scav" / "replay" / "argv.txt").read_text()
    assert "SCAV_ORDER=cap SCAV_G=1" in (d / "e9s_c0.1_w0_mh_scav" / "provenance.txt").read_text()
    env = (d / "e9s_c0.1_w0_edf_late" / "server_env.txt").read_text()
    assert "SGLANG_TRANSFER_ORDER=edf_late\n" in env and "SGLANG_TRANSFER_ORDER_MH_RATE_BPS=\n" in env
    assert "SGLANG_TRANSFER_ORDER_SCAV_ORDER=\n" in env and "SGLANG_TRANSFER_ORDER_SCAV_G=\n" in env
    assert "--transfer-order edf " in (d / "e9s_c0.1_w0_edf_late" / "replay" / "argv.txt").read_text()
    for arm, order in (("mh_opt", "mh"), ("fifo", "fifo")):
        env = (d / f"e9s_c0.1_w0_{arm}" / "server_env.txt").read_text()
        assert f"SGLANG_TRANSFER_ORDER={order}\n" in env and "SGLANG_TRANSFER_ORDER_SCAV_ORDER=\n" in env


def test_run_e5_mh_reorder_is_mh_scav_at_g_inf(lab):  # noqa: F811
    _e9_tree(lab)
    items = ["run:mh_reorder:e9s_c0.1_w0_mh_reorder:e5c/c0.1_x0.jsonl",
             "run:mh_scav:e9s_c0.1_w0_mh_scav:e5c/c0.1_x0.jsonl"]
    r = _run(lab, *items, R_OPT="2160000000.0", SCAV_ORDER="srpt", SCAV_G="1")
    assert r.returncode == 0, r.stdout + r.stderr
    d = lab.runs / "dry"
    env = (d / "e9s_c0.1_w0_mh_reorder" / "server_env.txt").read_text()
    for want in ("SGLANG_TRANSFER_ORDER=mh_scav\n", "SGLANG_TRANSFER_ORDER_MH_RATE_BPS=2160000000.0\n",
                 "SGLANG_TRANSFER_ORDER_SCAV_ORDER=srpt\n", "SGLANG_TRANSFER_ORDER_SCAV_G=inf\n"):
        assert want in env, want
    assert "--transfer-order mh " in (d / "e9s_c0.1_w0_mh_reorder" / "replay" / "argv.txt").read_text()
    prov = (d / "e9s_c0.1_w0_mh_reorder" / "provenance.txt").read_text()
    assert "SGLANG_TRANSFER_ORDER=mh_scav " in prov
    assert "SCAV_ORDER=srpt SCAV_G=inf ARM=mh_reorder CHOSEN=srpt (E9 S)" in prov
    prov = (d / "e9s_c0.1_w0_mh_scav" / "provenance.txt").read_text()
    assert "SCAV_ORDER=srpt SCAV_G=1 ARM=mh_scav CHOSEN=srpt" in prov
    assert "SGLANG_TRANSFER_ORDER_SCAV_G=1\n" in (d / "e9s_c0.1_w0_mh_scav" / "server_env.txt").read_text()
    r = _run(lab, items[0], R_OPT="2160000000.0", SCAV_ORDER="srpt")  # SCAV_G unset: mh_reorder needs none
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("chosen,runs", [("cap", "arrival"), ("mh", "arrival"), ("arrival", "arrival"),
                                         ("srpt", "srpt")])
def test_run_e5_mh_reorder_background_order_follows_ruling_3(lab, chosen, runs):  # noqa: F811
    _e9_tree(lab)
    items = ["run:mh_reorder:e9s_c0.1_w0_mh_reorder:e5c/c0.1_x0.jsonl",
             "run:mh_scav:e9s_c0.1_w0_mh_scav:e5c/c0.1_x0.jsonl"]
    r = _run(lab, *items, R_OPT="2160000000.0", SCAV_ORDER=chosen, SCAV_G="1")
    assert r.returncode == 0, r.stdout + r.stderr
    d = lab.runs / "dry"
    assert f"SGLANG_TRANSFER_ORDER_SCAV_ORDER={runs}\n" in (d / items[0].split(":")[2] / "server_env.txt").read_text()
    assert (f"SCAV_ORDER={runs} SCAV_G=inf ARM=mh_reorder CHOSEN={chosen} (E9 S)"
            in (d / items[0].split(":")[2] / "provenance.txt").read_text())
    assert f"SGLANG_TRANSFER_ORDER_SCAV_ORDER={chosen}\n" in (d / items[1].split(":")[2] / "server_env.txt").read_text()
    env = {"SGLANG_TRANSFER_ORDER": "mh_scav", "SGLANG_TRANSFER_ORDER_MH_RATE_BPS": "2160000000.0",
           "SGLANG_TRANSFER_ORDER_DECODE_STEP_S": "0.0100", "SGLANG_TRANSFER_ORDER_SCAV_ORDER": runs,
           "SGLANG_TRANSFER_ORDER_SCAV_G": "inf"}
    assert e9.Config.from_env(env).scav_order == runs  # the server accepts what run_e5.sh sends


def test_run_e5_mh_reorder_refusals(lab):  # noqa: F811
    item = "run:mh_reorder:e9s_c0.1_w0_mh_reorder:e5c/c0.1_x0.jsonl"
    ok = {"R_OPT": "2160000000.0", "SCAV_ORDER": "cap"}
    r = _run(lab, item, **ok)
    assert r.returncode == 2 and "has no order mh_scav" in r.stdout and not lab.runs.exists()
    to = lab.home / "himyslos-gpu" / "engine" / "sglang_e5" / "sglang" / "srt" / "disaggregation" / "transfer_order.py"
    to.write_text(SRC_E9.read_text().replace("SCAV_GS = (1.0, 2.0, math.inf)", "SCAV_GS = (1.0, 2.0)"))
    r = _run(lab, item, **ok)  # an E9 tree from before D336
    assert r.returncode == 2 and "does not accept SCAV_G=inf" in r.stdout and not lab.runs.exists()
    _e9_tree(lab)
    for bad, msg in (({"R_OPT": ""}, "needs R_OPT"), ({"SCAV_ORDER": ""}, "needs SCAV_ORDER"),
                     ({"THR": "3e8"}, "cannot run with THR")):
        r = _run(lab, item, **(ok | bad))
        assert r.returncode == 2 and msg in r.stdout and not lab.runs.exists(), (bad, r.stdout)


def test_run_e5_e9_refusals(lab):  # noqa: F811
    item = "run:mh_scav:e9s_c0.1_w0_mh_scav:e5c/c0.1_x0.jsonl"
    ok = {"R_OPT": "2160000000.0", "SCAV_ORDER": "cap", "SCAV_G": "1"}
    r = _run(lab, item, **ok)  # the E5 tree's transfer_order.py knows no mh_scav
    assert r.returncode == 2 and "has no order mh_scav" in r.stdout and not lab.runs.exists()
    _e9_tree(lab)
    for bad, msg in (({"R_OPT": ""}, "needs R_OPT"), ({"SCAV_ORDER": "lifo"}, "needs SCAV_ORDER"),
                     ({"SCAV_G": "3"}, "needs SCAV_G"), ({"THR": "3e8"}, "cannot run with THR")):
        r = _run(lab, item, **(ok | bad))
        assert r.returncode == 2 and msg in r.stdout and not lab.runs.exists(), (bad, r.stdout)
    r = _run(lab, "run:edf_late:e9s_c0.1_w0_edf_late:e5c/c0.1_x0.jsonl", THR="3e8")
    assert r.returncode == 2 and "cannot run with THR" in r.stdout


# ---- run_e9.sh, the E9 S v1.0 launcher (D342 M3)

def _run9(lb, *args, **env):
    shutil.copy(ROOT / "proto" / "engine_shed" / "run_e9.sh", lb.src)
    e = {"HOME": str(lb.home), "PATH": lb.path} | env
    return subprocess.run(["bash", str(lb.src / "run_e9.sh"), *args], env=e, capture_output=True, text=True,
                          timeout=60)


def test_run_e9_asserts_v1_settings_before_any_server(lab):  # noqa: F811
    _e9_tree(lab)
    item = "run:mh_scav:e9s_c0.1_w0_mh_scav:e5c/c0.1_x0.jsonl"
    ok = {"R_OPT": "2160000000.0", "SCAV_ORDER": "arrival", "SCAV_G": "2"}
    for bad, msg in (({"SCAV_ORDER": "srpt"}, "needs SCAV_ORDER=arrival"), ({"SCAV_ORDER": ""}, "SCAV_ORDER=arrival"),
                     ({"SCAV_G": "1"}, "needs SCAV_G=2"), ({"SCAV_G": "2.0"}, "needs SCAV_G=2")):
        r = _run9(lab, "v3_e9s", item, **(ok | bad))
        assert r.returncode == 2 and msg in r.stdout and not lab.runs.exists(), (bad, r.stdout)
    for args, msg in ((["dry", item], "v3_e9s run root"), (["v3_e9s"], "no items"),
                      (["v3_e9s", "run:edf_late:e9s_c0.1_w0_edf_late:e5c/c0.1_x0.jsonl"], "not an E9 run item"),
                      (["v3_e9s", "run:mh_scav:e9s_c0.1_w0_mh_opt:e5c/c0.1_x0.jsonl"], "the name does not match"),
                      (["v3_e9s", "stock:x:e5c/c0.1_x0.jsonl"], "not an E9 run item")):
        r = _run9(lab, *args, **ok)
        assert r.returncode == 2 and msg in r.stdout and not lab.runs.exists(), (args, r.stdout)


def test_run_e9_passes_v1_settings_to_run_e5(lab):  # noqa: F811
    _e9_tree(lab)
    items = ["run:mh_scav:e9s_c0.1_w0_mh_scav:e5c/c0.1_x0.jsonl",
             "run:mh_reorder:e9s_c0.1_w0_mh_reorder:e5c/c0.1_x0.jsonl", "run:fifo:e9s_c0.1_w0_fifo:e5c/c0.1_x0.jsonl"]
    r = _run9(lab, "v3_e9s", *items, R_OPT="2160000000.0", SCAV_ORDER="arrival", SCAV_G="2")
    assert r.returncode == 0, r.stdout + r.stderr
    d = lab.runs / "v3_e9s"
    env = (d / "e9s_c0.1_w0_mh_scav" / "server_env.txt").read_text()
    assert "SGLANG_TRANSFER_ORDER_SCAV_ORDER=arrival\n" in env and "SGLANG_TRANSFER_ORDER_SCAV_G=2\n" in env
    env = (d / "e9s_c0.1_w0_mh_reorder" / "server_env.txt").read_text()
    assert "SGLANG_TRANSFER_ORDER_SCAV_ORDER=arrival\n" in env and "SGLANG_TRANSFER_ORDER_SCAV_G=inf\n" in env
    assert "SGLANG_TRANSFER_ORDER_SCAV_G=\n" in (d / "e9s_c0.1_w0_fifo" / "server_env.txt").read_text()


def test_run_e5_fifo_late_and_fifo_mh_environment_provenance_and_refusals(lab):  # noqa: F811
    items = ["run:fifo_late:e9s_c0.1_w0_fifo_late:e5c/c0.1_x0.jsonl",
             "run:fifo_mh:e9s_c0.1_w0_fifo_mh:e5c/c0.1_x0.jsonl"]
    r = _run(lab, items[0])  # the E5 tree knows neither order
    assert r.returncode == 2 and "has no order fifo_late" in r.stdout and not lab.runs.exists()
    _e9_tree(lab)
    for item, bad, msg in ((items[0], {"THR": "3e8"}, "cannot run with THR"), (items[1], {"R_OPT": ""}, "needs R_OPT"),
                           (items[1], {"THR": "3e8"}, "cannot run with THR")):
        r = _run(lab, item, **({"R_OPT": "2160000000.0"} | bad))
        assert r.returncode == 2 and msg in r.stdout and not lab.runs.exists(), (item, r.stdout)
    r = _run9(lab, "v3_e9s", *items, R_OPT="2160000000.0", SCAV_ORDER="arrival", SCAV_G="2")
    assert r.returncode == 0, r.stdout + r.stderr
    d = lab.runs / "v3_e9s"
    env = (d / "e9s_c0.1_w0_fifo_late" / "server_env.txt").read_text()
    for want in ("SGLANG_TRANSFER_ORDER=fifo_late\n", "SGLANG_TRANSFER_ORDER_MH_RATE_BPS=\n",
                 "SGLANG_TRANSFER_ORDER_SCAV_ORDER=\n", "SGLANG_TRANSFER_ORDER_SCAV_G=\n",
                 "SGLANG_TRANSFER_ORDER_DECODE_STEP_S=0.0100\n"):
        assert want in env, want
    assert "--transfer-order edf " in (d / "e9s_c0.1_w0_fifo_late" / "replay" / "argv.txt").read_text()
    assert "SGLANG_TRANSFER_ORDER=fifo_late THR=off" in (d / "e9s_c0.1_w0_fifo_late" / "provenance.txt").read_text()
    env = (d / "e9s_c0.1_w0_fifo_mh" / "server_env.txt").read_text()
    assert "SGLANG_TRANSFER_ORDER=fifo_mh\n" in env and "SGLANG_TRANSFER_ORDER_MH_RATE_BPS=2160000000.0\n" in env
    assert "SGLANG_TRANSFER_ORDER_SCAV_ORDER=\n" in env
    assert "--transfer-order mh " in (d / "e9s_c0.1_w0_fifo_mh" / "replay" / "argv.txt").read_text()
    prov = (d / "e9s_c0.1_w0_fifo_mh" / "provenance.txt").read_text()
    assert "SGLANG_TRANSFER_ORDER=fifo_mh THR=off EWMA_INIT=4.77e8 MH_RATE_BPS=2160000000.0" in prov


def test_run_e9_asserts_the_rate_and_no_throttle(lab):  # noqa: F811
    _e9_tree(lab)
    item = "run:fifo:e9s_c0.1_w0_fifo:e5c/c0.1_x0.jsonl"
    ok = {"R_OPT": "2160000000.0", "SCAV_ORDER": "arrival", "SCAV_G": "2"}
    for bad, msg in (({"R_OPT": ""}, "needs R_OPT=2160000000.0"), ({"R_OPT": "2.16e9"}, "needs R_OPT=2160000000.0"),
                     ({"THR": "3e8"}, "THR must be empty")):
        r = _run9(lab, "v3_e9s", item, **(ok | bad))
        assert r.returncode == 2 and msg in r.stdout and not lab.runs.exists(), (bad, r.stdout)
    assert _run9(lab, "v3_e9s", item, **ok).returncode == 0
