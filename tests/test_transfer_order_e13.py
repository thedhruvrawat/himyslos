"""E13's transfer order (proto/deadline/src/transfer_order_e13.py; docs/explore/HOT_FIRST_DESIGN.md sections 2 and 4,
D487). Proof of concept, under lab-engineer review.

Checked here:
- the E9 order suite (tests/test_transfer_order_e9.py, unchanged) run against the copy: every order-logic test of
  that file, loaded a second time with its module handle pointed at transfer_order_e13 (patch and run_e5.sh tests are
  E9's and stay there);
- every E9 order runs exactly as in E9's module on seeded streams: picks, failures and every log line (fifo, rfifo,
  class, srpt, edf, mh, mh_opt, mh_scav at each background order and G, edf_late, fifo_late, fifo_mh);
- hot_first and srpt_cap: tier order, cap order, a hand-computed 4-room pick sequence, the tau -> 0 order of section
  2.2 (port of tests/test_hotfirst_index.py), never a fail call, never an unready head while a ready head exists,
  nokey, the pick-line fields, the EWMA, determinism, O(n) work per pick, and a property test that hot_first's pick
  holds the largest index, against a reference written here and against the screen's HotScheme.hkey;
- least_late (the cascade arm): least normalized lateness first across classes, never a fail;
- the config of all seven E13 arms (docs/explore/E13_PLAN.md section 4) and its refusals.
"""

import importlib.util
import math
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_E9 = ROOT / "proto" / "deadline" / "src" / "transfer_order_e9.py"
SRC_E13 = ROOT / "proto" / "deadline" / "src" / "transfer_order_e13.py"
PAGE = 1000  # bytes per page, as in the E9 tests


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e9 = _load("transfer_order_e9_ref_e13", SRC_E9)
e13 = _load("transfer_order_e13", SRC_E13)
# A second, private copy of the E9 test file whose module handle points at the E13 copy.
T9 = _load("t9_on_e13", ROOT / "tests" / "test_transfer_order_e9.py")


ALT_MH = " alt_room=\\S+ alt_seq=\\S+ alt_d=\\S+ alt_class=\\S+ alt_b=\\S+ alt_bg=\\S+ alt_failed=\\S+"
ALT_CAP = " alt_room=\\S+ alt_seq=\\S+ alt_d=\\S+ alt_B=\\S+ alt_b=\\S+ alt_failed=\\S+"
AUDIT_TAIL = re.compile(r" key_now=\S+ d=\S+ failed=[01] key=\S+ alt=\S+" + ALT_MH  # mh_scav pick lines
                        + r" nready=\d+ pick_s=\S+ ready_ids=\S+$")
FIFO_TAIL = re.compile(r" nready=\d+ pick_s=\S+$")  # fifo pick lines (D493 W2, W14)


def e9_line(line):
    """An E13 log line in E9's format: mh_scav and fifo pick lines lose the appended E13 fields (HOT_FIRST_DESIGN
    4(d), D493); every other line is unchanged."""
    for order, tail in (("mh_scav", AUDIT_TAIL), ("fifo", FIFO_TAIL)):
        if " pick " in line and f" order={order} " in line:
            assert tail.search(line), line  # the fields are there, at the end
            return tail.sub("", line)
    return line


class _E9View(e13.OrderedTransferQueue):
    def __init__(self, *a, log=None, **kw):
        super().__init__(*a, log=(lambda x: log(e9_line(x))) if log is not None else None, **kw)


class _E13AsE9:
    """The E13 module as the E9 suite sees it: every name is E13's, except SCAV_ORDERS (the E9 suite loops over it with
    a fixed rate and finite G; E9's four background orders are those; least_late and edf are tested below) and the
    queue, whose log lines are passed through e9_line."""
    SCAV_ORDERS = e9.SCAV_ORDERS
    OrderedTransferQueue = _E9View

    def __getattr__(self, name):
        return getattr(e13, name)


T9.e9 = _E13AsE9()
chunk, Ev = T9.chunk, T9.Ev


# ---- the E9 suite against the copy

E9_ORDER_TESTS = [
    "test_victim_moves_to_background_and_is_never_failed_before_its_cap",
    "test_cap_abort_at_the_first_pick_past_the_cap_background_or_kept",
    "test_background_head_waits_for_every_ready_kept_head",
    "test_background_orders_on_a_hand_case",
    "test_mh_background_order_is_cap_order_when_nothing_is_late",
    "test_no_class_rank_means_no_cap_and_counts_nokey",
    "test_seeded_streams_fail_only_at_the_cap",
    "test_mh_reorder_g_inf_never_fails_a_request_on_seeded_streams",
    "test_pick_tags_no_background_send_while_a_kept_head_is_ready_and_no_return_to_kept",
    "test_pick_tags_on_a_hand_case",
    "test_frozen_arms_pick_lines_have_no_tags",
    "test_bgwait_after_a_background_chunk_bounds_the_kept_head_wait",
    "test_bgwait_for_every_kept_head_ready_behind_one_background_chunk",
    "test_no_bgwait_for_a_rooms_next_chunk_that_became_head_after_the_background_send",
    "test_no_bgwait_when_the_worker_waited_or_the_last_pick_was_kept",
    "test_frozen_arms_never_log_bgwait",
    "test_bgwait_on_seeded_streams_is_bounded_by_the_background_send",
    "test_edf_late_picks_as_edf_and_aborts_only_past_the_deadline",
    "test_fifo_late_picks_the_global_head_and_drops_a_late_room_at_its_first_pick",
    "test_fifo_late_is_fifo_when_no_room_is_late_and_fails_only_past_the_deadline",
    "test_fifo_mh_fails_exactly_mh_opts_victims_and_sends_in_fifo_order",
    "test_fifo_mh_picks_the_global_head_ready_or_not",
    "test_config_requirements_and_refusals",
    "test_config_from_env_and_its_line",
    "test_rank_budget_matches_the_slice_class_table",
    "test_e5_scorer_counts_cap_and_late_aborts_as_order_drops",
]


def _cases(fn):
    """Expand a test's stacked pytest.mark.parametrize marks into keyword sets."""
    sets = [{}]
    for mark in getattr(fn, "pytestmark", []):
        if mark.name != "parametrize":
            continue
        names = [n.strip() for n in mark.args[0].split(",")] if isinstance(mark.args[0], str) else list(mark.args[0])
        vals = [v if len(names) > 1 else (v,) for v in mark.args[1]]
        sets = [s | dict(zip(names, v, strict=True)) for s in sets for v in vals]
    return sets


E9_CASES = [(name, kw) for name in E9_ORDER_TESTS for kw in _cases(getattr(T9, name))]


def test_e9_order_suite_list_is_complete():
    """Every test of the E9 file is either run here or is about E9's patch, run script or E5 reference."""
    skipped = {n for n in dir(T9) if n.startswith("test_")} - set(E9_ORDER_TESTS)
    assert all(re.search(r"patch|regenerator|run_e|e5_module|frozen_orders_keep|frozen_arms_and_mh_opt|"
                         r"exercise_mh", n) for n in skipped), skipped


@pytest.mark.parametrize("name,kw", E9_CASES, ids=[f"{n}-{kw}" for n, kw in E9_CASES])
def test_e9_order_suite_on_the_copy(name, kw):
    getattr(T9, name)(**kw)


def test_e9_names_and_constants_kept():
    assert e13.ORDERS[:len(e9.ORDERS)] == e9.ORDERS and e13.ORDERS[len(e9.ORDERS):] == ("hot_first", "srpt_cap")
    assert e13.SCAV_ORDERS == e9.SCAV_ORDERS + ("least_late", "edf")
    for name in ("FAIL_PREFIX", "LOG_PREFIX", "STEP_ENV", "MH_RATE_ENV", "ORDER_ENV", "THROTTLE_ENV",
                 "EWMA_INIT_ENV", "SCAV_ORDER_ENV", "SCAV_G_ENV", "RANK_BUDGET", "SCAV_GS", "ALPHA_ENV"):
        assert getattr(e13, name) == getattr(e9, name), name
    assert e13.CAP_K == 2.0 and e13.TAU_MULT == 1.0


# ---- every E9 order equals E9's module on seeded streams

def _stream(mod, order, cfg_kw, seed, step=0.01):
    """Puts (some rooms without deadline or class), staging re-puts, readiness changes, sends and gets."""
    rng = random.Random(seed)
    t, lines = [1000.0], []
    q, meta, failed, fails = T9.make(mod, order, step=step, lines=lines, cfg_kw=cfg_kw, clock=lambda: t[0],
                                     perf=lambda: t[0], sleep=lambda s: None, cpu=lambda: 0.0)
    out, picked, events, n_in = [], [], [], 0
    for _ in range(120):
        t[0] += rng.uniform(0.0, 0.2)
        r = rng.random()
        if r < 0.45:
            room = rng.randrange(10)
            if rng.random() < 0.9:
                meta.note(room, deadline=t[0] + rng.uniform(-3.0, 3.0) if rng.random() < 0.95 else None,
                          priority=rng.choice([0, 1, 2, 0, 1, 2, None]), total_tokens=rng.randrange(1, 60),
                          page_size=1)
            ev = Ev(rng.random() < 0.6)
            events.append(ev)
            q.put(chunk(room, rng.randrange(0, 20), last=rng.random() < 0.3, ev=ev, tag=len(events)))
            n_in += 1
        elif r < 0.5 and picked:
            q.put(picked.pop())
            n_in += 1
        elif r < 0.6:
            for ev in events:
                if rng.random() < 0.3:
                    ev.done = True
        elif n_in:
            heads = [d[0][2] for d in q._rooms.values()]
            if not any(h.wait_event.done or h.room in failed for h in heads):
                rng.choice(heads).wait_event.done = True  # get() never blocks
            c = q.get()
            out.append((c.room, c.tag))
            n_in -= 1
            if rng.random() < 0.7:
                t0 = t[0]
                t[0] += rng.uniform(0.001, 0.2)
                q.after_send(c, t0)
            picked.append(c)
    q.summary()
    return out, fails, lines


E9_ARMS = ([("mh_scav", {"mh_rate_bps": 2e4, "scav_order": o, "scav_g": g}) for o in ("arrival", "cap", "srpt", "mh")
            for g in (1.0, 2.0)]
           + [("mh_scav", {"mh_rate_bps": 2e4, "scav_order": o, "scav_g": math.inf}) for o in ("arrival", "srpt")]
           + [("edf_late", {}), ("fifo_late", {}), ("fifo_mh", {"mh_rate_bps": 2e4})])


@pytest.mark.parametrize("arm", T9.FROZEN)
def test_e5_arms_equal_e9_module_on_seeded_streams(arm):
    for seed in range(100):
        out, fails, lines = T9._run_stream(e13, arm, seed)
        assert T9._run_stream(e9, arm, seed) == (out, fails, [e9_line(x) for x in lines]), f"arm {arm} seed {seed}"


@pytest.mark.parametrize("order,cfg_kw", E9_ARMS, ids=[f"{o}-{k}" for o, k in E9_ARMS])
def test_e9_arms_equal_e9_module_on_seeded_streams(order, cfg_kw):
    n_fail = 0
    for seed in range(60):
        a, b = _stream(e9, order, cfg_kw, seed), _stream(e13, order, cfg_kw, seed)
        b = (b[0], b[1], [e9_line(x) for x in b[2]])
        assert a == b, f"{order} {cfg_kw} seed {seed}"
        n_fail += len(a[1]) + sum(" scav " in x for x in a[2])
    assert n_fail > 5  # not vacuous: the streams fail rooms (finite G) or demote them (scav lines, G = inf)


# ---- E13 helpers

def make13(order, step=0.01, t=None, lines=None, init=1000.0, **cfg_kw):
    t = t if t is not None else [0.0]
    if order == "hot_first":
        cfg_kw.setdefault("ewma_init_bps", init)
    q, meta, failed, fails = T9.make(e13, order, step=step, lines=lines, cfg_kw=cfg_kw, clock=lambda: t[0],
                                     perf=lambda: t[0], sleep=lambda s: None, cpu=lambda: 0.0)
    return q, meta, failed, fails, t


def note(meta, room, deadline, klass, pages):
    meta.note(room, deadline=deadline, priority=klass, total_tokens=pages, page_size=1)


def picks(q, n):
    return [q.get().room for _ in range(n)]


def fields(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def put_rooms(q, meta, rooms):
    """rooms: (room, deadline, class rank, pages); one last chunk each, ready."""
    for room, dl, klass, pages in rooms:
        note(meta, room, dl, klass, pages)
        q.put(chunk(room, pages, last=True))


# ---- srpt_cap

def test_srpt_cap_capped_first_in_cap_order_then_fewest_bytes_then_nokey():
    """now 10, step 0.01, budgets 2/6/10, caps d + 2B. C1: short d 5, cap 9 (capped). C2: long d -3, cap 9 ... use
    distinct caps: C2 long d -4, cap 8 (capped, earlier). S1, S2: live, 3 and 1 pages. N: no class rank."""
    lines = []
    q, meta, failed, fails, t = make13("srpt_cap", t=[10.0], lines=lines)
    put_rooms(q, meta, [("N", 11.0, None, 1), ("S1", 12.0, 0, 3), ("C1", 5.0, 0, 9), ("S2", 30.0, 2, 1),
                        ("C2", -4.0, 1, 50)])
    assert picks(q, 5) == ["C2", "C1", "S2", "S1", "N"] and fails == []
    tiers = [fields(x)["tier"] for x in lines if " pick " in x]
    assert tiers == ["1", "1", "2", "2", "5"] and q.rate.w_nokey == 1
    assert all("h=" not in x and "pick_s=" in x for x in lines if " pick " in x)


def test_srpt_cap_unready_head_never_picked_while_a_ready_head_exists():
    q, meta, failed, fails, t = make13("srpt_cap", t=[10.0])
    ev = Ev(False)
    note(meta, "capped_small", 1.0, 0, 1)  # capped and smallest, but not ready
    q.put(chunk("capped_small", 1, last=True, ev=ev))
    put_rooms(q, meta, [("big", 100.0, 2, 30)])
    assert q.get().room == "big"
    ev.done = True
    assert q.get().room == "capped_small"


@pytest.mark.parametrize("order", ("srpt_cap", "hot_first"))
def test_equal_keys_go_by_enqueue_sequence(order):
    """Identical rooms (same deadline, class and size) in each tier: the earlier-enqueued head goes first."""
    for now, dl in ((10.0, 1.0), (0.0, 0.5), (0.0, 100.0)):  # capped; late or at risk; live with slack
        q, meta, failed, fails, t = make13(order, t=[now])
        put_rooms(q, meta, [("second", dl, 0, 2), ("first", dl, 0, 2)][::-1])
        assert picks(q, 2) == ["first", "second"], (order, now, dl)


def test_srpt_cap_cap_boundary_uses_the_decode_step():
    """Capped iff now + step > d + 2B: d 0, short, cap 4. At now 3.995 with step 0.01 it is capped."""
    q, meta, failed, fails, t = make13("srpt_cap", t=[3.995])
    put_rooms(q, meta, [("big", 0.0, 0, 50), ("small", 100.0, 0, 1)])
    assert picks(q, 2) == ["big", "small"]
    q, meta, failed, fails, t = make13("srpt_cap", t=[3.985])
    put_rooms(q, meta, [("big", 0.0, 0, 50), ("small", 100.0, 0, 1)])
    assert picks(q, 2) == ["small", "big"]


# ---- hot_first: hand cases

def hf_key(q, room):
    """The module's key for a queued room after one pick context."""
    q._pick_context()
    return q._cap_key(room, q.meta.get(room), q._rooms[room][0][0])


def test_hot_first_four_rooms_hand_computed_sequence():
    """Rate 1,000 B/s (1 page/s), step 0, now 0; V decays with tau = B. Rooms (deadline, class, pages):
    A short d 1.5, 1 page; B short d 0.5, 2 pages (late at any finish); C very_long d 30, 3 pages; D long d 2, 4 pages.
    Budgets (= tau): short 2, long 6, very_long 10.
    Pick 1 (Q 10): A f 1, W 9, h = 1 - e^{-(10 - 1.5)/2} = 0.98574 / 1. B f 2, h = e^{-0.75}(1 - e^{-4}) / 2 = 0.23187.
    C f 3, f + W 10 <= 30: h 0, tier 3. D f 4, W 6, h = (e^{-2/6} - e^{-8/6}) / 4 = 0.11323. Order: A, B, D, then C.
    Pick 2 at now 1 (Q 9): B f 3, W 7: e^{-1.25}(1 - e^{-3.5}) / 2 = 0.13889; D f 5, W 5: (e^{-3/6} - e^{-8/6}) / 4
    = 0.08572; C h 0. B. Pick 3 at now 3 (Q 7): D f 7, W 3: (e^{-5/6} - e^{-8/6}) / 4 = 0.04276; C f 6, W 4: h 0.
    D, then C."""
    lines = []
    q, meta, failed, fails, t = make13("hot_first", step=0.0, lines=lines, init=1000.0)
    put_rooms(q, meta, [("A", 1.5, 0, 1), ("B", 0.5, 0, 2), ("C", 30.0, 2, 3), ("D", 2.0, 1, 4)])
    (ka, ha, _), (kb, hb, _), (kc, hc, _), (kd, hd, _) = (hf_key(q, r) for r in "ABCD")
    assert math.isclose(ha, 1 - math.exp(-8.5 / 2)) and math.isclose(hb, math.exp(-0.75) * (1 - math.exp(-4)) / 2)
    assert hc == 0 and kc[0] == 3 and math.isclose(hd, (math.exp(-1 / 3) - math.exp(-4 / 3)) / 4)
    got = []
    for now in (0.0, 1.0, 3.0, 7.0):
        t[0] = now
        got.append(q.get().room)
    assert got == ["A", "B", "D", "C"] and fails == []
    pl = [fields(x) for x in lines if " pick " in x]
    assert [p["tier"] for p in pl] == ["2", "2", "2", "3"]
    assert math.isclose(float(pl[1]["h"]), math.exp(-1.25) * (1 - math.exp(-3.5)) / 2, rel_tol=1e-5)
    assert math.isclose(float(pl[2]["h"]), math.exp(-5 / 6) * (1 - math.exp(-0.5)) / 4, rel_tol=1e-5)
    assert [float(p["W"]) for p in pl] == [9.0, 7.0, 3.0, 0.0] and all(p["r"] == "1000.0" for p in pl)
    # D493 W8 fixture: the runner-up at each pick (seq A 0, B 1, C 2, D 3), hand-computed above
    assert [p["alt_room"] for p in pl] == ["B", "D", "C", "none"]
    alts = [parse_key(p["alt"]) for p in pl]
    assert alts[0][0] == 2 and alts[0][2] == 1 and math.isclose(-alts[0][1], math.exp(-0.75) * (1 - math.exp(-4)) / 2)
    assert alts[1][0] == 2 and alts[1][2] == 3 and math.isclose(-alts[1][1], (math.exp(-0.5) - math.exp(-4 / 3)) / 4)
    assert alts[2] == (3.0, 30.0, 2.0) and alts[3] is None
    assert [(p["alt_d"], p["alt_B"], p["alt_b"], p["alt_failed"]) for p in pl[:3]] == [
        ("0.5", "2.0", "2000", "0"), ("2.0", "6.0", "4000", "0"), ("30.0", "10.0", "3000", "0")]
    assert audit(lines, 0.0) == 4


def test_hot_first_late_before_slack_only_when_live_is_safe():
    q, meta, failed, fails, t = make13("hot_first", step=0.0, t=[10.0])
    put_rooms(q, meta, [("live_safe", 110.0, 2, 1), ("dead", 1.0, 0, 1)])
    assert picks(q, 2) == ["dead", "live_safe"]


def test_hot_first_live_at_risk_beats_dead():
    """at_risk: short, d 2, finishes at 1, W 5: h = 1 - e^{-2} = 0.865. dead: very_long (tau 10, cap d + 20 = 5, not
    capped), 16 s late at finish: h = e^{-1.6}(1 - e^{-0.5}) = 0.079."""
    q, meta, failed, fails, t = make13("hot_first", step=0.0, t=[0.0])
    put_rooms(q, meta, [("dead", -15.0, 2, 1), ("at_risk", 2.0, 0, 1), ("filler", 1e6, 2, 4)])
    assert q.get().room == "at_risk"


def test_hot_first_less_late_first_among_dead():
    """Very_long (tau 10, caps 22 and 18, neither capped at now 5), equal sizes: the less late goes first."""
    q, meta, failed, fails, t = make13("hot_first", step=0.0, t=[5.0])
    put_rooms(q, meta, [("later", -2.0, 2, 1), ("less", 2.0, 2, 1)])
    assert picks(q, 2) == ["less", "later"]


def test_hot_first_cap_tier_first_in_cap_order():
    """Short (B 2), caps d + 4. At now 8 (step 0.01): d 3 -> cap 7 and d 3.5 -> cap 7.5 capped; fresh d 7.9 is not."""
    lines = []
    q, meta, failed, fails, t = make13("hot_first", t=[8.0], lines=lines)
    put_rooms(q, meta, [("fresh", 7.9, 0, 1), ("new", 3.5, 0, 9), ("old", 3.0, 0, 9)])
    assert picks(q, 3) == ["old", "new", "fresh"] and fails == []
    pl = [fields(x) for x in lines if " pick " in x]
    assert [p["tier"] for p in pl[:2]] == ["1", "1"] and pl[0]["h"] == "nan" and pl[0]["W"] == "nan"


def test_hot_first_cap_precedes_a_live_request_at_risk():
    q, meta, failed, fails, t = make13("hot_first", t=[10.0])
    put_rooms(q, meta, [("at_risk", 10.5, 0, 1), ("capped", 1.0, 0, 30)])
    assert picks(q, 2) == ["capped", "at_risk"]


def test_hot_first_tau_to_zero_is_live_before_dead(monkeypatch):
    """Section 2.2 at tau = 1e-9 B, cap held at d + 2B: capped, live at risk (SRPT), live with slack (EDF), late."""
    monkeypatch.setattr(e13, "TAU_MULT", 1e-9)
    lines = []
    q, meta, failed, fails, t = make13("hot_first", step=0.0, t=[4.0], lines=lines)
    # rate 1 page/s; Q = 1 + 2 + 1 + 5 + 3 + 1 = 13 pages, so W >= 8 s for each room
    put_rooms(q, meta, [("late_a", 3.0, 0, 1),    # late, not capped (cap 7): tier 4, lateness (5 - 3)/2 = 1
                        ("late_b", 3.5, 0, 2),    # late: f 6, (6 - 3.5)/2 = 1.25
                        ("capped", -1.0, 0, 1),   # cap 3 < 4: tier 1
                        ("risk_big", 12.0, 1, 5),  # live (f 9), slack 3 < W: h -> 1/5
                        ("risk_small", 8.0, 1, 3),  # live (f 7), slack 1 < W: h -> 1/3
                        ("slack", 100.0, 2, 1)])  # live, slack >= W: tier 3
    keys = {r: hf_key(q, r)[0] for r in q._rooms}
    assert {r: k[0] for r, k in keys.items()} == {"capped": 1, "risk_small": 2, "risk_big": 2, "slack": 3,
                                                   "late_a": 4, "late_b": 4}
    assert sorted(keys, key=keys.get) == ["capped", "risk_small", "risk_big", "slack", "late_a", "late_b"]
    assert q.get().room == "capped"


def test_hot_first_tau_to_zero_cap_stays_on_budget(monkeypatch):
    monkeypatch.setattr(e13, "TAU_MULT", 1e-9)
    q, meta, failed, fails, t = make13("hot_first", step=0.0, t=[4.0])
    put_rooms(q, meta, [("late_one_budget", 2.0, 0, 1), ("past_cap", -0.5, 0, 1), ("live", 13.5, 2, 1)])
    keys = {r: hf_key(q, r)[0] for r in q._rooms}
    assert keys["past_cap"][0] == 1 and keys["late_one_budget"][0] == 4 and keys["live"][0] in (2, 3)
    assert picks(q, 3) == ["past_cap", "live", "late_one_budget"]


def test_hot_first_no_deadline_or_class_sorts_last_and_counts_nokey():
    lines = []
    q, meta, failed, fails, t = make13("hot_first", t=[0.0], lines=lines)
    put_rooms(q, meta, [("nodl", None, 0, 1), ("norank", 5.0, None, 1), ("ok", 5.0, 0, 9)])
    assert picks(q, 3) == ["ok", "nodl", "norank"] and q.rate.w_nokey == 2
    # ok: 9 pages at 1 page/s finishes at 9.01, past d 5 (cap 9 not reached at now 0): late with W 2, so h > 0
    assert [fields(x)["tier"] for x in lines if " pick " in x] == ["2", "5", "5"]


def test_hot_first_unready_head_never_picked_while_a_ready_head_exists():
    q, meta, failed, fails, t = make13("hot_first", t=[10.0])
    ev = Ev(False)
    note(meta, "urgent", 1.0, 0, 1)  # capped, but not ready
    q.put(chunk("urgent", 1, last=True, ev=ev))
    put_rooms(q, meta, [("ready", 100.0, 2, 1)])
    assert q.get().room == "ready"
    ev.done = True
    assert q.get().room == "urgent"


def test_hot_first_failed_room_drains_first_with_tier_0():
    lines = []
    q, meta, failed, fails, t = make13("hot_first", t=[10.0], lines=lines)
    put_rooms(q, meta, [("capped", 1.0, 0, 1), ("gone", 100.0, 2, 1)])
    failed.add("gone")  # failed elsewhere (decode); hot_first never fails one itself
    assert picks(q, 2) == ["gone", "capped"] and fails == []
    assert fields([x for x in lines if " pick " in x][0])["tier"] == "0"


def test_hot_first_q_excludes_failed_rooms_and_includes_unready_ones():
    q, meta, failed, fails, t = make13("hot_first", t=[0.0])
    put_rooms(q, meta, [("a", 5.0, 0, 2), ("gone", 5.0, 0, 7)])
    note(meta, "unready", 5.0, 0, 3)
    q.put(chunk("unready", 3, last=True, ev=Ev(False)))
    failed.add("gone")
    q._pick_context()
    assert q._q == 5 * PAGE


HF_TAIL = re.compile(r" tier=\S+ h=\S+ W=\S+ r=\S+ d=\S+ B=\S+ b=\d+ Q=\d+ key_now=\S+ failed=[01] key=\S+ alt=\S+"
                     + ALT_CAP + r" nready=\d+ pick_s=\S+ ready_ids=\S+$")
SC_TAIL = re.compile(r" tier=\S+ d=\S+ B=\S+ b=\d+ Q=\d+ key_now=\S+ failed=[01] key=\S+ alt=\S+" + ALT_CAP
                     + r" nready=\d+ pick_s=\S+ ready_ids=\S+$")


@pytest.mark.parametrize("order,tail", [("hot_first", HF_TAIL), ("srpt_cap", SC_TAIL)])
def test_pick_line_is_e9s_line_plus_appended_fields(order, tail):
    """The scorer's fields come first and unchanged; the audit fields are appended (HOT_FIRST_DESIGN 4(d))."""
    la, lb = [], []
    qa, ma, *_ = make13(order, t=[0.0], lines=la, ewma_init_bps=1000.0)
    qb, mb, *_ = T9.make(e9, "srpt", step=0.01, lines=lb, clock=lambda: 0.0, perf=lambda: 0.0, cpu=lambda: 0.0,
                         cfg_kw={"ewma_init_bps": 1000.0})
    for q, m in ((qa, ma), (qb, mb)):
        put_rooms(q, m, [("x", 5.0, 0, 2)])
        q.get()
    a, b = la[-1], lb[-1]
    assert tail.search(a), a
    assert tail.sub("", a).replace(f"order={order}", "order=srpt") == b


# ---- never a failure; determinism

def _e13_stream(order, seed, cfg_kw=None):
    cfg_kw = dict(cfg_kw or {})
    step = 0.01
    if order == "hot_first":
        cfg_kw["ewma_init_bps"] = random.Random(seed).choice([1e4, 1e5, 1e6])
    return _stream(e13, order, cfg_kw, seed, step=step)


E13_NEVER_FAIL = [("hot_first", None), ("srpt_cap", None)] + [
    ("mh_scav", {"ewma_init_bps": 2e4, "scav_order": o, "scav_g": math.inf}) for o in ("arrival", "least_late", "edf")]
NEVER_FAIL_IDS = ["hot_first", "srpt_cap", "demote_arr", "cascade", "niyama"]


@pytest.mark.parametrize("order,cfg_kw", E13_NEVER_FAIL, ids=NEVER_FAIL_IDS)
def test_e13_orders_never_fail_and_serve_every_chunk(order, cfg_kw):
    n_capped = n_bg = 0
    for seed in range(80):
        out, fails, lines = _e13_stream(order, seed, cfg_kw)
        assert fails == [] and not any(" mh_fail " in x for x in lines)
        n_capped += sum(" tier=1 " in x for x in lines)
        n_bg += sum(" pick " in x and " bg=1 " in x for x in lines)
    if order == "mh_scav":
        assert n_bg > 20  # not vacuous: rooms are demoted and served from the late tier
    else:
        assert n_capped > 10  # not vacuous: rooms reach the cap tier and are still served


@pytest.mark.parametrize("order,cfg_kw", E13_NEVER_FAIL, ids=NEVER_FAIL_IDS)
def test_e13_orders_are_deterministic(order, cfg_kw):
    for seed in range(20):
        assert _e13_stream(order, seed, cfg_kw) == _e13_stream(order, seed, cfg_kw)


# ---- the EWMA

def test_hot_first_rate_is_the_seeded_ewma_and_updates_per_send():
    """Prior: one pseudo-sample of init bytes over 1 s. After a send of b bytes in s seconds, with alpha a:
    r = (a b + (1 - a) init) / (a s + (1 - a))."""
    lines = []
    q, meta, failed, fails, t = make13("hot_first", t=[0.0], lines=lines, init=2000.0)
    assert q.rate.ewma == 2000.0 and q.cfg.alpha == 0.2
    put_rooms(q, meta, [("x", 50.0, 2, 4), ("y", 50.0, 2, 4)])
    c = q.get()
    assert fields(lines[-1])["r"] == "2000.0"
    t[0] = 2.0
    q.after_send(c, 0.0)  # 4,000 B in 2 s
    want = (0.2 * 4000 + 0.8 * 2000) / (0.2 * 2.0 + 0.8 * 1.0)
    assert math.isclose(q.rate.ewma, want)
    q.get()
    assert math.isclose(float(fields([x for x in lines if " pick " in x][-1])["r"]), want, rel_tol=1e-6)


def test_hot_first_index_scales_with_the_rate():
    """W and p both scale as 1 / r, so at a fast enough rate a live room sees no risk (h = 0)."""
    for init, want_tier in ((1000.0, 2), (1e9, 3)):
        q, meta, failed, fails, t = make13("hot_first", step=0.0, t=[0.0], init=init)
        put_rooms(q, meta, [("live", 5.0, 0, 3), ("other", 50.0, 2, 4)])
        assert hf_key(q, "live")[0][0] == want_tier


# ---- property: the pick holds the largest index

def ref_terms(now, step, r, q_bytes, d, budget, rem):
    """Section 2 written out independently: (tier, value) with tiers 1..4 as in section 4."""
    if now + step > d + 2 * budget:
        return 1, d + 2 * budget, None
    p = max(rem, 1) / r
    f = now + p + step
    w = max(0, q_bytes - rem) / r

    def v(x):
        return 1.0 if x <= d else math.exp(-(x - d) / budget)
    h = (v(f) - v(f + w)) / p
    if h > 0:
        return 2, -h, h
    return (3, d, 0.0) if f <= d else (4, (f - d) / budget, 0.0)


def _random_state(seed):
    rng = random.Random(seed)
    now, step, r = 100.0, rng.choice([0.0, 0.01]), rng.choice([500.0, 2000.0, 1e4])
    lines = []
    q, meta, failed, fails, t = make13("hot_first", step=step, t=[now], lines=lines, init=r)
    rooms = {}
    for room in range(rng.randrange(2, 15)):
        klass = rng.choice([0, 1, 2])
        d = now + rng.uniform(-10.0, 10.0)
        pages = rng.randrange(1, 40)
        note(meta, room, d, klass, pages)
        ready = rng.random() < 0.8
        q.put(chunk(room, pages, last=True, ev=Ev(ready)))
        rooms[room] = (d, e13.RANK_BUDGET[klass], pages * PAGE, ready)
    if not any(x[3] for x in rooms.values()):
        q._rooms[0][0][2].wait_event.done = True
        rooms[0] = rooms[0][:3] + (True,)
    return q, rooms, now, step, r, lines


def test_property_hot_first_pick_holds_the_largest_index():
    n_index = 0
    for seed in range(400):
        q, rooms, now, step, r, lines = _random_state(seed)
        q_bytes = sum(x[2] for x in rooms.values())
        ref = {room: ref_terms(now, step, r, q_bytes, d, b, rem) for room, (d, b, rem, ready) in rooms.items()}
        ready = [room for room in rooms if rooms[room][3]]
        room = q.get().room
        assert room in ready
        best = min(ready, key=lambda x: (ref[x][0], ref[x][1], x))
        assert ref[room][:2] == ref[best][:2], seed
        if ref[room][0] == 2:
            n_index += 1
            assert ref[room][2] == max(ref[x][2] for x in ready if ref[x][0] == 2)
            assert math.isclose(float(fields(lines[-1])["h"]), ref[room][2], rel_tol=1e-5, abs_tol=1e-12)
    assert n_index > 100  # not vacuous


def test_property_module_keys_match_the_screens_hotscheme():
    """The engine key equals the screen's HotScheme.hkey (analysis/exploratory/hotfirst_screen.py, W = queue, cap
    K = 2) up to the tier offset, on random states with no Failed room."""
    sys.path.insert(0, str(ROOT / "analysis" / "exploratory"))
    sys.path.insert(0, str(ROOT / "sim"))
    H = pytest.importorskip("hotfirst_screen")
    for seed in range(300):
        q, rooms, now, step, r, _ = _random_state(seed)
        s = H.HotScheme(step, r, "queue", 2)
        total = sum(x[2] for x in rooms.values())
        q._pick_context()
        for room, (d, b, rem, _) in rooms.items():
            req = SimpleNamespace(rid=room, arrival=d - b, slo=b)
            hk = s.hkey(req, float(rem), now, (float(total), len(rooms)))
            mk = q._cap_key(room, q.meta.get(room), q._rooms[room][0][0])[0]
            assert mk[0] == hk[0] + 1 and math.isclose(mk[1], hk[1], rel_tol=1e-9, abs_tol=1e-12), (seed, room)


# ---- cost per pick

def test_hot_first_and_srpt_cap_do_linear_work_per_pick():
    """Meta lookups per pick grow linearly with the queued rooms (Q once, one key per ready head, the pick line)."""
    counts = {}
    for order in ("hot_first", "srpt_cap"):
        for n in (50, 100, 200):
            q, meta, failed, fails, t = make13(order, t=[0.0])
            put_rooms(q, meta, [(i, 1.0 + i, i % 3, 1 + i % 7) for i in range(n)])
            calls = [0]
            get = meta.get

            def counted(room, get=get, calls=calls):
                calls[0] += 1
                return get(room)
            meta.get = counted
            q.get()
            counts[order, n] = calls[0]
        assert counts[order, 200] <= 4 * 200 + 10 and counts[order, 200] < 2.2 * counts[order, 100], counts


# ---- least_late (cascade) and edf (niyama): late-tier orders on the EWMA

def late_tier(t, order, lines=None, g=math.inf, init=1000.0):
    return T9.make(e13, "mh_scav", step=0.0, lines=lines, clock=lambda: t[0],
                   cfg_kw={"ewma_init_bps": init, "scav_order": order, "scav_g": g})


def fill_background(q, meta, rooms):
    for room, dl, klass in rooms:
        note(meta, room, dl, klass, 1)
        q.put(chunk(room, 1, last=True))
        q._scav.add(room)


BG = (("A", 6.0, 0), ("Bl", 1.0, 1), ("N", None, 1), ("C", -2.0, 2))


def test_least_late_is_raw_seconds_across_classes():
    """D492 Q2. now 10, all in the background: A short d 6 (4 s late), Bl long d 1 (9 s), C very_long d -2 (12 s),
    N no deadline (last). Normalized lateness ((now - d) / B: 2.0, 1.5, 1.2) would give C, Bl, A instead."""
    t, lines = [10.0], []
    q, meta, failed, fails = late_tier(t, "least_late", lines)
    fill_background(q, meta, BG)
    assert picks(q, 4) == ["A", "Bl", "C", "N"] and fails == []
    assert all(" bg=1 " in x for x in lines if " pick " in x)


def test_edf_late_tier_is_earliest_deadline_first():
    t = [10.0]
    q, meta, failed, fails = late_tier(t, "edf")
    fill_background(q, meta, BG)
    assert picks(q, 4) == ["C", "Bl", "A", "N"] and fails == []


def test_least_late_ties_by_enqueue_sequence_and_reads_now_once():
    t = [5.0]
    q, meta, failed, fails = late_tier(t, "least_late")
    fill_background(q, meta, (("first", 3.0, 0), ("second", 3.0, 2), ("less", 4.0, 1)))
    assert picks(q, 3) == ["less", "first", "second"]


@pytest.mark.parametrize("order", ("least_late", "edf"))
def test_late_tier_waits_for_ready_kept_heads(order):
    t = [10.0]
    q, meta, failed, fails = late_tier(t, order)
    fill_background(q, meta, (("late", 9.0, 0),))
    note(meta, "kept", 1e6, 2, 1)
    q.put(chunk("kept", 1, last=True))
    assert picks(q, 2) == ["kept", "late"]


@pytest.mark.parametrize("order", ("least_late", "edf"))
def test_late_tier_orders_run_at_finite_g_with_the_cap(order):
    """Allowed at any G (design 4(c)); at G = 2 a room past d + 2B is failed (capdrop's mechanism)."""
    t, lines = [10.0], []
    q, meta, failed, fails = late_tier(t, order, lines, g=2.0)
    note(meta, "old", 1.0, 0, 1)  # cap 5 < 10
    q.put(chunk("old", 1, last=True))
    note(meta, "ok", 9.0, 0, 1)  # cap 13
    q.put(chunk("ok", 1, last=True))
    assert q.get().room in ("old", "ok") and [r for r, _ in fails] == ["old"]


def test_mh_scav_walk_on_the_ewma_demotes_at_the_ewma_rate():
    """With EWMA_INIT and no MH_RATE the walk reads mh_rate(), the EWMA: at 1,000 B/s a 10-page room due in 1 s is a
    victim; at 1e9 B/s it is not."""
    for init, demoted in ((1000.0, True), (1e9, False)):
        t, lines = [0.0], []
        q, meta, failed, fails = late_tier(t, "arrival", lines, init=init)
        note(meta, "x", 1.0, 0, 10)
        q.put(chunk("x", 10, last=True))
        q.get()
        assert q.mh_rate() == init and (" scav " in "".join(lines)) == demoted and fails == []



# ---- config of the seven E13 arms

ENV = {"SGLANG_TRANSFER_ORDER_DECODE_STEP_S": "0.0100", "SGLANG_TRANSFER_ORDER_THROTTLE_BPS": "",
       "SGLANG_TRANSFER_ORDER_SCAV_ORDER": "", "SGLANG_TRANSFER_ORDER_SCAV_G": "",
       "SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS": "", "SGLANG_TRANSFER_ORDER_MH_RATE_BPS": ""}
EWMA = {"SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS": "4.77e8"}


def _scav_env(order, g, rate):
    return {"SGLANG_TRANSFER_ORDER": "mh_scav", "SGLANG_TRANSFER_ORDER_SCAV_ORDER": order,
            "SGLANG_TRANSFER_ORDER_SCAV_G": g} | rate


ARMS = {  # E13_PLAN v0.3 section 5 and the designer's arm table (E13_IMPL_NOTES)
    "fifo": ({"SGLANG_TRANSFER_ORDER": "fifo"}, ("fifo", None, None, None, None)),
    "demote_arr": (_scav_env("arrival", "inf", EWMA), ("mh_scav", "arrival", math.inf, 4.77e8, None)),
    "cascade": (_scav_env("least_late", "inf", EWMA), ("mh_scav", "least_late", math.inf, 4.77e8, None)),
    "srpt_cap": ({"SGLANG_TRANSFER_ORDER": "srpt_cap"}, ("srpt_cap", None, None, None, None)),
    "hf": ({"SGLANG_TRANSFER_ORDER": "hot_first"} | EWMA, ("hot_first", None, None, 4.77e8, None)),
    "niyama": (_scav_env("edf", "inf", EWMA), ("mh_scav", "edf", math.inf, 4.77e8, None)),
    "capdrop": (_scav_env("arrival", "2", EWMA), ("mh_scav", "arrival", 2.0, 4.77e8, None)),
    "demote_ropt": (_scav_env("arrival", "inf", EWMA | {"SGLANG_TRANSFER_ORDER_MH_RATE_BPS": "2.16e9"}),
                    ("mh_scav", "arrival", math.inf, 4.77e8, 2.16e9)),  # E9's form: both set (D498)
}


@pytest.mark.parametrize("arm", ARMS)
def test_each_e13_arm_configures_from_env(arm):
    env, want = ARMS[arm]
    c = e13.Config.from_env(ENV | env)
    assert (c.order, c.scav_order, c.scav_g, c.ewma_init_bps, c.mh_rate_bps) == want
    assert c.alpha == 0.2 and c.decode_step_s == 0.01 and c.throttle_bps is None


def test_e13_config_refusals():
    hf = {"order": "hot_first", "decode_step_s": 0.01, "ewma_init_bps": 4.77e8}
    e13.Config(**hf)
    for bad in ({"ewma_init_bps": None}, {"mh_rate_bps": 2e9}, {"throttle_bps": 3e8}, {"decode_step_s": None},
                {"scav_order": "least_late"}, {"scav_g": math.inf}):
        with pytest.raises(ValueError):
            e13.Config(**(hf | bad))
    sc = {"order": "srpt_cap", "decode_step_s": 0.01}
    e13.Config(**sc)
    for bad in ({"decode_step_s": None}, {"mh_rate_bps": 2e9}, {"throttle_bps": 3e8}, {"scav_g": 2.0}):
        with pytest.raises(ValueError):
            e13.Config(**(sc | bad))
    for so in ("least_late", "edf", "arrival", "srpt"):
        for g in (1.0, 2.0, math.inf):
            for rate in ({"ewma_init_bps": 4.77e8}, {"mh_rate_bps": 2.16e9}):
                e13.Config(order="mh_scav", decode_step_s=0.01, scav_order=so, scav_g=g, **rate)
    ll = {"order": "mh_scav", "decode_step_s": 0.01, "ewma_init_bps": 4.77e8, "scav_order": "least_late",
          "scav_g": math.inf}
    both = e13.Config(**(ll | {"mh_rate_bps": 2.16e9}))  # D498: E9's form, the fixed rate takes precedence
    assert both.mh_rate_bps == 2.16e9 and both.ewma_init_bps == 4.77e8
    for bad in ({"ewma_init_bps": None},  # neither rate source
                {"decode_step_s": None}, {"throttle_bps": 3e8}, {"scav_order": "lifo"},
                {"scav_order": "mh", "scav_g": 2.0},  # the mh background walk needs the fixed rate
                {"scav_order": "cap"}):  # cap and mh stay refused at G = inf
        with pytest.raises(ValueError):
            e13.Config(**(ll | bad))
    e13.Config(**(ll | {"ewma_init_bps": None, "mh_rate_bps": 2.16e9, "scav_order": "mh", "scav_g": 2.0}))
    for so in ("least_late", "edf"):
        with pytest.raises(ValueError):
            e9.Config(**(ll | {"ewma_init_bps": None, "mh_rate_bps": 2.16e9, "scav_order": so}))  # not in E9
    for env in ({"SGLANG_TRANSFER_ORDER": "hot_first"},  # no prior
                {"SGLANG_TRANSFER_ORDER": "hotfirst"} | EWMA,  # typo
                {"SGLANG_TRANSFER_ORDER": "cascade"},  # an arm name is not an order
                _scav_env("arrival", "inf", {})):  # no rate
        with pytest.raises(ValueError):
            e13.Config.from_env(ENV | env)


# ---- the order audit from pick lines (E13_PLAN section 9; HOT_FIRST_DESIGN 4(d)), recomputed here independently

def parse_key(text):
    return None if text == "none" else tuple(float(x) for x in text.split(","))


def flt(x):
    return None if x == "nan" else float(x)


def mh_key(failed, bg, seq, d, klass, rem, now, so):
    if failed:
        return (0, 0, seq)
    if not bg:
        return (1, math.inf if d is None else d, seq)
    b = e13.RANK_BUDGET.get(int(klass)) if klass is not None and math.isfinite(klass) else None
    if so == "least_late":
        return (2, math.inf if d is None else now - d, seq)
    if so == "edf":
        return (2, math.inf if d is None else d, seq)
    if so == "srpt":
        return (2, rem, seq)
    return (2, math.inf if d is None or b is None else d - b, seq)  # arrival


def cap_key(order, failed, seq, d, bb, rem, q, now, r, step):
    if failed:
        return (0, 0, seq)
    if d is None or bb is None:
        return (5, seq)
    if now + step > d + 2 * bb:
        return (1, d + 2 * bb, seq)
    if order == "srpt_cap":
        return (2, rem, seq)
    tier, val, _ = ref_terms(now, step, r, q, d, bb, rem)
    return (tier, val, seq)


def audit_keys(f, step):
    """The picked key and the runner-up's key (or None), recomputed from one pick line's fields only."""
    order, now = f["order"], float(f["key_now"])
    if order == "mh_scav":
        so = f["_scav_order"]
        pick = mh_key(f["failed"] == "1", f["bg"] == "1", int(f["seq"]), flt(f["d"]), flt(f["class"]),
                      int(f["remaining"]), now, so)
        alt = None if f["alt_room"] == "none" else mh_key(
            f["alt_failed"] == "1", f["alt_bg"] == "1", int(f["alt_seq"]), flt(f["alt_d"]), flt(f["alt_class"]),
            int(f["alt_b"]), now, so)
        return pick, alt
    r = flt(f["r"]) if order == "hot_first" else None
    q = int(f["Q"])
    assert f["failed"] == str(int(f["tier"] == "0")), f  # D498 N4: logged, and consistent with tier 0
    pick = cap_key(order, f["failed"] == "1", int(f["seq"]), flt(f["d"]), flt(f["B"]), int(f["b"]), q, now, r, step)
    alt = None if f["alt_room"] == "none" else cap_key(
        order, f["alt_failed"] == "1", int(f["alt_seq"]), flt(f["alt_d"]), flt(f["alt_B"]), int(f["alt_b"]), q, now,
        r, step)
    return pick, alt


def key_eq(a, b, rel=1e-9):
    return len(a) == len(b) and all(x == y or math.isclose(x, y, rel_tol=rel) for x, y in zip(a, b, strict=True))


def key_le(a, b, rel=1e-9):
    """Tuple order with a relative tolerance on equal-looking floats."""
    for x, y in zip(a, b, strict=False):
        if math.isclose(x, y, rel_tol=rel, abs_tol=0.0) or x == y:
            continue
        return x < y
    return len(a) <= len(b)


def audit(lines, step, scav_order=None):
    n = 0
    for x in lines:
        if " pick " not in x:
            continue
        f = fields(x)
        f["_scav_order"] = scav_order
        key, alt_re = audit_keys(f, step)
        alt = parse_key(f["alt"])
        if f["order"] != "mh_scav":
            assert int(f["tier"]) == key[0], x
        assert key_eq(key, parse_key(f["key"])), (x, key)  # the logged key is what its inputs give
        if f["order"] != "fifo":
            assert f["nready"] == f["ready"], x
            ids = [] if f["ready_ids"] == "none" else f["ready_ids"].split(",")
            assert len(ids) == int(f["ready"]) and f["room"] in ids, x  # D494 N7
            assert (f["alt_room"] in ids) if len(ids) >= 2 else f["alt_room"] == "none", x
        assert (alt is None) == (alt_re is None), x
        if alt is not None:
            assert key_eq(alt_re, alt), (x, alt_re, alt)  # the logged alt is what its inputs give
            assert key_le(key, alt), (x, key, alt)
        n += 1
    return n


AUDITED = [("hot_first", None), ("srpt_cap", None)] + [
    ("mh_scav", {"ewma_init_bps": 2e4, "scav_order": o, "scav_g": g})
    for o in ("arrival", "least_late", "edf", "srpt") for g in (2.0, math.inf)]


@pytest.mark.parametrize("order,cfg_kw", AUDITED, ids=[f"{o}-{k}" for o, k in AUDITED])
def test_audit_recomputes_every_pick_from_its_line(order, cfg_kw):
    n = n_alt = 0
    for seed in range(60):
        _, _, lines = _e13_stream(order, seed, cfg_kw)
        n += audit(lines, 0.01, (cfg_kw or {}).get("scav_order"))
        n_alt += sum(" pick " in x and " alt=none " not in x for x in lines)
    assert n > 500 and n_alt > 200  # many picks have a runner-up whose key is recomputed


def test_alt_is_the_second_smallest_reference_key_among_ready_heads():
    n = 0
    for seed in range(300):
        q, rooms, now, step, r, lines = _random_state(seed)
        q_bytes = sum(x[2] for x in rooms.values())
        ref = {room: ref_terms(now, step, r, q_bytes, d, b, rem) for room, (d, b, rem, ready) in rooms.items()}
        ready = sorted((ref[x][:2] + (q._rooms[x][0][0],)) for x in rooms if rooms[x][3])
        q.get()
        alt = parse_key(fields(lines[-1])["alt"])
        if len(ready) < 2:
            assert alt is None
            continue
        n += 1
        assert len(alt) == 3 and alt[0] == ready[1][0] and alt[2] == ready[1][2]
        assert math.isclose(alt[1], ready[1][1], rel_tol=1e-12, abs_tol=1e-15)
    assert n > 200


def test_audit_detects_a_wrong_pick():
    """The audit is not vacuous: swapping the logged key inputs of a pick for a worse room's breaks key <= alt."""
    lines = []
    q, meta, failed, fails, t = make13("srpt_cap", t=[0.0], lines=lines)
    put_rooms(q, meta, [("small", 50.0, 0, 1), ("big", 50.0, 0, 9)])
    q.get()
    bad = lines[-1].replace(" b=1000 ", " b=99000 ")
    with pytest.raises(AssertionError):
        audit([bad], 0.01)


# ---- D492 Q3: a collapsed EWMA after a stalled send

def test_collapsed_ewma_after_a_stalled_send():
    """The EWMA (alpha 0.2, prior 1e6 B/s) updates only on sends. One 1-page (1,000 B) send that stalls for S seconds
    gives r = (0.2 x 1,000 + 0.8 x 1e6) / (0.2 S + 0.8): 117,676 B/s at S = 30 (8.5x down) and 13,161 B/s at S = 300
    (76x down). Queue at now 0 (step 0.01): s short d 1, 20 pages; l long d 4, 200 pages; v very_long d 9, 100 pages.
    - prior rate: every room is live with slack (tier 3): EDF, s, l, v;
    - S = 30: s sees risk (tier 2); order unchanged, s, l, v;
    - S = 300: s and l are late at finish and v at risk; tier 2 for all, by index: s, v, l (v passes l).
    The rate stays collapsed until the next send, and every key is computed at it (checked against the reference)."""
    want = {None: (["s", "l", "v"], [3, 3, 3]), 30.0: (["s", "l", "v"], [2, 3, 3]), 300.0: (["s", "v", "l"], [2, 2, 2])}
    for stall, (order_want, tiers_want) in want.items():
        lines = []
        q, meta, failed, fails, t = make13("hot_first", t=[0.0], lines=lines, init=1e6)
        if stall is not None:
            put_rooms(q, meta, [("stall", 100.0, 2, 1)])
            q.after_send(q.get(), -stall)  # perf goes from -stall to 0: one 1,000 B send of `stall` seconds
            assert math.isclose(q.rate.ewma, (0.2 * 1000 + 0.8 * 1e6) / (0.2 * stall + 0.8))
        put_rooms(q, meta, [("s", 1.0, 0, 20), ("l", 4.0, 1, 200), ("v", 9.0, 2, 100)])
        r = q.rate.ewma
        q_bytes = 320 * PAGE
        ref = {x: ref_terms(0.0, 0.01, r, q_bytes, d, e13.RANK_BUDGET[k], pg * PAGE)
               for x, d, k, pg in (("s", 1.0, 0, 20), ("l", 4.0, 1, 200), ("v", 9.0, 2, 100))}
        assert sorted(ref, key=lambda x: ref[x][:2]) == order_want
        assert [ref[x][0] for x in ("s", "l", "v")] == tiers_want
        q._pick_context()
        assert [hf_key(q, x)[0][0] for x in ("s", "l", "v")] == tiers_want
        assert picks(q, 3) == order_want and fails == []
        assert all(float(fields(x)["r"]) == r for x in lines[-3:])  # no send between picks: the rate stays put


def test_fifo_logs_ready_depth_and_still_picks_the_global_head():
    """D493 W2: FIFO's pick is unchanged (the global head, ready or not); nready counts the ready heads."""
    lines = []
    q, meta, failed, fails, t = make13("fifo", t=[0.0], lines=lines)
    note(meta, "head", 5.0, 0, 1)
    q.put(chunk("head", 1, last=True, ev=Ev(False)))
    put_rooms(q, meta, [("r1", 5.0, 0, 1), ("r2", 5.0, 0, 1)])
    assert picks(q, 3) == ["head", "r1", "r2"]
    assert [fields(x)["nready"] for x in lines if " pick " in x] == ["2", "2", "1"]
    assert all(FIFO_TAIL.search(x) for x in lines if " pick " in x)


# ---- the patch (patches_1b38828_e13)

PATCH_DIR_E13 = ROOT / "proto" / "deadline" / "patches_1b38828_e13"
PATCH_E13 = PATCH_DIR_E13 / "0006-transfer-order-e13.patch"


def test_patch_module_equals_source_and_head_equals_e9s_0006():
    text = PATCH_E13.read_text()
    assert T9._module_from_patch(text) == SRC_E13.read_text()
    marker = "diff --git a/" + T9.INSTALLED
    assert text.split(marker, 1)[0] == T9.PATCH_E9.read_text().split(marker, 1)[0]  # E5's and E9's conn/prefill hunks
    assert T9._sections(text) == T9._sections(T9.PATCH_E9.read_text())


def test_e13_regenerator_reproduces_the_patch():
    import subprocess
    before = PATCH_E13.read_text()
    subprocess.run([sys.executable, str(PATCH_DIR_E13 / "make_patch.py")], check=True, capture_output=True)
    assert PATCH_E13.read_text() == before


def test_e13_patch_dir_holds_one_patch():
    assert sorted(p.name for p in PATCH_DIR_E13.glob("*.patch")) == ["0006-transfer-order-e13.patch"]


@pytest.mark.skipif(T9._clone() is None, reason="no git clone holding 1b38828")
def test_e13_patch_applies_on_1b38828_after_0001_and_0005(tmp_path, monkeypatch):
    monkeypatch.setattr(T9, "PATCH_E9", PATCH_E13)
    monkeypatch.setattr(T9, "SRC_E9", SRC_E13)
    T9.test_e9_patch_applies_on_1b38828_after_0001_and_0005(tmp_path)



def test_mh_scav_with_both_rates_walks_at_the_fixed_rate():
    """D498: demote_ropt runs as E9's mh_reorder, EWMA_INIT and MH_RATE both set; the walk reads the fixed rate."""
    t, lines = [0.0], []
    q, meta, failed, fails = T9.make(e13, "mh_scav", step=0.0, lines=lines, clock=lambda: t[0],
                                     cfg_kw={"ewma_init_bps": 1e9, "mh_rate_bps": 1000.0, "scav_order": "arrival",
                                             "scav_g": math.inf})
    note(meta, "x", 1.0, 0, 10)  # 10,000 B: a victim at 1,000 B/s, not at 1e9 B/s
    q.put(chunk("x", 10, last=True))
    q.get()
    assert q.mh_rate() == 1000.0 and q.rate.ewma == 1e9 and " scav " in "".join(lines) and fails == []
