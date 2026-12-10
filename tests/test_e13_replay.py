"""Tests of proto/engine_shed/e13_replay.py (E13 binding check (b)) on hand-computed fixtures."""
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e13_replay", ROOT / "proto" / "engine_shed" / "e13_replay.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

T0 = 1000.0  # absolute clock of the fixture


def write_run(tmp, rooms, resid=0.1):
    """rooms: list of (room, klass, slo, deadline_rel, [(seq, bytes, t0_rel, t1_rel, ready_rel)]), arrival_s 0.
    Writes the logged FIFO run: requests.jsonl (first token = last t1 + resid, relative) and p0.log lines in the
    module's pick and send formats. One forward span per request: entry = first ready - 0, finished = last ready."""
    (tmp / "replay").mkdir()
    reqs, lines = [], []
    for room, klass, slo, d_rel, chunks in rooms:
        k = len(chunks)
        last_t1 = chunks[-1][3]
        first_ready, last_ready = chunks[0][4], chunks[-1][4]
        entry = T0 + (k * first_ready - last_ready) / (k - 1) if k > 1 else T0 + last_ready - 0.5
        reqs.append({"rid": room, "room": room, "klass": klass, "slo": slo, "arrival_s": 0.0,
                     "first_token_s": last_t1 + resid, "prefill_forward_entry_time": entry,
                     "prefill_prefill_finished_time": T0 + last_ready})
        for i, (seq, b, t0, t1, _ready) in enumerate(chunks):
            lines.append((t0, f"[x] TRANSFER_ORDER pick shard=0 order=fifo room={room} seq={seq} bytes={b} "
                              f"remaining={sum(c[1] for c in chunks[i:])} deadline={T0 + d_rel!r} class=0.000000 "
                              f"rate=nan rooms=1 ready=nan last={int(i == k - 1)} now={T0 + t0!r} thread=T (x) "
                              f"nready=1 pick_s=0.000001"))
            lines.append((t1, f"[x] TRANSFER_ORDER send shard=0 room={room} last={int(i == k - 1)} bytes={b} "
                              f"t0={T0 + t0!r} t1={T0 + t1!r} send_s={t1 - t0!r} paced_s=0.0 thread=T (x)"))
    (tmp / "replay" / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in reqs) + "\n")
    (tmp / "p0.log").write_text("\n".join(x for _, x in sorted(lines, key=lambda z: z[0])) + "\n")


def v(ttft, slo=2.0):
    return 1.0 if ttft <= slo else math.exp(-(ttft - slo) / slo)


def test_four_rooms_hand_computed(tmp_path):
    """All short (slo 2, B 2, cap = d + 4), all ready at 0, d = 2 (so cap 6). FIFO seq A(4 s), B(1), C(3), D(2):
    ends 4, 5, 8, 10. srpt_cap: B 1, D 3, C 6; at t = 6, A is capped (6 + 0.01 > 6) and alone: ends 10.
    TTFT = end + 0.1."""
    write_run(tmp_path, [("A", "short", 2.0, 2.0, [(0, 4000, 0.0, 4.0, 0.0)]),
                         ("B", "short", 2.0, 2.0, [(1, 1000, 4.0, 5.0, 0.0)]),
                         ("C", "short", 2.0, 2.0, [(2, 3000, 5.0, 8.0, 0.0)]),
                         ("D", "short", 2.0, 2.0, [(3, 2000, 8.0, 10.0, 0.0)])])
    out = R.run(tmp_path, step=0.01, warm_s=0.0)
    fifo = (v(4.1) + v(5.1) + v(8.1) + v(10.1)) / 4
    srpt = (v(1.1) + v(3.1) + v(6.1) + v(10.1)) / 4
    assert out["scored"] == 4 and out["chunks"] == 4
    assert math.isclose(out["V_logged"], fifo) and math.isclose(out["V_fifo_replay"], fifo)
    assert math.isclose(out["V_srpt_cap_replay"], srpt)
    assert math.isclose(out["gate_abs_dV_srpt_cap_vs_fifo"], abs(srpt - fifo))
    assert out["fidelity_V_fifo_replay_minus_logged"] == 0 and out["fidelity_ttft_abs_diff_median_s"] == 0


def test_four_rooms_demote_walk_hand_computed(tmp_path):
    """Same rooms, rate 1,000 B/s, step 0.01. Walk at 0 in (deadline, seq) order A, B, C, D (all d = 2): A lands at 4
    (late): victim A. B at 1. C at 4: victim C (largest of B, C). D at 3: victim D. B is sent first (kept), ends 1;
    then the late tier by arrival (d - B ties, so seq): A ends 5, C 8, D 10."""
    write_run(tmp_path, [("A", "short", 2.0, 2.0, [(0, 4000, 0.0, 4.0, 0.0)]),
                         ("B", "short", 2.0, 2.0, [(1, 1000, 4.0, 5.0, 0.0)]),
                         ("C", "short", 2.0, 2.0, [(2, 3000, 5.0, 8.0, 0.0)]),
                         ("D", "short", 2.0, 2.0, [(3, 2000, 8.0, 10.0, 0.0)])])
    reqs, picks, sends = R.load(tmp_path)
    ch = R.chunks_of(reqs, picks, sends)
    end = R.replay(ch, "demote", 0.01, rate=1000.0)
    assert [round(end[(r, 0)] - T0, 9) for r in "BACD"] == [1.0, 5.0, 8.0, 10.0]
    out = R.run(tmp_path, step=0.01, warm_s=0.0)  # default rate: 10,000 B over 10 s = 1,000 B/s
    assert math.isclose(out["rate_bps"], 1000.0)
    dem = (v(1.1) + v(5.1) + v(8.1) + v(10.1)) / 4
    srpt = (v(1.1) + v(3.1) + v(6.1) + v(10.1)) / 4
    assert math.isclose(out["V_demote_replay"], dem)
    assert math.isclose(out["reported_dV_srpt_cap_vs_demote"], srpt - dem)


def test_fifo_replay_reproduces_logged_order_and_times(tmp_path):
    write_run(tmp_path, [("A", "short", 2.0, 2.0, [(0, 4000, 0.0, 4.0, 0.0)]),
                         ("B", "long", 6.0, 6.0, [(1, 1000, 4.0, 5.0, 0.0)])])
    reqs, picks, sends = R.load(tmp_path)
    ch = R.chunks_of(reqs, picks, sends)
    end = R.replay(ch, "fifo", 0.01)
    assert all(math.isclose(end[(c["room"], c["k"])], c["t1"]) for c in ch)


def test_capped_room_goes_before_a_smaller_live_room(tmp_path):
    """X: short, d = -10 (cap -6): capped at 0. Y: very_long, d 100, smaller. srpt_cap: X first."""
    write_run(tmp_path, [("Y", "very_long", 10.0, 100.0, [(0, 1000, 0.0, 1.0, 0.0)]),
                         ("X", "short", 2.0, -10.0, [(1, 3000, 1.0, 4.0, 0.0)])])
    reqs, picks, sends = R.load(tmp_path)
    ch = R.chunks_of(reqs, picks, sends)
    end = R.replay(ch, "srpt_cap", 0.01)
    assert math.isclose(end[("X", 0)], T0 + 3.0) and math.isclose(end[("Y", 0)], T0 + 4.0)


def test_unready_head_is_not_picked_and_chunks_keep_room_order(tmp_path):
    """P: two chunks of 1 s, ready at 0 and 3 (interpolated: entry -3, finished 3). S: 5 s, ready at 0, seq 2.
    FIFO logged: P0 [0,1], P1 [3,4], S [4,9]. srpt_cap at 0: P (remaining 2000) < S (5000): P0 [0,1]; at 1 only S is
    ready: S [1,6]; then P1 [6,7]."""
    write_run(tmp_path, [("P", "short", 2.0, 50.0, [(0, 1000, 0.0, 1.0, 0.0), (1, 1000, 3.0, 4.0, 3.0)]),
                         ("S", "short", 2.0, 50.0, [(2, 5000, 4.0, 9.0, 0.0)])])
    reqs, picks, sends = R.load(tmp_path)
    ch = R.chunks_of(reqs, picks, sends)
    assert sorted(round(c["ready"] - T0, 9) for c in ch) == [0.0, 0.0, 3.0]
    end = R.replay(ch, "srpt_cap", 0.01)
    assert [round(end[k] - T0, 9) for k in (("P", 0), ("S", 0), ("P", 1))] == [1.0, 6.0, 7.0]


def test_warm_up_requests_are_not_scored_and_no_first_token_scores_zero(tmp_path):
    write_run(tmp_path, [("A", "short", 2.0, 2.0, [(0, 1000, 0.0, 1.0, 0.0)])])
    p = tmp_path / "replay" / "requests.jsonl"
    r = json.loads(p.read_text())
    r2 = dict(r, rid="Z", room="Z", first_token_s=None)
    p.write_text(json.dumps(r) + "\n" + json.dumps(r2) + "\n")
    out = R.run(tmp_path, step=0.01, warm_s=0.0)
    assert out["scored"] == 2 and math.isclose(out["V_logged"], 0.5)
    assert R.run(tmp_path, step=0.01, warm_s=1.0)["scored"] == 0


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_non_finite_deadline_is_refused(tmp_path, bad):
    """D498 B1: a keyless FIFO run logs deadline=nan; the replay must refuse it, not replay plain SRPT (gate 0)."""
    write_run(tmp_path, [("A", "short", 2.0, -4.5, [(0, 5000, 0.0, 5.0, 0.0)]),
                         ("B", "short", 2.0, 10.0, [(1, 1000, 5.0, 6.0, 0.0)])])
    assert R.run(tmp_path, step=0.01, warm_s=0.0)["gate_abs_dV_srpt_cap_vs_fifo"] >= 0  # finite: runs
    log = tmp_path / "p0.log"
    log.write_text(re.sub(r"deadline=\S+", f"deadline={bad}", log.read_text(), count=1))
    with pytest.raises(ValueError, match="non-finite deadline"):
        R.run(tmp_path, step=0.01, warm_s=0.0)
