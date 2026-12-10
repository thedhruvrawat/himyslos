"""Tests of proto/engine_shed/e13_audit.py, the independent key reimplementation (E13 plan v0.4 section 9, D493 W8).
The auditor never imports the module; these tests drive the module only to produce log lines to audit."""
import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load("e13_audit", ROOT / "proto" / "engine_shed" / "e13_audit.py")
H = _load("t13_helpers_for_audit", ROOT / "tests" / "test_transfer_order_e13.py")  # the module's own test helpers

E = math.exp


def pick_lines(lines):
    return [x for x in lines if " pick " in x]


def test_auditor_does_not_import_the_module():
    src = (ROOT / "proto" / "engine_shed" / "e13_audit.py").read_text()
    assert "transfer_order" not in re.sub(r'""".*?"""', "", src, flags=re.S)


def test_hand_values_four_rooms():
    """The 4-room fixture (rate 1,000 B/s, step 0, now 0; A short d 1.5 1 page; B short d 0.5 2 pages; C very_long
    d 30 3 pages; D long d 2 4 pages; Q 10,000 B), computed by hand, against the auditor's own key function."""
    k = {}
    for room, d, budget, b in (("A", 1.5, 2.0, 1000), ("B", 0.5, 2.0, 2000), ("C", 30.0, 10.0, 3000),
                               ("D", 2.0, 6.0, 4000)):
        k[room] = A.cap_order_key("hot_first", False, "ABCD".index(room), d, budget, b, 10000, 0.0, 1000.0, 0.0)
    assert math.isclose(k["A"][1], 1 - E(-8.5 / 2)) and k["A"][0][0] == 2
    assert math.isclose(k["B"][1], E(-0.75) * (1 - E(-4)) / 2)
    assert k["C"][0] == (3.0, 30.0, 2.0) and k["C"][1] == 0
    assert math.isclose(k["D"][1], (E(-1 / 3) - E(-4 / 3)) / 4)
    order = sorted("ABCD", key=lambda r: k[r][0])
    assert order == ["A", "B", "D", "C"]
    s = {room: A.cap_order_key("srpt_cap", False, "ABCD".index(room), d, budget, b, 0, 0.0, None, 0.0)[0]
         for room, d, budget, b in (("A", 1.5, 2.0, 1000), ("B", 0.5, 2.0, 2000), ("C", 30.0, 10.0, 3000),
                                    ("D", 2.0, 6.0, 4000))}
    assert sorted("ABCD", key=lambda r: s[r]) == ["A", "B", "C", "D"]
    s_late = A.cap_order_key("srpt_cap", False, 1, 0.5, 2.0, 2000, 0, 4.6, None, 0.0)[0]  # cap 4.5: capped
    assert s_late == (1.0, 4.5, 1.0)


def test_module_four_rooms_lines_pass():
    lines = []
    q, meta, failed, fails, t = H.make13("hot_first", step=0.0, lines=lines, init=1000.0)
    H.put_rooms(q, meta, [("A", 1.5, 0, 1), ("B", 0.5, 0, 2), ("C", 30.0, 2, 3), ("D", 2.0, 1, 4)])
    for now in (0.0, 1.0, 3.0, 7.0):
        t[0] = now
        q.get()
    n, mism = A.audit(lines, 0.0, require_ready=True)
    assert n == 4 and mism == []


def test_module_srpt_cap_lines_pass():
    lines = []
    q, meta, failed, fails, t = H.make13("srpt_cap", t=[10.0], lines=lines)
    H.put_rooms(q, meta, [("N", 11.0, None, 1), ("S1", 12.0, 0, 3), ("C1", 5.0, 0, 9), ("S2", 30.0, 2, 1),
                          ("C2", -4.0, 1, 50)])
    for _ in range(5):
        q.get()
    n, mism = A.audit(lines, 0.01, require_ready=True)
    assert n == 5 and mism == []


@pytest.mark.parametrize("order,cfg_kw,so", [("hot_first", None, None), ("srpt_cap", None, None)] + [
    ("mh_scav", {"ewma_init_bps": 2e4, "scav_order": o, "scav_g": math.inf}, o)
    for o in ("arrival", "least_late", "edf")])
def test_module_seeded_streams_pass(order, cfg_kw, so):
    total = 0
    for seed in range(20):
        _, _, lines = H._e13_stream(order, seed, cfg_kw)
        n, mism = A.audit(lines, 0.01, scav_order=so, require_ready=True)
        assert mism == [], (seed, mism[:2])
        total += n
    assert total > 100


def _one_hf_line():
    lines = []
    q, meta, failed, fails, t = H.make13("hot_first", step=0.0, lines=lines, init=1000.0)
    H.put_rooms(q, meta, [("A", 1.5, 0, 1), ("B", 0.5, 0, 2)])
    q.get()
    return pick_lines(lines)[0]


def test_tampered_h_is_caught():
    x = _one_hf_line()
    h = re.search(r" h=(\S+)", x).group(1)
    bad = x.replace(f" h={h}", f" h={float(h) * (1 + 1e-6)!r}")
    n, mism = A.audit([bad], 0.0)
    assert n == 1 and mism and "h/W" in mism[0][1][0]


def test_tampered_runner_up_is_caught():
    x = _one_hf_line()
    bad = re.sub(r" alt_b=\d+", " alt_b=999", x)
    n, mism = A.audit([bad], 0.0)
    assert mism and any("alt logged" in m for m in mism[0][1])


def test_runner_up_below_pick_is_caught():
    """Swap the picked and runner-up inputs' deadlines so the runner-up's recomputed key is smaller. Since D508 the
    order check reads the logged keys, so this tamper is caught as recomputed alt != logged alt."""
    x = _one_hf_line()  # picked A (d 1.5, 1 page), runner-up B (d 0.5, 2 pages)
    bad = re.sub(r" alt_d=\S+", " alt_d=1.5", x)
    bad = re.sub(r" alt_b=\d+", " alt_b=1", bad)
    bad = re.sub(r" alt_seq=\d+", " alt_seq=-1", bad)
    n, mism = A.audit([bad], 0.0)
    assert mism and any("alt logged" in m for m in mism[0][1])


def test_mh_scav_needs_its_order():
    _, _, lines = H._e13_stream("mh_scav", 0, {"ewma_init_bps": 2e4, "scav_order": "edf", "scav_g": math.inf})
    with pytest.raises(ValueError):
        A.audit(lines, 0.01)
    with pytest.raises(ValueError):
        A.mh_scav_key(False, True, 0, 1.0, 0.0, 10, 2.0, "mh", None)


def test_cli_exit_codes(tmp_path):
    lines = []
    q, meta, failed, fails, t = H.make13("srpt_cap", t=[10.0], lines=lines)
    H.put_rooms(q, meta, [("S1", 12.0, 0, 3), ("S2", 30.0, 2, 1)])
    q.get()
    q.get()
    p = tmp_path / "p0.log"
    p.write_text("\n".join(lines) + "\n")
    assert A.main([str(p), "--step", "0.01", "--no-require-ready-ids"]) == 0
    assert A.main([str(p), "--step", "0.01"]) == 0  # the module logs ready_ids (N7)
    p.write_text("\n".join(re.sub(r" ready_ids=\S+", "", x) for x in lines) + "\n")
    assert A.main([str(p), "--step", "0.01"]) == 1  # required on the CLI: a missing field is a mismatch
    p.write_text("\n".join(lines) + "\n")
    p.write_text("\n".join(re.sub(r" alt_b=\d+", " alt_b=0", x) for x in lines) + "\n")
    assert A.main([str(p), "--step", "0.01", "--no-require-ready-ids"]) == 1


def _with_ready(x, ids):
    return re.sub(r" ready_ids=\S+", "", x) + f" ready_ids={ids}"


def test_ready_ids_membership():
    x = _one_hf_line()  # picked A, runner-up B, ready=2
    assert A.audit([_with_ready(x, "A,B")], 0.0, require_ready=True)[1] == []
    for ids, msg in (("B", "picked room A"), ("A", "runner-up B"), ("A,B,C", "ready=2")):
        mism = A.audit([_with_ready(x, ids)], 0.0, require_ready=True)[1]
        assert mism and any(msg in m for m in mism[0][1]), ids
    stripped = re.sub(r" ready_ids=\S+", "", x)
    assert any("missing" in m for m in A.audit([stripped], 0.0, require_ready=True)[1][0][1])
    assert A.audit([x], 0.0, require_ready=True)[1] == []  # the module's own field passes


def test_module_four_rooms_with_a_not_ready_room():
    """The 4-room fixture plus E: short, d -10 (capped, so the smallest key), 1 page, not ready until after the
    second pick. E is not in ready_ids and is not picked while not ready; once ready it goes first (cap tier)."""
    lines = []
    q, meta, failed, fails, t = H.make13("hot_first", step=0.0, lines=lines, init=1000.0)
    ev = H.Ev(False)
    H.note(meta, "E", -10.0, 0, 1)
    q.put(H.chunk("E", 1, last=True, ev=ev))
    H.put_rooms(q, meta, [("A", 1.5, 0, 1), ("B", 0.5, 0, 2), ("C", 30.0, 2, 3), ("D", 2.0, 1, 4)])
    got = []
    for i, now in enumerate((0.0, 1.0, 3.0, 4.0, 8.0)):
        t[0] = now
        if i == 2:
            ev.done = True
        got.append(q.get().room)
    assert got == ["A", "B", "E", "D", "C"]
    pl = pick_lines(lines)
    ids = [A.KV.findall(x) and dict(A.KV.findall(x))["ready_ids"].split(",") for x in pl]
    assert "E" not in ids[0] and "E" not in ids[1] and "E" in ids[2]
    n, mism = A.audit(lines, 0.0, require_ready=True)
    assert n == 5 and mism == []
    claim = re.sub(r" room=A ", " room=E ", pl[0], count=1)  # a line claiming the not-ready E was picked
    assert any("not in ready_ids" in m for m in A.audit([claim], 0.0, require_ready=True)[1][0][1])


def test_missing_failed_is_a_mismatch():
    """D498 N4: the Failed state is read from failed=, never inferred from tier=0."""
    x = _one_hf_line()
    assert A.audit([x], 0.0)[1] == []
    mism = A.audit([re.sub(r" failed=\d", "", x)], 0.0)[1]
    assert mism and any("failed= missing" in m for m in mism[0][1])
    flipped = A.audit([re.sub(r" failed=0", " failed=1", x)], 0.0)[1]  # a Failed pick has key (0,0,seq)
    assert flipped and any("key logged" in m for m in flipped[0][1])


def test_missing_key_is_a_mismatch():
    x = _one_hf_line()
    mism = A.audit([re.sub(r" key=\S+", "", x, count=1)], 0.0)[1]
    assert mism and any("key= missing" in m for m in mism[0][1])


def test_budget_must_match_class():
    x = _one_hf_line()
    k = dict(A.KV.findall(x))
    assert A.RANK_BUDGET[int(A.num(k["class"]))] == A.num(k["B"])
    other = next(c for c in A.RANK_BUDGET if c != int(A.num(k["class"])))
    mism = A.audit([re.sub(r" class=\S+", f" class={other}", x, count=1)], 0.0)[1]
    assert mism and any("does not match class" in m for m in mism[0][1])


def test_module_logs_failed_on_cap_lines():
    lines = []
    q, meta, failed, fails, t = H.make13("srpt_cap", t=[10.0], lines=lines)
    H.put_rooms(q, meta, [("S1", 12.0, 0, 3), ("S2", 30.0, 2, 1)])
    q.get()
    assert all(" failed=" in x for x in pick_lines(lines))


U = 1.8e9  # D507: absolute Unix-time keys, as on the hosts


def _logged(t):
    return ",".join(repr(x) for x in t)


def test_logged_keys_near_unix_time_order_exactly():
    """D508: the runner-up check orders the logged repr doubles exactly: 1 s, 0.4 ms and 1 ULP apart."""
    for gap in (1.0, 4e-4):
        a, b = (2.0, U + 0.3748374, 19.0), (2.0, U + 0.3748374 + gap, 18.0)  # earlier key, larger seq
        assert A.parse_key(_logged(a)) < A.parse_key(_logged(b))
        assert not A.parse_key(_logged(b)) < A.parse_key(_logged(a))
    x = U + 0.3748374
    a, b = (2.0, x, 19.0), (2.0, math.nextafter(x, math.inf), 18.0)
    assert A.parse_key(_logged(a)) < A.parse_key(_logged(b)) and not A.parse_key(_logged(b)) < A.parse_key(_logged(a))


def test_logged_true_tie_falls_through_to_seq():
    a, b = (2.0, U + 0.5, 3.0), (2.0, U + 0.5, 4.0)
    assert A.parse_key(_logged(a)) < A.parse_key(_logged(b)) and not A.parse_key(_logged(b)) < A.parse_key(_logged(a))


def test_swapped_logged_key_and_alt_is_caught():
    x = _one_hf_line()
    k = dict(A.KV.findall(x))
    sw = re.sub(r" key=\S+", f" key={k['alt']}", x, count=1)
    sw = re.sub(r" alt=\S+", f" alt={k['key']}", sw, count=1)
    assert any("not below runner-up" in m for m in A.audit([sw], 0.0)[1][0][1])


def test_unix_time_hot_first_h_and_w_match_at_full_precision():
    """The 4-room hot_first fixture shifted to now = 1.8e9: the module's lines audit clean, and a tamper of h by one
    part in 1e8 is caught."""
    lines = []
    q, meta, failed, fails, t = H.make13("hot_first", step=0.0, t=[U], lines=lines, init=1000.0)
    H.put_rooms(q, meta, [("A", U + 1.5, 0, 1), ("B", U + 0.5, 0, 2), ("C", U + 30.0, 2, 3), ("D", U + 2.0, 1, 4)])
    got = [q.get().room for _ in range(4)]
    assert got[0] == "A"
    pl = pick_lines(lines)
    n, mism = A.audit(pl, 0.0, require_ready=True)
    assert n == 4 and mism == []
    h = A.num(dict(A.KV.findall(pl[0]))["h"])
    bad = re.sub(r" h=\S+", f" h={h * (1 + 1e-8)!r}", pl[0], count=1)
    assert A.audit([bad], 0.0)[1]


def test_halt_0906_log_audits_clean():
    log = ROOT / "results" / "e13_ops" / "host2" / "calib" / "halt_0906_demote_arr" / "p0.log"
    if not log.exists():
        pytest.skip("halt evidence not present (results/ is git-ignored)")
    n, mism = A.audit(log.read_text().splitlines(), 0.0108, scav_order="arrival", scav_g=math.inf, require_ready=True)
    assert n == 54 and mism == []


def test_halt_1157_log_audits_clean():
    d = ROOT / "results" / "e13_ops" / "host2" / "calib" / "halt_1157_tune_demote_arr"
    if not (d / "pick_lines.log").exists():
        pytest.skip("halt evidence not present (results/ is git-ignored)")
    import json
    arm = json.loads((d / "e13_arm.json").read_text())
    n, mism = A.audit((d / "pick_lines.log").read_text().splitlines(), float(arm["decode_step_s"]),
                      scav_order=arm["scav_order"], scav_g=float(arm["scav_g"]), require_ready=True)
    assert n == 618 and mism == []
