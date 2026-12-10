"""The engine look-ahead shed for SGLang 1b38828 (proto/deadline/src/deadline_shed.py, patches_1b38828/).

- The rules against kvsim's own code (sim/kvsim/handoff.py `Handoff._drops` for drop='late' and 'admission',
  `Handoff._timeout_at` for the prefill-aware timeout) on random states, driven through a stub of the simulator so
  the comparison runs kvsim's lines, not a copy of them.
- Inert without a deadline, with mode 'off', and on a server without SGLANG_DEADLINE_SHED_ENABLE=1.
- The B board, the coefficient file, the request fields, the log filter.
- The patches: the module the patch adds equals src/deadline_shed.py; `git apply --check` on 1b38828 and `ast.parse`
  of every patched file, when a clone at 1b38828 is available (HIMYSLOS_SGLANG_1B38828, a git checkout holding that
  commit). Nothing from SGLang is imported or run.
"""

import ast
import heapq
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvsim.handoff import Handoff, HandoffPolicy

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "proto" / "deadline" / "src" / "deadline_shed.py"
PATCH_DIR = ROOT / "proto" / "deadline" / "patches_1b38828"
PATCHES = sorted(PATCH_DIR.glob("*.patch"))
COMMIT = "1b38828feaae401bf1efeca6bf920cb609b7d009"
NEW_MODULE = "python/sglang/srt/disaggregation/deadline_shed.py"

_spec = importlib.util.spec_from_file_location("deadline_shed", SRC)
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)

COEF = {"tn": {"a": 0.02, "b": 4e-5, "c": 2e-10}, "co": {"k": 0.01}, "step": {"s0": 0.025, "s1": 2e-4},
        "b_fixed": 24}


def model(form="co", **over):
    return ds.ShedModel.from_dict({**COEF, **over}, form)


# ---- kvsim's code on a stub

SITE_STATE = {"pa": "waiting_grant_pre", "pq": "queued_prefill", "dw": "loaded"}


def kvsim_drops(pol, state, deadline, now, tokens, t_of_n, step, slots, cap):
    """Run Handoff._drops on one request in `state`, with the prefill time function t_of_n; True if it drops."""
    q = SimpleNamespace(fate="", state=state, r=SimpleNamespace(deadline=deadline, tokens=tokens, rid=0, klass="s"),
                        slot_held=False, d=0, granted=False)
    dropped = []
    stub = SimpleNamespace(
        pol=pol, m=SimpleNamespace(decode_step=step, prefill=SimpleNamespace(time=t_of_n), batch_cap=cap),
        late=[(now - 1.0, 0)], reqs={0: q}, d_slots={0: slots}, _epoch=0, _predicted=0,
        _drop=lambda q_, fate: dropped.append(fate))
    stub._tn = lambda q_: Handoff._tn(stub, q_)
    heapq.heapify(stub.late)
    Handoff._drops(stub, now)
    return bool(dropped)


def random_case(rng):
    now = 1000.0 + rng.uniform(0, 100)
    n = rng.choice([1, 256, 1024, 4096, 8192, 16384, 30000])
    b = rng.randint(0, 96)
    scale = rng.choice([0.75, 1.0, 1.25])
    deadline = now + rng.uniform(-0.2, 3.0)
    cap = rng.choice([8, 32, 96])
    slots = rng.randint(cap - 2, cap)
    return now, n, b, scale, deadline, cap, slots


@pytest.mark.parametrize("form", ["idle", "co"])
def test_late_matches_kvsim_prio_late(form):
    """Sites pa, pq and dw against kvsim's drop='late' in waiting_grant_pre, queued_prefill and loaded-without-slot,
    with kvsim's T(n) set to the engine's T_hat at the same B and tn_error = the request's scale."""
    m = model(form)
    rng = random.Random(7)
    seen = {True: 0, False: 0}
    for _ in range(3000):
        now, n, b, scale, deadline, cap, slots = random_case(rng)
        site = rng.choice(ds.SITES)
        got = ds.decide(site, "late", deadline, now, n, b, scale, m, batch_full=slots >= cap)
        pol = HandoffPolicy(reserve="arrival", drop="late", tn_error=scale)
        want = kvsim_drops(pol, SITE_STATE[site], deadline, now, n, lambda k, b=b: m.t_hat(k, b), m.step(b),
                           slots, cap)
        assert got.drop == want, (site, now, n, b, scale, deadline, slots, cap)
        seen[want] += 1
    assert min(seen.values()) > 300  # both verdicts are exercised


def test_preset_is_prio_late():
    """The rule the engine implements is the frozen preset's drop mode."""
    from kvsim.handoff import POLICIES
    assert POLICIES["sglang_early_prio_late"].drop == "late"
    assert POLICIES["sglang_early_prio_late"].reserve == "arrival"


def test_edf_matches_kvsim_admission():
    """Mode edf (patch 0003) against kvsim's drop='admission' while waiting for the grant: no T_hat term."""
    m = model()
    rng = random.Random(3)
    for _ in range(1000):
        now, n, b, scale, deadline, cap, slots = random_case(rng)
        got = ds.decide("pa", "edf", deadline, now, n, b, scale, m, ready=True)
        want = kvsim_drops(HandoffPolicy(drop="admission"), "waiting_grant_pre", deadline, now, n,
                           lambda k: 99.0, m.step(b), slots, cap)
        assert got.drop == want
        assert math.isnan(got.t_hat)
        assert ds.decide("pa", "edf", deadline, now, n, b, scale, m, ready=False).drop is False
        assert ds.decide("pq", "edf", deadline, now, n, b, scale, m) is None


def test_ptimeout_matches_kvsim_timeout_at():
    m = model()
    rng = random.Random(5)
    for _ in range(500):
        now, n, b, scale, deadline, _, _ = random_case(rng)
        off = rng.choice([-0.25, 0.0, 0.25, 0.5])
        pol = HandoffPolicy(drop="timeout", timeout_prefill_aware=True, timeout_offset_s=off, tn_error=scale)
        q = SimpleNamespace(r=SimpleNamespace(deadline=deadline, tokens=n, klass="s"))
        stub = SimpleNamespace(pol=pol, m=SimpleNamespace(
            decode_step=m.step(b), prefill=SimpleNamespace(time=lambda k, b=b: m.t_hat(k, b))))
        stub._tn = lambda q_, stub=stub: Handoff._tn(stub, q_)
        assert ds.ptimeout_at(deadline, n, b, scale, off, m) == pytest.approx(Handoff._timeout_at(stub, q))
        plain = HandoffPolicy(drop="timeout", timeout_offset_s=off)
        assert ds.timeout_at(deadline, off) == Handoff._timeout_at(SimpleNamespace(pol=plain, m=stub.m), q)


def test_site_masks():
    m = model()
    args = (0.0, 1024, 8, 1.0, m)  # now, n, b, scale, model; deadline far in the past: every subject drops
    for mode, sites in ds.MODES.items():
        for site in ds.SITES:
            d = ds.decide(site, mode, -100.0, *args, batch_full=True)
            assert (d is not None) == (site in sites), (mode, site)
    assert ds.MODES["late_nodw"] == ("pa", "pq")


def test_inert_without_deadline_or_mode():
    m = model()
    for site in ds.SITES:
        for mode in ds.MODES:
            assert ds.decide(site, mode, None, 0.0, 1024, 8, 1.0, m, batch_full=True) is None
        assert ds.decide(site, "off", -1.0, 0.0, 1024, 8, 1.0, m, batch_full=True) is None
        assert ds.decide(site, "bogus", -1.0, 0.0, 1024, 8, 1.0, m, batch_full=True) is None
    # dw only drops when the batch is full
    assert ds.decide("dw", "late", -1.0, 0.0, 1024, 8, 1.0, m, batch_full=False).drop is False


def test_edf_order_and_skip_leave_stock_requests_alone():
    reqs = [("off", 5.0), ("edf", 9.0), ("late", 1.0), ("edf", 2.0), ("off", None)]
    order = sorted(range(len(reqs)), key=lambda i: ds.edf_key(*reqs[i]))
    assert order == [3, 1, 0, 2, 4]  # edf requests first by deadline, the rest in their given order
    stock = [("off", 5.0), ("late", 1.0), ("off", None)]
    assert sorted(range(3), key=lambda i: ds.edf_key(*stock[i])) == [0, 1, 2]
    assert ds.skip_when_no_fit("edf", 1.0) and not ds.skip_when_no_fit("late", 1.0)
    assert not ds.skip_when_no_fit("edf", None)


def test_model_forms_and_file(tmp_path):
    m = model()
    assert m.t_idle(1000) == pytest.approx(0.02 + 0.04 + 2e-4)
    assert m.t_hat(1000, 10, 1.25) == pytest.approx(m.t_idle(1000) * 1.1 * 1.25)
    assert model("idle").t_hat(1000, 50) == pytest.approx(m.t_idle(1000))  # idle ignores B
    assert m.step(10) == pytest.approx(0.027)
    tab = model(co={"table": [[0, 1.0], [32, 1.4], [96, 2.0]]})
    assert tab.t_hat(1000, 16) == pytest.approx(m.t_idle(1000) * 1.2)
    assert tab.t_hat(1000, 200) == pytest.approx(m.t_idle(1000) * 2.0)
    with pytest.raises(ValueError):
        model(co={"k": 0.1, "table": [[0, 1.0]]})
    with pytest.raises(ValueError):
        model(co={})
    with pytest.raises(ValueError):
        ds.ShedModel.from_dict(COEF, "bogus")
    path = tmp_path / "coef.json"
    path.write_text(json.dumps(COEF))
    assert ds.ShedModel.from_file(str(path)) == m


def test_engine_shed_from_env(tmp_path):
    off = ds.EngineShed.from_env("decode", writer=True, environ={})
    assert not off.enabled and off.model is None
    off.publish_b(5)  # a no-op when off
    with pytest.raises(ValueError):
        ds.EngineShed.from_env("decode", writer=True, environ={ds.ENABLE_ENV: "1"})
    coef = tmp_path / "coef.json"
    coef.write_text(json.dumps(COEF))
    env = {ds.ENABLE_ENV: "1", ds.COEF_ENV: str(coef), ds.B_FILE_ENV: str(tmp_path / "b")}
    prefill = ds.EngineShed.from_env("prefill", writer=False, environ=env)
    assert prefill.prefill_b(10.0) == (24.0, pytest.approx(math.nan, nan_ok=True))  # nothing published yet
    decode = ds.EngineShed.from_env("decode", writer=True, environ=env)
    decode.board.publish(17, now=9.5)
    b, age = prefill.prefill_b(10.0)
    assert (b, age) == (17.0, pytest.approx(0.5))
    with pytest.raises(ValueError):
        ds.EngineShed.from_env("router", writer=False, environ=env)


def test_bboard_rejects_a_torn_write(tmp_path):
    path = str(tmp_path / "b")
    w = ds.BBoard(path, writer=True)
    r = ds.BBoard(path, writer=False)
    assert r.read() is None
    w.publish(3, now=1.0)
    assert r.read() == (3, 1.0)
    w._mm[0:8] = (w._seq + 1).to_bytes(8, "little")  # a writer stopped mid-write: seq odd
    assert r.read() is None
    assert ds.BBoard(str(tmp_path / "missing"), writer=False).read() is None


def test_request_fields_and_parsers():
    assert ds.request_fields(None, "late", 1.25) == (None, "off", 1.0)
    assert ds.request_fields(5.0, None, None) == (5.0, "off", 1.0)
    assert ds.request_fields("5", "LATE", "0.75") == (5.0, "late", 0.75)
    for bad in (("x", "late", 1.0), (5.0, "nope", 1.0), (5.0, "late", -1.0), (5.0, "late", "nan"),
                (float("inf"), "late", 1.0), (5.0, ["late"], 1.0)):
        assert ds.request_fields(*bad) == (None, "off", 1.0), bad
    for f in (ds.parse_deadline, ds.parse_scale):
        with pytest.raises(ValueError):
            f("inf")
    with pytest.raises(ValueError):
        ds.parse_mode("late_all")


def test_log_once_and_line():
    lo = ds.LogOnce(cap=2)
    assert lo.should_log("a", "pa", False) and not lo.should_log("a", "pa", False)
    assert lo.should_log("a", "pa", True)  # every drop logs
    assert lo.should_log("a", "pq", False)
    lo.should_log("b", "pa", False)
    assert lo.should_log("a", "pa", False)  # evicted by the cap
    line = ds.log_line(rid="r1", site="pq", mode="late", now=1.0, n=10, b=3, b_age=0.01,
                       d=ds.Decision(True, 0.5, 0.03), deadline=1.2)
    assert line.startswith("DEADLINE_SHED rid=r1 site=pq mode=late ") and line.endswith("verdict=drop")
    assert ds.drop_message("pq", "late").startswith("deadline_exceeded")


# ---- the patches


def touched(patch: Path) -> list:
    return re.findall(r"^\+\+\+ b/(\S+)$", patch.read_text(), flags=re.M)


def added_file_text(patch: Path, path: str):
    text = patch.read_text()
    m = re.search(rf"^diff --git a/{re.escape(path)} b/{re.escape(path)}\n(.*?)(?=^diff --git |\Z)", text, re.M | re.S)
    if m is None:
        return None
    lines = m.group(1).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("@@")) + 1
    return "".join(line[1:] + "\n" for line in lines[start:] if line.startswith("+"))


def test_patch_set_and_module_copy():
    assert [p.name for p in PATCHES] == ["0001-engine-deadline-field.patch", "0005-shed-late.patch",
                                         "0006-transfer-order.patch"]  # 0006: E5, tests/test_transfer_order.py
    assert added_file_text(PATCHES[0], NEW_MODULE) == SRC.read_text()
    assert set(touched(PATCHES[1])) == {"python/sglang/srt/disaggregation/decode.py",
                                        "python/sglang/srt/disaggregation/prefill.py"}


def test_hooks_are_guarded():
    """A/A by construction: every behaviour the patch adds sits behind the server switch (shed.enabled), and inside
    it behind the request's own mode (decide returns None for 'off' and for no deadline, tested above)."""
    added = "\n".join(line[1:] for line in PATCHES[1].read_text().splitlines()
                      if line.startswith("+") and not line.startswith("+++"))
    assert "if self.shed.enabled and not is_pp_mode:" in added  # EDF sort and site pa
    assert "if self.shed.enabled and ds.skip_when_no_fit(" in added  # edf skip
    assert "self.disagg_decode_prealloc_queue.shed.enabled" in added  # site dw
    assert "if not shed.enabled or get_parallel().pp_size > 1:" in added  # site pq
    assert "def publish_b" not in added and "shed.publish_b(" in added  # publish_b is a no-op when off (tested)
    assert added.count("ds.decide(") == 3


def _clone():
    path = os.environ.get("HIMYSLOS_SGLANG_1B38828")
    if not path or not Path(path, ".git").exists():
        return None
    ok = subprocess.run(["git", "-C", path, "cat-file", "-t", COMMIT], capture_output=True, text=True)
    return Path(path) if ok.returncode == 0 and ok.stdout.strip() == "commit" else None


@pytest.mark.skipif(_clone() is None or shutil.which("git") is None,
                    reason="set HIMYSLOS_SGLANG_1B38828 to a git clone holding 1b38828")
def test_patches_apply_on_1b38828_and_parse(tmp_path):
    clone = _clone()
    new_files = {NEW_MODULE, "python/sglang/srt/disaggregation/transfer_order.py"}  # created by 0001 and 0006
    files = sorted({f for p in PATCHES for f in touched(p)} - new_files)
    for f in files:
        dst = tmp_path / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(subprocess.run(["git", "-C", str(clone), "show", f"{COMMIT}:{f}"], check=True,
                                       capture_output=True).stdout)
    for p in PATCHES:
        subprocess.run(["git", "apply", "--check", str(p)], cwd=tmp_path, check=True)
        subprocess.run(["git", "apply", str(p)], cwd=tmp_path, check=True)
    for f in files + sorted(new_files):
        ast.parse((tmp_path / f).read_text(), filename=f)
    assert (tmp_path / NEW_MODULE).read_text() == SRC.read_text()
