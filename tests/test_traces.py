"""Hand-checked cases for the trace helpers in traces/prepare.py."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "prepare", pathlib.Path(__file__).resolve().parents[1] / "traces" / "prepare.py")
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


def test_quantized_ticks_use_median_gap_and_stop_at_next_timestamp():
    # 10 rows on 4 distinct stamps (2.5 per stamp): quantized, gaps 3, 3, 6 so the width is 3 s
    t = np.array([0, 0, 0, 3, 3, 6, 6, 6, 6, 12], dtype=float)
    lo, hi, info = prepare.ticks(t, 1e-3)
    assert info["quantized"] and info["width_s"] == 3.0 and info["max_per_ts"] == 4
    assert np.array_equal(lo, t)
    assert np.array_equal(hi, [3, 3, 3, 6, 6, 9, 9, 9, 9, 15])


def test_tick_never_overlaps_the_next_stamp():
    # gaps 1, 3, 3: width 3, but the first tick must end at the next stamp (1 s)
    t = np.array([0, 0, 1, 1, 4, 4, 7, 7], dtype=float)
    lo, hi, info = prepare.ticks(t, 1e-3)
    assert info["width_s"] == 3.0
    assert np.array_equal(hi, [1, 1, 4, 4, 7, 7, 10, 10])


def test_unquantized_ticks_use_the_native_unit():
    t = np.array([0.0, 0.5, 1.2])
    lo, hi, info = prepare.ticks(t, 1e-3)
    assert not info["quantized"]
    assert np.allclose(hi - lo, 1e-3)


def test_jitter_stays_in_tick_and_is_seeded():
    lo = np.array([0.0, 0.0, 3.0, 6.0])
    hi = np.array([3.0, 3.0, 6.0, 9.0])
    a, b, c = prepare.jitter(lo, hi, 1), prepare.jitter(lo, hi, 1), prepare.jitter(lo, hi, 2)
    assert np.all((a >= lo) & (a < hi))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_prefix_hits_file_order_and_strictly_earlier_ticks():
    hash_ids = [[1, 2, 3], [1, 2, 4], [1, 5], [6]]
    tick_key = [0, 0, 1, 1]
    file_hits, tick_hits = prepare.prefix_hits(hash_ids, tick_key)
    # row 1 reuses blocks 1, 2 from row 0 in file order, but they share a tick
    assert file_hits.tolist() == [0, 2, 1, 0]
    assert tick_hits.tolist() == [0, 0, 1, 0]
