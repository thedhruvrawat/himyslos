"""Hand cases for kvsim.workload (requests from trace frames)."""
import pandas as pd
import pytest

from kvsim.workload import from_frame

CLASSES = [("interactive", 0.5, 0), ("long", 6.0, 8192)]


def test_window_compression_classes_and_kv_bits():
    df = pd.DataFrame({"arrival_s": [5.0, 1.0, 3.0, 9.0], "input_tokens": [100, 9000, 200, 50]})
    rs = from_frame(df, kv_bytes_per_token=10, classes=CLASSES, start_s=1.0, end_s=9.0, compress=2.0)
    assert [r.arrival for r in rs] == [0.0, 1.0, 2.0]  # arrivals 1, 3, 5 shifted by 1 and halved; 9 is outside
    assert [r.tokens for r in rs] == [9000, 200, 100]
    assert [(r.klass, r.slo) for r in rs] == [("long", 6.0), ("interactive", 0.5), ("interactive", 0.5)]
    assert rs[0].kv_bits == 8 * 9000 * 10 and [r.rid for r in rs] == [0, 1, 2]


def test_fixed_state_bytes_are_added_per_request():
    df = pd.DataFrame({"arrival_s": [0.0], "input_tokens": [100]})
    assert from_frame(df, 10, CLASSES, fixed_bytes=1000)[0].kv_bits == 8 * (100 * 10 + 1000)


def test_tick_jitter_stays_inside_each_tick_and_depends_only_on_the_seed():
    df = pd.DataFrame({"tick_lo_s": [0.0] * 50 + [3.0] * 50, "tick_hi_s": [3.0] * 50 + [6.0] * 50,
                       "input_tokens": [10] * 100})
    a = from_frame(df, 1, CLASSES, jitter=True, seed=4)
    b = from_frame(df, 1, CLASSES, jitter=True, seed=4)
    assert [r.arrival for r in a] == [r.arrival for r in b]
    assert all(0.0 <= r.arrival < 6.0 for r in a) and sorted(r.arrival for r in a) == [r.arrival for r in a]
    assert [r.arrival for r in from_frame(df, 1, CLASSES, jitter=True, seed=5)] != [r.arrival for r in a]


def test_classes_need_a_catch_all_row():
    df = pd.DataFrame({"arrival_s": [0.0], "input_tokens": [10]})
    with pytest.raises(ValueError):
        from_frame(df, 1, [("long", 6.0, 8192)])
