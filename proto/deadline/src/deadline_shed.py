"""Deadline shed for SGLang 1b38828 P/D serving (himyslos engine shed, DESIGN_ENGINE_SHED v1.1 section 9).

Installed verbatim as python/sglang/srt/disaggregation/deadline_shed.py by
proto/deadline/patches_1b38828/0001-engine-deadline-field.patch; tests/test_deadline_shed_1b38828.py checks that the
two copies agree. This file holds only pure rules plus a small shared-memory board; it imports nothing from SGLang
or torch, so it is tested on CPU. decode.py and prefill.py (patch 0005) call it.

Per request (headers, or the same-named body fields on /generate):
- x-override-deadline: absolute Unix time in seconds (arrival + class budget).
- x-override-deadline-shed: the mode, one of MODES. Missing means 'off': the request is stock.
- x-override-deadline-that-scale: the T_hat error factor (1 except in the injection rows).

The rules are kvsim's sglang_early_prio_late (sim/kvsim/handoff.py `_drops`, drop='late', states as below):
- site pa, decode prealloc queue (kvsim waiting_grant_pre): drop when now + T_hat(n, B) + step(B) > deadline;
- site pq, prefill waiting queue after the grant, first chunk not yet in a forward (kvsim queued_prefill): the same;
- site dw, decode waiting queue, KV loaded, no batch slot (kvsim loaded, not slot_held): drop when the running batch
  is full and now + step(B) > deadline.
Mode 'late_nodw' drops at pa and pq only (the scored ablation); late_pa, late_pq and late_dw keep one site each. Mode
'edf' is the earlier patch 0003 (kvsim sglang_early_edf_drop): EDF order and skip in the prealloc queue, and a drop of
a ready request once now + step(B) > deadline, with no T_hat term. A server without SGLANG_DEADLINE_SHED_ENABLE=1, or a
request with no deadline or mode 'off', behaves as stock.

The timeout rivals stay on the client (v1.1 section 2); `timeout_at` and `ptimeout_at` give their fire times from the
same T_hat so the client and the engine share one estimate.
"""

import json
import math
import mmap
import os
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass

DEADLINE_HEADER = "x-override-deadline"
SHED_HEADER = "x-override-deadline-shed"
SCALE_HEADER = "x-override-deadline-that-scale"

ENABLE_ENV = "SGLANG_DEADLINE_SHED_ENABLE"  # "1" turns the shed on for this server (both roles)
COEF_ENV = "SGLANG_DEADLINE_SHED_COEF"  # path of the E0 coefficient file (JSON, format in ShedModel)
FORM_ENV = "SGLANG_DEADLINE_SHED_FORM"  # 'co' (T_co(n, B), default) or 'idle' (T_idle(n), B ignored by T_hat)
B_FILE_ENV = "SGLANG_DEADLINE_SHED_B_FILE"  # the board the decode writes B to and the prefill reads
DEFAULT_B_FILE = "/dev/shm/himyslos_deadline_shed_b"

SITES = ("pa", "pq", "dw")
MODES = {
    "off": (),
    "late": ("pa", "pq", "dw"),
    "late_nodw": ("pa", "pq"),
    "late_pa": ("pa",),
    "late_pq": ("pq",),
    "late_dw": ("dw",),
    "edf": ("pa",),
}
# A dropped request fails fast with 410, outside every router's retryable set (408, 429, 5xx).
DROP_STATUS = 410
LOG_PREFIX = "DEADLINE_SHED"


def drop_message(site: str, mode: str) -> str:
    """The abort message; scorers match the 'deadline_exceeded' prefix (a pq drop reaches the client through the
    decode's failed-transfer path, status 500, with this text inside the error)."""
    return f"deadline_exceeded: shed at {site} (mode {mode})"


def parse_deadline(value: str) -> float:
    """A finite float; raises ValueError (SGLang answers 400)."""
    deadline = float(value)
    if not math.isfinite(deadline):
        raise ValueError(f"deadline must be finite, got {value!r}")
    return deadline


def parse_mode(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in MODES:
        raise ValueError(f"shed mode must be one of {sorted(MODES)}, got {value!r}")
    return mode


def parse_scale(value: str) -> float:
    scale = float(value)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"T_hat scale must be a positive number, got {value!r}")
    return scale


def request_fields(deadline, mode, scale) -> tuple:
    """(deadline, mode, scale) for Req from the request's fields. Header values were parsed already (a bad one is a
    400); a body field is not checked by SGLang, so any invalid value makes the request stock: (None, 'off', 1.0)."""
    try:
        d = None if deadline is None else parse_deadline(deadline)
        m = "off" if mode is None else parse_mode(mode)
        s = 1.0 if scale is None else parse_scale(scale)
    except (TypeError, ValueError):
        return None, "off", 1.0
    if d is None:
        return None, "off", 1.0
    return d, m, s


def _interp(table, x: float) -> float:
    """Piecewise-linear interpolation over sorted (x, y) pairs, clamped at both ends."""
    if x <= table[0][0]:
        return table[0][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:], strict=False):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return table[-1][1]


@dataclass(frozen=True)
class ShedModel:
    """T_hat and step from E0 (DESIGN_ENGINE_SHED v1.1 section 3 step 6). File format (JSON):

    {"tn": {"a": s, "b": s per token, "c": s per token^2},      T_idle(n) = a + b n + c n^2
     "co": {"k": per request} or {"table": [[B, m], ...]},       T_co(n, B) = T_idle(n) * m(B), m = 1 + k B or the
                                                                 piecewise-linear table (open item 2's fallback)
     "step": {"s0": s, "s1": s per request},                     step(B) = s0 + s1 B
     "b_fixed": B_med}                                           B when no live value exists (see EngineShed)

    form 'idle' makes T_hat = T_idle(n) (B ignored there); step(B) is used in both forms."""

    a: float
    b: float
    c: float
    co_k: float | None
    co_table: tuple
    s0: float
    s1: float
    b_fixed: float
    form: str = "co"

    @classmethod
    def from_dict(cls, d: dict, form: str = "co") -> "ShedModel":
        if form not in ("co", "idle"):
            raise ValueError(f"{FORM_ENV} must be 'co' or 'idle', got {form!r}")
        tn, co, step = d["tn"], d.get("co", {}), d["step"]
        table = tuple(sorted((float(x), float(y)) for x, y in co.get("table", ())))
        k = co.get("k")
        if form == "co" and (k is None) == (not table):
            raise ValueError("form 'co' needs exactly one of co.k and co.table")
        model = cls(a=float(tn["a"]), b=float(tn["b"]), c=float(tn.get("c", 0.0)),
                    co_k=None if k is None else float(k), co_table=table,
                    s0=float(step["s0"]), s1=float(step.get("s1", 0.0)), b_fixed=float(d["b_fixed"]), form=form)
        vals = [model.a, model.b, model.c, model.s0, model.s1, model.b_fixed] + [y for _, y in table]
        if not all(math.isfinite(v) for v in vals) or (model.co_k is not None and not math.isfinite(model.co_k)):
            raise ValueError("coefficients must be finite")
        return model

    @classmethod
    def from_file(cls, path: str, form: str = "co") -> "ShedModel":
        with open(path) as f:
            return cls.from_dict(json.load(f), form)

    def t_idle(self, n: int) -> float:
        return self.a + self.b * n + self.c * n * n

    def t_hat(self, n: int, b: float, scale: float = 1.0) -> float:
        """T_hat(n, B) times the request's scale (kvsim `_tn` with tn_error = scale)."""
        t = self.t_idle(n)
        if self.form == "co":
            t *= (1.0 + self.co_k * b) if self.co_k is not None else _interp(self.co_table, b)
        return t * scale

    def step(self, b: float) -> float:
        return self.s0 + self.s1 * b


@dataclass(frozen=True)
class Decision:
    drop: bool
    t_hat: float  # nan where the rule has no T_hat term
    step: float


def decide(site: str, mode: str, deadline: float | None, now: float, n: int, b: float, scale: float,
           model: ShedModel, *, batch_full: bool = False, ready: bool = True) -> Decision | None:
    """The rule at one site for one request, or None when the request is not subject to it (stock).

    ready: the decode request's handshake is done (DecodeRequest.waiting_for_input); only mode 'edf' reads it, as patch
    0003 dropped only ready requests. batch_full: site dw only. Strict inequalities, as kvsim's heap rule."""
    if deadline is None or site not in MODES.get(mode, ()):
        return None
    step = model.step(b)
    if mode == "edf":
        return Decision(ready and now + step > deadline, math.nan, step)
    if site == "dw":
        return Decision(batch_full and now + step > deadline, math.nan, step)
    t_hat = model.t_hat(n, b, scale)
    return Decision(now + t_hat + step > deadline, t_hat, step)


def edf_key(mode: str, deadline: float | None) -> tuple:
    """Prealloc sort key: requests in mode 'edf' with a deadline first, earliest first; all others after, in their
    stock order (the sort is stable)."""
    if mode == "edf" and deadline is not None:
        return (False, deadline)
    return (True, 0.0)


def skip_when_no_fit(mode: str, deadline: float | None) -> bool:
    """Mode 'edf' skips a request that does not fit; everything else stops the scan (stock)."""
    return mode == "edf" and deadline is not None


def timeout_at(deadline: float, offset: float) -> float:
    """The plain client TTFT timeout (prio_tout): it fires once now > deadline - offset."""
    return deadline - offset


def ptimeout_at(deadline: float, n: int, b: float, scale: float, offset: float, model: ShedModel) -> float:
    """The state-blind prefill-aware timeout (prio_ptout, D146): deadline - T_hat(n, B) - step(B) - offset, with B the
    client's latest reading of the decode's batch size (kvsim `_timeout_at` with timeout_prefill_aware)."""
    return deadline - model.t_hat(n, b, scale) - model.step(b) - offset


def log_line(*, rid: str, site: str, mode: str, now: float, n: int, b: float, b_age: float,
             d: Decision, deadline: float) -> str:
    """One decision, for the false-drop audit and F3. b_age: seconds since B was published (0 on the decode, nan if
    the prefill fell back to b_fixed)."""
    return (f"{LOG_PREFIX} rid={rid} site={site} mode={mode} now={now:.6f} n={n} B={b:g} B_age={b_age:.4f} "
            f"that={d.t_hat:.6f} step={d.step:.6f} deadline={deadline:.6f} verdict={'drop' if d.drop else 'keep'}")


class LogOnce:
    """Remembers which (rid, site) pairs have logged a 'keep', so a request waiting many passes logs its first keep
    and every drop, not one line per scheduler pass. Bounded: the oldest entries go first."""

    def __init__(self, cap: int = 200_000):
        self.cap = cap
        self._seen: OrderedDict = OrderedDict()

    def should_log(self, rid: str, site: str, drop: bool) -> bool:
        if drop:
            return True
        key = (rid, site)
        if key in self._seen:
            return False
        self._seen[key] = None
        if len(self._seen) > self.cap:
            self._seen.popitem(last=False)
        return True


class BBoard:
    """The decode's running-batch size B on a small shared file (a seqlock: one writer, many readers, one host).

    Layout: seq (u64), B (i64), wall time (f64), seq again (u64). The writer makes seq odd, writes B and the time, then
    makes it even; a reader accepts a read only when both seq words agree and are even. One P/D pair on one host (the
    twin) only: across hosts the prefill cannot read it and falls back to b_fixed."""

    _FMT = "<QqdQ"
    SIZE = struct.calcsize(_FMT)

    def __init__(self, path: str, writer: bool):
        self.path = path
        self.writer = writer
        self._mm = None
        self._seq = 0
        if writer:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                os.ftruncate(fd, self.SIZE)
                self._mm = mmap.mmap(fd, self.SIZE)
            finally:
                os.close(fd)
            self._mm[:] = bytes(self.SIZE)

    def publish(self, b: int, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self._seq += 1  # odd: a write is in progress
        self._mm[0:8] = struct.pack("<Q", self._seq)
        self._mm[8:24] = struct.pack("<qd", int(b), now)
        self._seq += 1
        self._mm[24:32] = struct.pack("<Q", self._seq)
        self._mm[0:8] = struct.pack("<Q", self._seq)

    def _open_reader(self) -> bool:
        if self._mm is None:
            try:
                fd = os.open(self.path, os.O_RDONLY)
            except OSError:
                return False
            try:
                if os.fstat(fd).st_size < self.SIZE:
                    return False
                self._mm = mmap.mmap(fd, self.SIZE, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
        return True

    def read(self, tries: int = 8) -> tuple | None:
        """(B, published wall time), or None if nothing valid was published."""
        if not self._open_reader():
            return None
        for _ in range(tries):
            seq1, b, t, seq2 = struct.unpack(self._FMT, self._mm[: self.SIZE])
            if seq1 == seq2 and seq1 % 2 == 0 and seq1 > 0:
                return b, t
        return None


class EngineShed:
    """What one server holds: whether the shed is on, the model, the B board and the log filter."""

    def __init__(self, enabled: bool, model: ShedModel | None, board: BBoard | None):
        self.enabled = enabled
        self.model = model
        self.board = board
        self.log_once = LogOnce()
        self.num_drops = 0

    @classmethod
    def from_env(cls, role: str, writer: bool, environ=os.environ) -> "EngineShed":
        """role: 'decode' (writes B when writer, the decode's first attention-TP rank) or 'prefill' (reads B).
        Off unless ENABLE_ENV is '1'; on, the coefficient file must load, or the server fails at start-up."""
        if environ.get(ENABLE_ENV, "0") != "1":
            return cls(False, None, None)
        path = environ.get(COEF_ENV)
        if not path:
            raise ValueError(f"{ENABLE_ENV}=1 needs {COEF_ENV}, the E0 coefficient file")
        model = ShedModel.from_file(path, environ.get(FORM_ENV, "co"))
        board_path = environ.get(B_FILE_ENV, DEFAULT_B_FILE)
        if role == "decode":
            board = BBoard(board_path, writer=True) if writer else None
        elif role == "prefill":
            board = BBoard(board_path, writer=False)
        else:
            raise ValueError(f"role must be 'decode' or 'prefill', got {role!r}")
        return cls(True, model, board)

    def publish_b(self, b: int) -> None:
        if self.enabled and self.board is not None and self.board.writer:
            self.board.publish(b)

    def prefill_b(self, now: float) -> tuple:
        """(B, age in seconds) for site pq: the decode's last published B, or (b_fixed, nan) when none is readable."""
        got = self.board.read() if self.board is not None else None
        if got is None:
            return self.model.b_fixed, math.nan
        b, t = got
        return float(b), max(0.0, now - t)
