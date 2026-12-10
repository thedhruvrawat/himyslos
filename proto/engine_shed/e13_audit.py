#!/usr/bin/env python3
"""E13 order audit (plan v0.4 section 9; D493 W8): an independent reimplementation of the E13 pick keys, checked
against every pick line of one run. It does not import the module (proto/deadline/src/transfer_order_e13.py); the
keys are written from docs/explore/HOT_FIRST_DESIGN.md section 2 and 4 and the plan. Pure stdlib.

usage: python proto/engine_shed/e13_audit.py P0_LOG --step S [--scav-order O] [--scav-g G] [--json OUT]
Exit status 0 when every audited pick agrees, 1 on any mismatch (a halt in the plan), 2 on a usage error.

Per pick line of order hot_first, srpt_cap or mh_scav, from that line's fields only:
1. recompute the picked key (and, for hot_first, h and W) and compare with the logged key, tier, h and W;
2. recompute the runner-up's key from its alt_* inputs (sharing key_now, Q and r) and compare with the logged alt;
3. check logged key < logged alt exactly, as plain tuple order on the module's repr doubles (D508; keys are unique
   through seq);
4. explicit state (D498 N4): key= and, on hot_first and srpt_cap lines, failed= must be present (missing is a
   mismatch); B must equal the budget of the logged class= rank;
5. ready-set membership (plan v0.5 N7): the picked room and the runner-up are in the logged `ready_ids`, whose count
   equals `ready=`, and a runner-up is logged whenever two or more rooms are ready. Required on the CLI (a missing
   field is a mismatch) unless --no-require-ready-ids.
Recomputed against logged floats compare with rel_tol 1e-12, abs_tol 1e-9 (D507); logged floats are repr.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

CAP_K = 2.0
RANK_BUDGET = {0: 2.0, 1: 6.0, 2: 10.0}  # class rank -> budget, the slices' table
REL = 1e-12  # D507: 1e-9 merged Unix-time keys near 1.8e9 s within about 1.8 s
ABS = 1e-9
PICK = re.compile(r"TRANSFER_ORDER pick (.*)$")
KV = re.compile(r"(\w+)=(\S+)")
AUDITED = ("hot_first", "srpt_cap", "mh_scav")


def num(x):
    return None if x in ("nan", "none") else float(x)


def parse_key(x):
    return None if x == "none" else tuple(float(v) for v in x.split(","))


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a == b or math.isclose(a, b, rel_tol=REL, abs_tol=ABS)


def key_close(a, b):
    return a is not None and b is not None and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))


def cap_order_key(order, failed, seq, d, budget, b, q, now, r, step, tau_mult=1.0):
    """(key, h, W) for hot_first or srpt_cap (HOT_FIRST_DESIGN section 2 and 4(a), 4(b))."""
    if failed:
        return (0.0, 0.0, float(seq)), None, None
    if d is None or budget is None:
        return (5.0, float(seq)), None, None
    cap = d + CAP_K * budget
    if now + step > cap:
        return (1.0, cap, float(seq)), None, None
    if order == "srpt_cap":
        return (2.0, float(b), float(seq)), None, None
    tau = tau_mult * budget
    p = max(b, 1) / r
    f = now + p + step
    w = max(0.0, q - b) / r

    def v(t):
        return 1.0 if t <= d else math.exp(-(t - d) / tau)

    h = (v(f) - v(f + w)) / p
    if h > 0:
        return (2.0, -h, float(seq)), h, w
    if f <= d:
        return (3.0, d, float(seq)), h, w
    return (4.0, (f - d) / budget, float(seq)), h, w


def mh_scav_key(failed, bg, seq, d, klass, b, now, scav_order, scav_g):
    """E9 mh_scav: Failed rooms first; kept rooms by deadline; the background (late tier) after, by its order."""
    if failed:
        return (0.0, 0.0, float(seq))
    if not bg:
        return (1.0, math.inf if d is None else d, float(seq))
    budget = RANK_BUDGET.get(int(klass)) if klass is not None and math.isfinite(klass) and klass == int(klass) else None
    if scav_order == "least_late":
        x = math.inf if d is None else now - d
    elif scav_order == "edf":
        x = math.inf if d is None else d
    elif scav_order == "srpt":
        x = float(b)
    elif scav_order == "cap":
        x = math.inf if d is None or budget is None or scav_g is None else d + scav_g * budget
    elif scav_order == "arrival":
        x = math.inf if d is None or budget is None else d - budget
    else:
        raise ValueError(f"scav order {scav_order!r} is not auditable")
    return (2.0, x, float(seq))


def audit_line(f, step, scav_order=None, scav_g=None, tau_mult=1.0, require_ready=False):
    """List of problems for one parsed pick line (empty when it agrees)."""
    order, now, seq = f["order"], float(f["key_now"]), int(f["seq"])
    bad = []
    has_alt = f.get("alt_room", "none") != "none"
    if order == "mh_scav":
        d = num(f["d"]) if "d" in f else num(f["deadline"])  # d= is repr; the base line's deadline= is %.6f
        pick = mh_scav_key(f["failed"] == "1", f["bg"] == "1", seq, d, num(f["class"]),
                           int(f["remaining"]), now, scav_order, scav_g)
        alt = mh_scav_key(f["alt_failed"] == "1", f["alt_bg"] == "1", int(f["alt_seq"]), num(f["alt_d"]),
                          num(f["alt_class"]), int(f["alt_b"]), now, scav_order, scav_g) if has_alt else None
    else:
        r = num(f["r"]) if order == "hot_first" else None
        q = int(f["Q"])
        if "failed" not in f:  # D498 N4: the Failed state must be logged, not inferred from tier=0
            bad.append("failed= missing")
        failed = f.get("failed") == "1"
        budget, klass = num(f["B"]), num(f["class"])
        rank_ok = klass is not None and math.isfinite(klass) and klass == int(klass)
        want = RANK_BUDGET.get(int(klass)) if rank_ok else None
        if not close(budget, want):  # D498 N4: B must be the class rank's budget
            bad.append(f"B={f['B']} does not match class={f['class']}")
        pick, h, w = cap_order_key(order, failed, seq, num(f["d"]), budget, int(f["b"]), q, now, r, step, tau_mult)
        if int(f["tier"]) != int(pick[0]):
            bad.append(f"tier logged {f['tier']} recomputed {int(pick[0])}")
        if order == "hot_first" and not (close(num(f["h"]), h) and close(num(f["W"]), w)):
            bad.append(f"h/W logged {f['h']}/{f['W']} recomputed {h!r}/{w!r}")
        alt = cap_order_key(order, f["alt_failed"] == "1", int(f["alt_seq"]), num(f["alt_d"]), num(f["alt_B"]),
                            int(f["alt_b"]), q, now, r, step, tau_mult)[0] if has_alt else None
    if "ready_ids" in f:  # N7 (D494): the scan's ready set (heads ready, or Failed rooms), comma-separated room ids
        ids = [] if f["ready_ids"] == "none" else f["ready_ids"].split(",")
        if f["room"] not in ids:
            bad.append(f"picked room {f['room']} not in ready_ids")
        if has_alt and f["alt_room"] not in ids:
            bad.append(f"runner-up {f['alt_room']} not in ready_ids")
        if "ready" in f and f["ready"] != "nan" and int(float(f["ready"])) != len(ids):
            bad.append(f"ready={f['ready']} but {len(ids)} ready_ids")
        if not has_alt and len(ids) > 1:
            bad.append("no runner-up logged with more than one ready room")
    elif require_ready:
        bad.append("ready_ids missing")
    if "key" not in f:  # D498 N4: a missing key is a mismatch
        bad.append("key= missing")
    elif not key_close(pick, parse_key(f["key"])):
        bad.append(f"key logged {f['key']} recomputed {pick}")
    logged_alt = parse_key(f["alt"])
    if (alt is None) != (logged_alt is None) or (alt is not None and not key_close(alt, logged_alt)):
        bad.append(f"alt logged {f['alt']} recomputed {alt}")
    if "key" in f and logged_alt is not None and not parse_key(f["key"]) < logged_alt:
        # D508: the module's own doubles (repr) in plain tuple order; tolerance is only for recomputed vs logged
        bad.append(f"picked {f['key']} not below runner-up {f['alt']}")
    return bad


def audit(lines, step, scav_order=None, scav_g=None, tau_mult=1.0, require_ready=False):
    """(audited picks, mismatches as (line number, problems))."""
    n, mism = 0, []
    for i, line in enumerate(lines):
        m = PICK.search(line)
        if not m:
            continue
        f = dict(KV.findall(m.group(1)))
        if f.get("order") not in AUDITED:
            continue
        if f["order"] == "mh_scav" and scav_order is None:
            raise ValueError("mh_scav lines need --scav-order")
        n += 1
        bad = audit_line(f, step, scav_order, scav_g, tau_mult, require_ready)
        if bad:
            mism.append((i + 1, bad))
    return n, mism


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("--step", type=float, required=True)
    ap.add_argument("--scav-order")
    ap.add_argument("--scav-g", type=float)
    ap.add_argument("--no-require-ready-ids", action="store_true", help="only for logs from before the ready_ids field")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    n, mism = audit(a.log.read_text(errors="replace").splitlines(), a.step, a.scav_order, a.scav_g,
                    require_ready=not a.no_require_ready_ids)
    out = {"log": str(a.log), "audited": n, "mismatches": len(mism), "first": mism[:20]}
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    return 1 if mism else 0


if __name__ == "__main__":
    sys.exit(main())
