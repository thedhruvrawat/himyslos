#!/usr/bin/env python3
"""E13 armed list (docs/explore/E13_PLAN.md v0.5 FROZEN, sections 3, 8 and 10; N2): the K row, the window-to-host split,
each block's arm order and seed, the repeat FIFO runs, every environment setting per host, and each host's run_e13.sh
items in run order. One JSON file; its sha256 is printed for DECISIONS.

Rules, as the plan states them:
- K: for each host h, G_h = hours from its primary start t_h to END (12-10 02:30 UTC) less R_h = 6 L_h. A row fits
  when its runs fit the hosts' capacity in runs, sum over h of G_h / L_h (the hours counted in each host's run cost).
  The first fitting row of K1 to K8 is taken; below K8 the tool refuses (stop and ask the PI).
- Update (--update, B3; D501 SB1): G is recomputed from the given starts (host1's real primary start; host2's
  "remaining hours", so its start is the update time), and K is the first row whose runs still to do (its windows
  e0 to e(N-1) not done, times its arms, plus its subsets) fit and whose arms and subsets are all in the armed set.
  Windows done (--done, any set: the split interleaves hosts) and blocks begun (--begun) keep their host, seed and
  arm order; every one of them stays even beyond the new N, and the realized N is written. A begun block's runs
  count as still to do.
- Split: windows in order, each to the host whose assigned hours are furthest below its share G_h / G (assigned
  hours = blocks x arms x L_h; ties go to the earlier host in sorted order). Subset windows (M, then L) are split by
  the same rule with their own counters.
- Arm order of window e_k: numpy.random.default_rng(13 + k).permutation of the row's arms in the plan's table order
  (fifo, demote, cascade, srpt_cap, hf, niyama, capdrop). Subsets L and M use the five tier-A arms.
- Repeats: on each host, its first primary window's FIFO after its 4th primary block and after its last (one run if
  those coincide), named ..._fifo_rep1 and ..._fifo_rep2 (D501 SN4; _r<k> is the rerun suffix). They never enter a
  contrast.
Output form (read by e13_score.py --armed): blocks {kind: primary|M|L, window: k (int, e_k), host, seed, arms} and
repeats {kind: repeat, host, window: k, after_block: the window k of the host's block it follows, after_position: that
block's 1-based position among the host's primary blocks, tag: rep1|rep2}.
- Run order per host: its primary blocks in window order with the repeats placed, then its M blocks, then its L blocks.

usage: python e13_arm_list.py --host host2:2026-12-08T16:00:00:0.18 --host host1:2026-12-08T21:47:00:0.18 \
         --settings settings.json --out armed.json [--update OLD.json --done e0,e2,... --begun e8]
settings.json: {"host2": {"compress": .., "compress_L": .., "rung": .., "model": .., "decode_step": ..,
  "ewma_init": .., "r_opt": .., "demote_rate": "ewma"|"ropt", "pf_mem": .., "df_mem": .., "module_sha256": ..}, ...}
"""

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

END = dt.datetime(2026, 12, 10, 2, 30, tzinfo=dt.UTC)
RESERVE_L = 6  # R_h = 6 L_h: two repeat FIFO runs, up to 3 reruns, one L of slack
ARMS = ("fifo", "demote", "cascade", "srpt_cap", "hf", "niyama", "capdrop")  # the plan's table order
TIER_A = ARMS[:5]
SUBSET_RUNS = 6 * len(TIER_A)  # each subset: 6 windows x 5 tier-A arms
# row -> (primary blocks N, arms, subsets); runs = N x len(arms) + 30 per subset (section 8's Runs column)
K_ROWS = {
    "K1": (36, ARMS, ("L", "M")),
    "K2": (36, ARMS[:6], ("L", "M")),
    "K3": (30, ARMS, ("M",)),
    "K4": (24, ARMS, ("M",)),
    "K5": (24, ARMS[:6], ("M",)),
    "K6": (20, TIER_A, ("M",)),
    "K7": (16, TIER_A, ()),
    "K8": (12, TIER_A, ()),
}
PRIMARY = [f"e{k}" for k in range(36)]
SUBSET_WINDOWS = {"L": [f"e{k}" for k in range(36, 42)], "M": [f"e{k}" for k in range(42, 48)]}
SHORT = {"host1": "h1", "host2": "h2"}


def runs_of(row):
    n, arms, subsets = K_ROWS[row]
    return n * len(arms) + SUBSET_RUNS * len(subsets)


def capacity(hosts):
    """G_h in hours per host, and the capacity in runs, sum of G_h / L_h."""
    g = {h: max(0.0, (END - v["start"]).total_seconds() / 3600 - RESERVE_L * v["L"]) for h, v in hosts.items()}
    return g, sum(g[h] / hosts[h]["L"] for h in hosts)


def runs_left(row, done=()):
    """Runs a row still needs: its primary windows e0 to e(N-1) not yet done (D501 SB1: done windows beyond N do not
    count), times its arms, plus its subsets (never begun before the primary ends). A begun block counts as not done."""
    n, arms, subsets = K_ROWS[row]
    left = len(set(PRIMARY[:n]) - set(done))
    return left * len(arms) + SUBSET_RUNS * len(subsets)


def choose_k(cap_runs, armed=None, done=()):
    """The first row that fits; with an armed set (the update), also contained in it, and fitting the runs left."""
    for row in K_ROWS:
        _, arms, subsets = K_ROWS[row]
        if armed is not None and not (set(arms) <= set(armed["arms"]) and set(subsets) <= set(armed["subsets"])):
            continue
        if runs_left(row, done) <= cap_runs + 1e-9:
            return row
    raise SystemExit("no K row fits: stop and ask the PI (section 8)")


def arm_order(window, arms):
    k = int(window[1:])
    return [str(a) for a in np.random.default_rng(13 + k).permutation(list(arms))], 13 + k


def split(windows, hosts, g, n_arms, preset=None):
    """Assign windows in order, each to the host furthest below its share G_h / G of the assigned hours."""
    total = sum(g.values())
    share = {h: (g[h] / total if total > 0 else 1 / len(hosts)) for h in hosts}
    assigned = dict.fromkeys(hosts, 0.0)
    out = {}
    for w in windows:
        if preset and w in preset:
            h = preset[w]
        else:
            a = sum(assigned.values())
            h = max(sorted(hosts), key=lambda x: share[x] - (assigned[x] / a if a > 0 else 0.0))
        out[w] = h
        assigned[h] += n_arms * hosts[h]["L"]
    return out


def build(hosts, settings, old=None, done=(), begun=()):
    """done: primary windows fully run (any set, D501 SB1); begun: blocks in progress at the update. Both keep their
    host, seed and arm order from the old list; a begun block's runs still count as left."""
    if (done or begun) and not old:
        raise SystemExit("--done and --begun need --update")
    blocks_old = {f"e{b['window']}": b for b in old["blocks"] if b["kind"] == "primary"} if old else {}
    for w in set(done) | set(begun):
        if w not in blocks_old:
            raise SystemExit(f"window {w} (--done or --begun) is not a primary block of the old armed list")
    done, begun = [w for w in PRIMARY if w in set(done)], [w for w in PRIMARY if w in set(begun)]
    if set(done) & set(begun):
        raise SystemExit(f"windows both done and begun: {sorted(set(done) & set(begun))}")
    kept = set(done) | set(begun)
    g, cap = capacity(hosts)
    row = choose_k(cap, armed=old["armed_set"] if old else None, done=done)
    n, arms, subsets = K_ROWS[row]
    windows = [w for w in PRIMARY if w in set(PRIMARY[:n]) | kept]  # every kept window stays, even beyond N
    host_of = split(windows, hosts, g, len(arms), preset={w: blocks_old[w]["host"] for w in kept})
    blocks = []
    for w in windows:
        if w in kept:  # kept exactly as armed: a block already begun never moves host (section 8)
            blocks.append(dict(blocks_old[w]))
            continue
        order, seed = arm_order(w, arms)
        blocks.append({"kind": "primary", "window": int(w[1:]), "host": host_of[w], "seed": seed, "arms": order})
    for s in ("M", "L"):
        if s in subsets:
            sh = split(SUBSET_WINDOWS[s], hosts, g, len(TIER_A))
            for w in SUBSET_WINDOWS[s]:
                order, seed = arm_order(w, TIER_A)
                blocks.append({"kind": s, "window": int(w[1:]), "host": sh[w], "seed": seed, "arms": order})
    repeats, items = [], {}
    for h in sorted(hosts):
        prim = [b for b in blocks if b["kind"] == "primary" and b["host"] == h]
        after = sorted({min(4, len(prim)), len(prim)} - {0})
        for i, a in enumerate(after, 1):
            repeats.append({"kind": "repeat", "host": h, "window": prim[0]["window"],
                            "after_block": prim[a - 1]["window"], "after_position": a, "tag": f"rep{i}"})
        items[h] = host_items(h, blocks, repeats, settings[h])
    return {
        "plan_sha256": None, "row": row, "N_armed": n, "N_realized": len(windows), "arms": list(arms),
        "subsets": list(subsets), "armed_set": {"arms": list(arms), "subsets": list(subsets)},
        "runs": runs_of(row) + len(repeats), "capacity_runs": round(cap, 3),
        "hosts": {h: {"start": hosts[h]["start"].isoformat(), "L_h": hosts[h]["L"], "G_h": round(g[h], 3)}
                  | settings[h] for h in sorted(hosts)},
        "end": END.isoformat(), "reserve_L": RESERVE_L, "done": done, "begun": begun,
        "blocks": blocks + repeats, "items": items, "env": {h: env_of(settings[h]) for h in sorted(hosts)},
    }


def slice_name(s, block):
    w = f"e{block['window']}"
    if block["kind"] == "L":
        return f"c{s['compress_L']}_{w}.jsonl"
    if block["kind"] == "M":
        return f"c{s['compress']}_{w}_M.jsonl"
    return f"c{s['compress']}_{w}.jsonl"


def host_items(h, blocks, repeats, s):
    """run_e13.sh items for one host, in run order."""
    out, short = [], SHORT[h]
    prim = [b for b in blocks if b["kind"] == "primary" and b["host"] == h]
    for i, b in enumerate(prim, 1):
        tag = "" if b["kind"] == "primary" else b["kind"]
        out += [f"run:{a}:e13_{short}_e{b['window']}{tag}_{a}:{slice_name(s, b)}" for a in b["arms"]]
        for r in repeats:
            if r["host"] == h and r["after_position"] == i:
                out.append(f"run:fifo:e13_{short}_e{r['window']}_fifo_{r['tag']}:{slice_name(s, prim[0])}")
    for kind in ("M", "L"):
        for b in (b for b in blocks if b["kind"] == kind and b["host"] == h):
            out += [f"run:{a}:e13_{short}_e{b['window']}{kind.lower()}_{a}:{slice_name(s, b)}" for a in b["arms"]]
    return out


def env_of(s):
    """run_e13.sh's environment for the host (every arm reads the same)."""
    return {"DECODE_STEP": str(s["decode_step"]), "EWMA_INIT": str(s["ewma_init"]), "R_OPT": str(s["r_opt"]),
            "DEMOTE_RATE": s["demote_rate"], "MODULE_SHA256": s["module_sha256"], "MODEL": s["model"],
            "PF_MEM": str(s.get("pf_mem", "")), "DF_MEM": str(s.get("df_mem", "")), "RUNG": s["rung"]}


def parse_host(text):
    name, rest = text.split(":", 1)
    start, L = rest.rsplit(":", 1)
    if name not in SHORT:
        raise SystemExit(f"unknown host {name}")
    t = dt.datetime.fromisoformat(start)
    return name, {"start": t if t.tzinfo else t.replace(tzinfo=dt.UTC), "L": float(L)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", action="append", required=True, help="NAME:ISO_START_UTC:L_HOURS")
    ap.add_argument("--settings", type=Path, required=True)
    ap.add_argument("--plan", type=Path, default=Path(__file__).resolve().parents[2] / "docs/explore/E13_PLAN.md")
    ap.add_argument("--update", type=Path, help="the armed list being updated (K update at host1's start)")
    ap.add_argument("--done", default="", help="comma-separated primary windows fully run (any set)")
    ap.add_argument("--begun", default="", help="comma-separated primary windows begun but not finished")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    hosts = dict(parse_host(x) for x in a.host)
    settings = json.loads(a.settings.read_text())
    missing = set(hosts) - set(settings)
    if missing:
        raise SystemExit(f"no settings for {sorted(missing)}")
    for h in hosts:
        if settings[h]["demote_rate"] not in ("ewma", "ropt"):
            raise SystemExit(f"{h}: demote_rate must be ewma or ropt")
    old = json.loads(a.update.read_text()) if a.update else None
    out = build(hosts, settings, old, [w for w in a.done.split(",") if w], [w for w in a.begun.split(",") if w])
    out["plan_sha256"] = hashlib.sha256(a.plan.read_bytes()).hexdigest()
    if old:
        out["updated_from_sha256"] = hashlib.sha256(a.update.read_bytes()).hexdigest()
    text = json.dumps(out, indent=1, sort_keys=True) + "\n"
    a.out.write_text(text)
    print(f"{hashlib.sha256(text.encode()).hexdigest()}  {a.out}  row={out['row']} N={out['N_realized']}")


if __name__ == "__main__":
    sys.exit(main())
