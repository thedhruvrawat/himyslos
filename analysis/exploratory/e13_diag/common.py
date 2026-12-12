"""E13 diagnosis (EXPLORATORY, development data; hardware logs). Shared loaders.

V and failure classes follow the independent QA re-derivation (docs/review/QA_E13_SCORE_2026-12-10.md, its scratch
qa.py): warm-up arrivals before 6/compress dropped; served = first token, finish != abort, no error;
V = 1 if on time else exp(-lateness/slo); unserved = 0.
"""
import collections
import glob
import json
import math
import os
import re

ROOT = os.environ.get('E13_RUNS', 'results/e13_ops')  # <ROOT>/<host>/design_runs/<run>
ARMS = ['fifo', 'demote', 'cascade', 'srpt_cap', 'hf', 'niyama', 'capdrop']
RX = re.compile(r'e13_[a-z0-9]+_e(\d+)([lm]?)_(\w+)$')


def runs(include_lm=False, include_rep=True):
    """{(window, arm): (dir, host)}; window like 'e20' or 'e36l'; arm may be fifo_rep1."""
    out = {}
    for d in sorted(glob.glob(f'{ROOT}/*/design_runs/e13_*')):
        m = RX.search(d)
        if not m:
            continue
        w = f'e{m.group(1)}{m.group(2)}'
        if m.group(2) and not include_lm:
            continue
        if 'rep' in m.group(3) and not include_rep:
            continue
        out[(w, m.group(3))] = (d, os.path.basename(os.path.dirname(os.path.dirname(d))))
    return out


def served(r):
    return r['first_token_s'] is not None and r.get('finish') != 'abort' and r['error'] is None


def module_drops(d):
    s = set()
    for line in open(d + '/p0.log', errors='replace'):
        if 'mh_fail' in line:
            mm = re.search(r'room=(-?\d+)', line)
            if mm:
                s.add(int(mm.group(1)))
    return s


def score(d):
    rj = json.load(open(d + '/replay/run.json'))
    warm = 6.0 / rj['slice_meta']['compress']
    recs = [json.loads(x) for x in open(d + '/replay/requests.jsonl') if x.strip()]
    recs = [r for r in recs if r['arrival_s'] >= warm]
    drops = module_drops(d)
    V = ot = 0.0
    fc = collections.Counter()
    for r in recs:
        if served(r):
            late = r['first_token_s'] - r['arrival_s'] - r['slo']
            r['_late'] = late
            V += 1.0 if late <= 0 else math.exp(-late / r['slo'])
            ot += late <= 0
        else:
            r['_late'] = None
            if r.get('room') is not None and int(r['room']) in drops:
                c = 'module_drop'
            elif r.get('prefill_status') not in (200, 'closed', None):
                c = 'engine_error'
            elif r.get('closed_at_end') and not r.get('error'):
                c = 'client_close'
            elif r.get('error') and re.search(r'(TimeoutError|timed out|timeout)', r['error'], re.I):
                c = 'client_timeout'
            else:
                c = 'engine_error'
            r['_fail'] = c
            fc[c] += 1
    n = len(recs)
    return dict(V=V / n, ot=ot / n, n=n, fc=fc, recs=recs, t0=rj['t0_unix'])


SEND = re.compile(r'TRANSFER_ORDER send shard=(\d+) room=(-?\d+) last=(\d) bytes=(\d+) t0=([\d.]+) t1=([\d.]+) send_s=([\d.]+)')


def kv(line):
    return dict(re.findall(r'(\w+)=(\S+)', line))


def p0_events(d):
    """Sends, picks and transport-failure events from p0.log."""
    sends, picks, ev = [], [], collections.Counter()
    sess_fail, sess_rec = [], []
    for line in open(d + '/p0.log', errors='replace'):
        if 'TRANSFER_ORDER send' in line:
            m = SEND.search(line)
            sends.append(dict(shard=int(m.group(1)), room=int(m.group(2)), last=int(m.group(3)),
                              bytes=int(m.group(4)), t0=float(m.group(5)), t1=float(m.group(6)),
                              send_s=float(m.group(7))))
        elif 'TRANSFER_ORDER pick' in line:
            picks.append(kv(line.split('TRANSFER_ORDER pick', 1)[1]))
        elif 'batchTransferSync: transfer FAILED' in line:
            ev['te_fail'] += 1
        elif re.search(r'Session \S+ failed\.', line):
            ev['session_failed'] += 1
            sess_fail.append(line[1:20])
        elif 'recovered via probe' in line:
            ev['session_recovered'] += 1
            sess_rec.append(line[1:20])
        elif 'Prefill transfer failed' in line:
            ev['prefill_transfer_failed'] += 1
            if 'is not alive' in line:
                ev['not_alive'] += 1
    return sends, picks, ev, sess_fail, sess_rec
