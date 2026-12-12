"""Q4 (EXPLORATORY): how much a new never-drop send order could plausibly recover.
1. Per window, the best V among the six never-drop arms (an optimistic, noise-inflated oracle over existing orders)
   against cascade, over all 36 windows and the 8 congested ones (q2_regime split B).
2. In the congested windows, the share of served requests' lateness spent before prefill starts (qwait = prefill
   forward entry - arrival), per arm: time no send order acts on directly."""
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import runs, score  # noqa: E402

ND = ['fifo', 'demote', 'cascade', 'srpt_cap', 'hf', 'niyama']
CONG = ['e2', 'e6', 'e9', 'e13', 'e17', 'e20', 'e28', 'e33']
R = runs(include_rep=False)
S = {k: score(d) for k, (d, h) in R.items()}
W = sorted({w for w, _ in S}, key=lambda x: int(x[1:]))
for name, ws in (('all36', W), ('congested8', CONG)):
    best = st.mean(max(S[(w, a)]['V'] for a in ND) for w in ws)
    print(f'{name}: mean V best-of-six never-drop {best:.3f}, cascade {st.mean(S[(w, "cascade")]["V"] for w in ws):.3f},'
          f' capdrop {st.mean(S[(w, "capdrop")]["V"] for w in ws):.3f}')
for a in ND + ['capdrop']:
    qw = lt = 0.0
    for w in CONG:
        s = S[(w, a)]
        for r in s['recs']:
            if r['_late'] is None or r['_late'] <= 0:
                continue
            e = r.get('prefill_forward_entry_time')
            if e:
                qw += min(max(e - (s['t0'] + r['arrival_s']), 0.0), r['_late'])
                lt += r['_late']
    print(f'{a:9s} congested8: share of total lateness (late served requests) spent before prefill entry {qw / lt:.2f}')
