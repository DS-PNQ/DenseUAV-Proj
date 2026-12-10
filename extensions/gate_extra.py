"""Extra numbers from gate_visloc per_frame.csv (Kaggle run 2026-12-10): the gates of the notebook rebuilt exactly
(best_tau, LOFO), then error-tail metrics the notebook did not print. Usage: gate_extra.py <per_frame.csv>"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding='utf-8')
R = pd.read_csv(sys.argv[1], dtype={'flight': str})
FL, ans, better = R.flight.to_numpy(), R.answered.to_numpy(), R.better.to_numpy()
ew, ep = R['err vote_dense'].to_numpy(), R['err prior'].to_numpy()


def best_tau(x, lab):  # verbatim from the notebook
    ok = np.isfinite(x)
    cand = np.r_[-np.inf, np.unique(np.quantile(x[ok], np.linspace(0, 1, 201))), np.inf]
    return cand[int(np.argmax([((ok & (x >= t)) == lab).sum() for t in cand]))]


x = np.where(ans, R.support.to_numpy(float), -np.inf)
TAU, o = {}, np.zeros(len(R), bool)
for fl in np.unique(FL):
    te = FL == fl
    TAU[fl] = best_tau(x[~te], better[~te])
    o[te] = ans[te] & (x[te] >= TAU[fl])
# must equal the notebook's LOFO n1 gate: coverage 56.2165 %, right choice 77.9595 %
assert abs(100 * o.mean() - 56.2165) < 1e-3 and abs(100 * (o == better).mean() - 77.9595) < 1e-3
print('LOFO n1 thresholds by left-out flight:', {k: round(float(v), 2) for k, v in TAU.items()})

GATES = {'always W+': ans.copy(), 'n1 gate (LOFO)': o, 'always prior': np.zeros(len(R), bool), 'oracle': ans & better}
rows = {}
for k, g in GATES.items():
    e = np.where(g, ew, ep)
    rows[k] = {'mean (m)': e.mean(), 'median (m)': np.median(e), 'p90 (m)': np.quantile(e, .9),
               'p95 (m)': np.quantile(e, .95), 'max (m)': e.max(), '> 100 m %': 100 * (e > 100).mean(),
               '> 200 m %': 100 * (e > 200).mean(), '<= 25 m %': 100 * (e <= 25).mean(), '<= 50 m %': 100 * (e <= 50).mean()}
T = pd.DataFrame(rows).T
print(T.round(2).to_string())

# paired frame-level: does the gate's answer get closer than always-W+? (only frames where the gate closed differ)
diff = o != ans
closer = (ep < ew) & diff
farther = (ep > ew) & diff
print(f'gate closed on {diff.sum()} frames: prior closer on {closer.sum()}, W+ closer on {farther.sum()}, '
      f'p = {binomtest(int(closer.sum()), int(closer.sum() + farther.sum())).pvalue:.2g}')
print('closed frames: W+ error median', np.median(ew[diff]).round(1), 'p90', np.quantile(ew[diff], .9).round(1),
      '| opened frames: W+ error median', np.median(ew[o]).round(1), 'within 25 m %', (100 * (ew[o] <= 25).mean()).round(2))
print('W+ hits within 25 m lost by closing:', int(((ew <= 25) & diff).sum()), 'of', int((ew <= 25).sum()))

by = pd.DataFrame({'fl': FL, 'w': ew, 'g': np.where(o, ew, ep), 'p': ep})
B = by.groupby('fl').agg(W_mean=('w', 'mean'), gate_mean=('g', 'mean'), W_p90=('w', lambda e: e.quantile(.9)),
                         gate_p90=('g', lambda e: e.quantile(.9)), prior=('p', 'first'))
B['coverage %'] = pd.Series(o).groupby(FL).mean().values * 100
print(B.round(1).to_string())
up, down = int((B.gate_mean < B.W_mean).sum()), int((B.gate_mean > B.W_mean).sum())
print(f'mean error, gate vs always W+: better on {up} flights, worse on {down}, sign p = {binomtest(up, up + down).pvalue:.3g}')
up, down = int((B.gate_p90 < B.W_p90).sum()), int((B.gate_p90 > B.W_p90).sum())
print(f'p90 error, gate vs always W+: better on {up} flights, worse on {down}, sign p = {binomtest(up, up + down).pvalue:.3g}')
