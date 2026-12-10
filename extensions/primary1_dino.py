"""PRIMARY 1 of gate_dino_visloc.ipynb, computed afterwards from both runs' per_frame.csv (the ViT-B gate run was not
attached on Kaggle). Same code path as the notebook's tests cell: frames joined on (flight, frame), pilot = every 5th
frame of each flight table, exact McNemar on vote + dense within 25 m, sign test over flights on the per-flight rate.
Usage: primary1_dino.py <visloc_gate_dino/per_frame.csv> <visloc_gate/per_frame.csv>"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding='utf-8')
PRIMARY, FRAME_STEP = 25, 1
R = pd.read_csv(sys.argv[1], dtype={'flight': str})  # DINOv2 run, rows in flight order as written by the notebook
V = pd.read_csv(sys.argv[2], dtype={'flight': str}).set_index(['flight', 'frame'])['err vote_dense']
FL, ew = R.flight.to_numpy(), R['err vote_dense'].to_numpy()
ev_vit = V.reindex(pd.MultiIndex.from_frame(R[['flight', 'frame']])).to_numpy()
assert len(V) == len(R) and not np.isnan(ev_vit).any(), 'the ViT-B gate run must cover the same frames'
R['qi'] = R.groupby('flight').cumcount() * FRAME_STEP  # verbatim from the notebook
conf = (R.qi % 5 != 0).to_numpy()
every = np.ones(len(R), bool)


def mcnemar(new, ref):  # verbatim from the notebook
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    return b, c, binomtest(c, b + c).pvalue if b + c else 1.0


def by_flight(a, b, mask, agg='mean', lower=False):  # verbatim from the notebook
    d = pd.DataFrame({'fl': FL[mask], 'a': a[mask], 'b': b[mask]}).groupby('fl').agg(agg)
    up, down = int((d.a > d.b).sum()), int((d.a < d.b).sum())
    up, down = (down, up) if lower else (up, down)
    return {'flights better': up, 'flights worse': down, 'sign p': binomtest(up, up + down).pvalue if up + down else 1.0}


def hits_test(name, new, ref, mask):  # verbatim from the notebook
    l, g, p = mcnemar(new[mask], ref[mask])
    return {'test': name, 'frames': int(mask.sum()), 'new': 100 * new[mask].mean(), 'ref': 100 * ref[mask].mean(),
            'lost': l, 'gained': g, 'p': p, **by_flight(new.astype(float), ref.astype(float), mask)}


T = pd.DataFrame([
    hits_test(f'PRIMARY 1: DINOv2 vs ViT-B, vote + dense <= {PRIMARY} m, outside the pilot', ew <= PRIMARY, ev_vit <= PRIMARY, conf),
    hits_test(f'DINOv2 vs ViT-B, vote + dense <= {PRIMARY} m, every frame', ew <= PRIMARY, ev_vit <= PRIMARY, every),
    hits_test('DINOv2 vs ViT-B, vote + dense <= 50 m, every frame', ew <= 50, ev_vit <= 50, every),
    hits_test(f'DINOv2 vs ViT-B, vote + dense <= {PRIMARY} m, pilot frames only', ew <= PRIMARY, ev_vit <= PRIMARY, ~conf),
]).set_index('test')
pd.set_option('display.width', 250)
print(T.round(4).to_string())
m = conf
d = pd.DataFrame({'fl': FL[m], 'dino': (ew <= PRIMARY)[m], 'vit': (ev_vit <= PRIMARY)[m]}).groupby('fl').mean() * 100
print('\nwithin 25 m outside the pilot, by flight (%):')
print(d.round(2).T.to_string())
assert abs(100 * (ew <= PRIMARY).mean() - 41.95) < 0.01 and abs(100 * (ev_vit <= PRIMARY).mean() - 27.93) < 0.01  # the notebooks' headline rates
