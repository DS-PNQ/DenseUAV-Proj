"""Numbers computed after the mirror_visloc run (2026-12-22) from its per_frame.csv, not fixed in advance: the mirror gate
rebuilt exactly, a fixed threshold chosen under the hard condition, a null taken from votes in wrong discs, other limits for
"wrong", other random draws of the hard frames. With per_frame.csv of the gate notebooks as further arguments: the effect of
the 86 photos of flight 06 whose published positions are 6 rows out of step.
Usage: mirror_extra.py <mirror per_frame.csv> [<gate per_frame.csv> ...]"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding='utf-8')
R = pd.read_csv(sys.argv[1], dtype={'flight': str})
FL, n, Q = R.flight.to_numpy(), len(R), 0.10
FLS = sorted(set(FL))
xp, dp, xf, df, ep, ef = (R[c].to_numpy(float) for c in ('n1 photo', 'n1 mirror', 'n1 photo far', 'n1 mirror far', 'err vote', 'err far'))


def mirror(x, d):
    """The notebook's mirror_gate inside every flight."""
    acc = np.zeros(n, bool)
    for f in FLS:
        k = FL == f
        win, z = x[k] > d[k], np.maximum(x[k], d[k])
        o = np.argsort(-z, kind='stable')
        w, l, last = np.cumsum(win[o]), np.cumsum(~win[o]), np.r_[z[o][1:] != z[o][:-1], True]
        ok = np.flatnonzero(last & (1 + l <= Q * w))
        acc[k] = win & (z >= z[o][ok[-1]]) if len(ok) else False
    return acc


def fixed(x, wrong):
    """Threshold of each flight chosen with the labels of the other flights."""
    tau = {}
    for f in FLS:
        a, w = x[FL != f], wrong[FL != f]
        o = np.argsort(-a, kind='stable')
        k = np.flatnonzero(np.cumsum(w[o]) <= Q * np.arange(1, len(o) + 1))
        tau[f] = a[o][k[-1]] if len(k) else np.inf
    return x >= np.array([tau[f] for f in FL])


def wrong_disc(x, pool):
    """Benjamini-Hochberg on p-values from the votes of the photos in pool on a wrong disc of the same flight."""
    acc = np.zeros(n, bool)
    for f in FLS:
        k = FL == f
        null = xf[k & pool]
        p = (1 + (null[None] >= x[k][:, None]).sum(1)) / (1 + len(null))
        s = np.sort(p)
        j = np.flatnonzero(s <= Q * np.arange(1, len(s) + 1) / len(s))
        acc[k] = p <= s[j[-1]] if len(j) else False
    return acc


def by_flight(acc, e, limit=100):
    """accepted, wrong among accepted (0 if none), right ones kept (%), one row per flight."""
    w = e > limit
    return np.array([[100 * acc[k].mean(), 100 * (acc & w)[k].sum() / max(acc[k].sum(), 1), 100 * (acc & ~w)[k].sum() / max((~w)[k].sum(), 1)]
                     for k in (FL == f for f in FLS)])


coin = np.random.default_rng(7).random(n) < 0.5  # the notebook's hard half
mix = lambda a, b, c=coin: np.where(c, b, a)
x, d, e = mix(xp, xf), mix(dp, df), mix(ep, ef)
mn, ms, fs = mirror(xp, dp), mirror(x, d), fixed(x, e > 100)
A = {'normal: mirror': by_flight(mn, ep), 'normal: wrong-disc null': by_flight(wrong_disc(xp, np.ones(n, bool)), ep),
     'hard: mirror': by_flight(ms, e), 'hard: fixed threshold chosen under the hard condition': by_flight(fs, e),
     'hard: wrong-disc null (votes of the other half)': by_flight(wrong_disc(x, ~coin), e)}
# must equal the notebook's summary
assert np.allclose(A['normal: mirror'].mean(0), [65.59, 4.69, 79.09], atol=0.006) and np.allclose(A['hard: mirror'].mean(0), [31.75, 6.99, 74.02], atol=0.006)
print('means over flights: accepted, wrong among accepted, right ones kept (%)')
for k, v in A.items():
    print(f'  {k}: ' + ', '.join(f'{t:.2f}' for t in v.mean(0)))
a, b = A['hard: mirror'][:, 1], A['hard: fixed threshold chosen under the hard condition'][:, 1]
print(f'hard, mirror against that threshold: lower {(a < b).sum()}, higher {(a > b).sum()}, sign p {binomtest(int((a < b).sum()), int((a != b).sum())).pvalue:.3f}')
for limit in (50, 25):
    print(f'wrong = more than {limit} m: normal {by_flight(mn, ep, limit)[:, 1].mean():.2f} %, hard {by_flight(ms, e, limit)[:, 1].mean():.2f} %')
print('accepted frames by flight (normal, hard, all):', {f: (int(mn[FL == f].sum()), int(ms[FL == f].sum()), int((FL == f).sum())) for f in FLS})
used = np.array([ms[FL == f].any() for f in FLS])
print(f'hard, flights with accepted frames only: {a[used].mean():.2f} %')
rng, v = np.random.default_rng(0), []
for _ in range(300):
    c = rng.random(n) < 0.5
    v.append(by_flight(mirror(mix(xp, xf, c), mix(dp, df, c)), mix(ep, ef, c))[:, 1].mean())
print(f'300 other draws of the hard half: mean {np.mean(v):.2f} %, above 10 % in {100 * np.mean(np.array(v) > 10):.1f} %')

for path in sys.argv[2:]:
    g = pd.read_csv(path, dtype={'flight': str})
    num, six, err = g.frame.str.extract(r'_(\d+)\.')[0].astype(int), g.flight == '06', g['err vote_dense']
    bad = six & num.between(99, 184)
    r = lambda m: f'{100 * (err[m] <= 25).mean():.2f} % of {int(m.sum())}'
    print(f'{path}\n  vote + dense within 25 m: flight 06 before {r(six & (num < 99))}, out of step {r(bad)}, after {r(six & (num > 184))}; '
          f'flight 06 {r(six)} -> {r(six & ~bad)}; all {r(err.notna() | True)} -> {r(~bad)}')
