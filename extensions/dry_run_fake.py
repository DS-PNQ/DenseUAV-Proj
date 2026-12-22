# Dry run of the DenseUAV notebooks on a fake DenseUAV rendered from a synthetic world (known GPS, heading, K_CAM = 1),
# with the ViT replaced by a fixed random patch projection and the segmentation network by a threshold on the blue roofs.
# Usage: dry_run_fake.py notebook.ipynb workdir
import json, math, os, sys
import numpy as np
import cv2
from PIL import Image

nb_path, work = sys.argv[1], sys.argv[2]
root = os.path.join(work, 'fake')
GSD, K_TRUE, LAT0, LON0, EARTH_R = 0.5, 1.0, 30.3, 120.1, 6378137.0
Z20 = 156543.03392 * math.cos(math.radians(LAT0)) / 2 ** 20  # approx: the notebook uses the mean latitude of the places
SIDE = {80: 640 * Z20, 90: 768 * Z20, 100: 896 * Z20}
rng = np.random.default_rng(0)

if not os.path.exists(root):
    n = 700  # world px at 0.5 m/px = 350 m
    world = np.zeros((n, n, 3), np.float32)
    for s, a in ((8, 1.0), (24, 0.6), (64, 0.3)):  # smooth multi-scale colour texture
        world += a * cv2.resize(rng.normal(0, 1, (n // s, n // s, 3)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    for _ in range(250):  # roofs, blue saturated so that the stub segmentation of the mask notebook can find them
        (x, y), (w, h) = rng.integers(0, n, 2), rng.integers(8, 30, 2)
        box = cv2.boxPoints(((float(x), float(y)), (float(w), float(h)), float(rng.uniform(0, 90)))).astype(np.int32)
        col = rng.uniform(-2, 2, 3)
        col[2] = 4.0
        cv2.fillPoly(world, [box], col.tolist())
    world = np.clip(127 + 40 * world, 0, 255).astype(np.uint8)
    lat = np.arange(8) * 20.0 + 105  # places on a 20 m lattice, metres from the world corner (east, south)
    places = [(e, s) for s in lat for e in lat]
    gps_lines = []

    def render(e, s, psi, w, h):  # w x h image at GSD whose pixel offset o from its centre sees world point (e, s) + Rot_psi o
        A = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
        b = np.array([e, s]) / GSD - A @ np.array([(w - 1) / 2, (h - 1) / 2])
        return cv2.warpAffine(world, np.c_[A, b], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    for k, (e, s) in enumerate(places):
        cls = f'{k:06d}'
        lon = LON0 + math.degrees(e / (EARTH_R * math.cos(math.radians(LAT0))))
        la = LAT0 - math.degrees(s / EARTH_R)
        gps_lines.append(f'test/gallery_satellite/{cls}/H80.tif E{lon:.9f} N{la:.9f} 0\n')
        os.makedirs(f'{root}/test/gallery_satellite/{cls}')
        for hgt in (80, 90, 100):
            px = round(SIDE[hgt] / GSD)
            tile = render(e, s, 0.0, px, px)
            Image.fromarray(tile).save(f'{root}/test/gallery_satellite/{cls}/H{hgt}.tif')
            old = np.clip(tile.astype(np.int16) + rng.integers(-6, 7, tile.shape), 0, 255).astype(np.uint8)
            Image.fromarray(old).save(f'{root}/test/gallery_satellite/{cls}/H{hgt}_old.tif')
        if k % 2 == 0:  # half the places have queries
            os.makedirs(f'{root}/test/query_drone/{cls}')
            for hgt in (80, 90, 100):
                short = round(K_TRUE * hgt / GSD)
                img = render(e, s, rng.uniform(0, 2 * math.pi), round(short * 4 / 3), short)
                Image.fromarray(img).save(f'{root}/test/query_drone/{cls}/H{hgt}.JPG', quality=95)
    open(f'{root}/Dense_GPS_ALL.txt', 'w').writelines(gps_lines)

nb = json.load(open(nb_path, encoding='utf-8'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
s1 = next(i for i, s in enumerate(code) if 'CKPT = sorted(glob' in s)
a, b = code[s1].index('CKPT = sorted('), code[s1].index('\n\nt = time.time()\nfq, fg')
stub = '''
D_FAKE = 64
_P = torch.randn(3 * 16 * 16, D_FAKE, generator=torch.Generator().manual_seed(1))


def tokens(x):
    """fake ViT: a fixed random projection of every 16 x 16 patch (row-major token order, like timm)."""
    p = F.unfold(x.float() / 255, 16, stride=16).transpose(1, 2)  # (bs, 196, 768)
    return (p @ _P.to(x.device)).half()


def d4_features(x):
    f = F.normalize(tokens(x).float().mean(1), dim=1)
    return torch.stack([f, f], 1)
'''
code[s1] = code[s1][:a] + stub + code[s1][b:]
for i, s in enumerate(code):  # mask notebook: the Inria network becomes a threshold on the blue roofs
    if 'SEG_CKPT = sorted(' in s:
        code[i] = 'del TM, Tq\nseg_logits = lambda x: (x[:, 2].float() - 235) / 5\n'
os.environ.update(DENSEUAV_ROOT=root, WORK=work, INPUT=work, MPLBACKEND='Agg')
g = {'display': print, '__name__': '__main__'}
for i, s in enumerate(code):
    print(f'===== code cell {i}', flush=True)
    exec(compile(s, f'cell{i}', 'exec'), g)
if 'K_STAR' in g:
    print('K_STAR', g['K_STAR'])
if 'diff_test' in os.path.basename(nb_path):  # run wplus_denseuav.ipynb in the same workdir first: the old rows must be equal
    import pandas as pd
    W, N = pd.read_csv(f'{work}/wplus/per_query.csv'), pd.read_csv(f'{work}/diff_test/per_query.csv')
    assert (W['query'] == N['query']).all()
    for r in (g['STAGE1'], g['HYBRID'], g['VOTE'], g['VOTE_DENSE']):
        o = r if f'{r}: place' in W else f'{r} (K_CAM 1.0)'
        assert (W[f'{o}: place'] == N[f'{r}: place']).all() and np.allclose(W[f'{o}: err (m)'], N[f'{r}: err (m)'], atol=1e-3), r
    e = np.linalg.norm(N[[f"{g['B']}: east (m)", f"{g['B']}: south (m)"]].to_numpy() - N[['true east (m)', 'true south (m)']].to_numpy(), axis=1)
    assert np.allclose(e, N[f"{g['B']}: err (m)"], atol=1e-3)
    for p in (g['p_a'], g['p_b']):
        assert (np.linalg.norm(g['pos'][p] - g['pos'][g['p1']], axis=1) <= 50 + 1e-6).all(), 'the chosen place must be a candidate'
    z = g['block_test'](g['HYBRID'], g['HYBRID'])
    assert z['diff'] == 0 and z['block p'] == 1 and len(pd.read_csv(f'{work}/diff_test/tests.csv')) == 7
    print('dry run OK: stage 1, hybrid, vote and vote + dense equal wplus_denseuav.ipynb query by query')
