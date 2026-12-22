# Dry run of hsd_denseuav.ipynb on a fake DenseUAV: 16 places on a 20 m grid (12 training places, 4 with test queries,
# all 16 in the gallery), drone JPGs and satellite TIFs cut from one smooth random world, the RoPE ViT-B with random
# weights (HSD_PRETRAINED=0: nothing is downloaded), 1 + 2 epochs at batch 4. Four runs in the same workdir:
# 1. the time guard (HSD_HOURS=0) stops after stage 1 epoch 1;  2. resumes, stops after stage 2 epoch 1;
# 3. resumes, finishes and evaluates;  4. finds weights_final.pt and only evaluates, with the same numbers.
# A fake per_query.csv of an "earlier run" checks the pairing. Usage: dry_run_hsd.py notebook.ipynb workdir
import json, math, os, shutil, sys
import numpy as np
import cv2
import pandas as pd
import torch

nb_path, work = sys.argv[1], os.path.abspath(sys.argv[2])
root = os.path.join(work, 'fake_denseuav')
LON0, LAT0, MPP, N = 120.0, 30.0, 0.25, 1200  # world origin (lon, lat of pixel 0, 0), metres per pixel, pixels
rng = np.random.default_rng(0)
ids = [f'{i:06d}' for i in range(16)]
cell = {c: (90 + 20 * (i % 4), 90 + 20 * (i // 4)) for i, c in enumerate(ids)}  # metres (east, south) of every place
lonlat = lambda e, s: (LON0 + e / (111320 * math.cos(math.radians(LAT0))), LAT0 - s / 110540)

if not os.path.exists(root):
    world = np.zeros((N, N, 3), np.float32)
    for k, a in ((8, 1.0), (32, 0.6), (128, 0.3)):  # features of 2 to 32 m
        world += a * cv2.resize(rng.normal(0, 1, (N // k, N // k, 3)).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
    world = np.clip(127 + 40 * world, 0, 255).astype(np.uint8)
    cut = lambda c, w, h: cv2.getRectSubPix(world, (round(w / MPP), round(h / MPP)), (cell[c][0] / MPP, cell[c][1] / MPP))
    gps = []
    for i, c in enumerate(ids):
        drone_dir = f'{root}/train/drone/{c}' if i < 12 else f'{root}/test/query_drone/{c}'
        os.makedirs(drone_dir)
        for h in (80, 90, 100):
            cv2.imwrite(f'{drone_dir}/H{h}.JPG', cv2.resize(cut(c, h, 0.75 * h), (400, 300)), [cv2.IMWRITE_JPEG_QUALITY, 92])
            gps.append(f'{os.path.relpath(drone_dir, root).replace(os.sep, "/")}/H{h}.JPG')
        for split in (['train/satellite'] if i < 12 else []) + ['test/gallery_satellite']:
            os.makedirs(f'{root}/{split}/{c}')
            for h, side in ((80, 82.5), (90, 99.0), (100, 115.5)):
                tile = cv2.resize(cut(c, side, side), (256, 256))
                cv2.imwrite(f'{root}/{split}/{c}/H{h}.tif', tile)
                cv2.imwrite(f'{root}/{split}/{c}/H{h}_old.tif', np.clip(tile.astype(int) + 12, 0, 255).astype(np.uint8))
                gps += [f'{split}/{c}/H{h}.tif', f'{split}/{c}/H{h}_old.tif']
    open(f'{root}/Dense_GPS_ALL.txt', 'w').write(''.join(
        f'{p} E{lonlat(*cell[p.split("/")[-2]])[0]:.9f} N{lonlat(*cell[p.split("/")[-2]])[1]:.9f} 100.0\n' for p in gps))

# an "earlier run" to pair with: right on even queries, the next place on odd ones
q_paths = sorted(os.path.join(root, 'test', 'query_drone', c, f) for c in ids[12:] for f in os.listdir(f'{root}/test/query_drone/{c}'))
os.makedirs(f'{work}/fake_prev', exist_ok=True)
true = np.array([int(os.path.basename(os.path.dirname(p))) for p in q_paths])
pd.DataFrame({'query': [os.path.relpath(p, root) for p in q_paths], 'true place': true,
              'stage 1: fake: place': np.where(np.arange(len(true)) % 2 == 0, true, (true + 1) % 16)}).to_csv(
    f'{work}/fake_prev/per_query.csv', index=False)

shutil.rmtree(f'{work}/hsd', ignore_errors=True)
nb = json.load(open(nb_path, encoding='utf-8'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
os.environ.update(WORK=work, INPUT=work, DENSEUAV_ROOT=root, HSD_PRETRAINED='0', HSD_EPOCHS='1,2', HSD_BATCH='4',
                  HSD_WORKERS='0', HSD_CACHE=os.path.join(work, 'cache.npy'), MPLBACKEND='Agg')


def run(hours):
    if hours is None:
        os.environ.pop('HSD_HOURS', None)
    else:
        os.environ['HSD_HOURS'] = str(hours)
    g = {'display': print, '__name__': '__main__'}
    for i, s in enumerate(code):
        print(f'===== code cell {i}', flush=True)
        exec(compile(s, f'cell{i}', 'exec'), g)
    return g


ck = lambda: torch.load(f'{work}/hsd/ckpt.pt', map_location='cpu', weights_only=False)
g = run(0)
assert not g['DONE'] and g['STOP'] and (ck()['stage'], ck()['epoch']) == (1, 1)
assert g['JUNK'].sum() == 12 * 6 and len(g['PAIRS']) == 12 * 3 * 16, (g['JUNK'].sum(), len(g['PAIRS']))
print('augmentation:', g['AUG'].transforms[0], g['AUG'].transforms[4].transforms[1])
# the json script's setting: more pairs, and a checkpoint trained with 80 m / 5 must not be resumed with it
os.environ.update(HSD_D='100', HSD_NEIGH='30')
g = {'display': print, '__name__': '__main__'}
try:
    for i, s in enumerate(code):
        exec(compile(s, f'cell{i}', 'exec'), g)
    raise SystemExit('resumed a checkpoint trained with other pairs')
except AssertionError as e:
    assert 'checkpoint trained with D, neighbours = (80.0, 5)' in str(e), e
assert len(g['PAIRS']) == 12 * 3 * (6 + 2 * 11), len(g['PAIRS'])  # every other training place lies within 100 m
for k in ('HSD_D', 'HSD_NEIGH'):
    os.environ.pop(k)
g = run(0)
assert not g['DONE'] and (ck()['stage'], ck()['epoch']) == (2, 1)
g = run(None)
assert g['DONE'] and not os.path.exists(f'{work}/hsd/ckpt.pt')
assert [(r['stage'], r['epoch']) for r in g['LOG']] == [(1, 1), (2, 1), (2, 2)], g['LOG']
assert g['LOG'][1]['alpha'] == 0.0 and g['LOG'][2]['alpha'] == 1.0
S3 = pd.read_csv(f'{work}/hsd/summary.csv', index_col=0)
for k in (g['G0'], g['G1']):
    assert S3.loc[k, 'authors R@1'] >= S3.loc[k, 'official R@1'], S3  # fewer distractors can only help
P = g['PAIR']
assert (P.ref.str.startswith('stage 1: fake')).sum() == 2 and (P.loc[P.ref.str.startswith('stage 1: fake'), 'R@1 ref'] == 50).all(), P
g = run(None)
assert g['DONE'] and g['WF'] and len(g['LOG']) == 0
assert pd.read_csv(f'{work}/hsd/summary.csv', index_col=0).equals(S3), 'evaluation-only run differs'
print(S3.round(2).to_string())
print('dry run OK: time guard stops twice, resumes inside stage 1->2 and stage 2, evaluates; evaluation-only run identical')
