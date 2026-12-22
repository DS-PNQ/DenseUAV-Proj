# Dry run of tang1_val_denseuav.ipynb on a fake DenseUAV. 30 training places in four campuses of 10, 5, 10 and 5 places
# (20 m grid inside a campus, campuses 500 m apart), 4 test places with queries, gallery = test + training places.
# Images are cut from one smooth random world (1 m/px). The repo is copied from D:\densev4\DenseUAV_repo; timm never
# downloads weights (a sitecustomize forces pretrained=False, also inside train.py's subprocess), so every model has
# random weights and the run checks the code, not the method. A random-weight "vitb_global" is attached as the full-train
# checkpoint. Usage: dry_run_tang1.py <notebook> <workdir>   (needs timm and thop on PYTHONPATH, a CUDA GPU)
# Also runs wplus_campus_denseuav.ipynb (same training data and commands): there it checks the four folds and that the
# notebook gives, on one fold, exactly what the original wplus_denseuav.ipynb gives when that fold is its test set.
# And wplus_variants_denseuav.ipynb: four random-weight fold checkpoints are attached (no training), the campus notebook
# runs first, and the variants notebook must give its stage 1, hybrid and vote rows back query by query.
# And onew_diff_denseuav.ipynb: same checkpoints, the variants notebook runs first and provides the vote rows.
import json, math, os, shutil, sys
import numpy as np
import cv2
import pandas as pd

nb_path, work = sys.argv[1], os.path.abspath(sys.argv[2])
root = os.path.join(work, 'fake_denseuav')
LON0, LAT0, MPP, N = 120.0, 30.0, 1.0, 1400  # world origin, metres per pixel, pixels
rng = np.random.default_rng(0)
CAMPUS = [((200, 200), 10), ((700, 200), 5), ((200, 700), 10), ((700, 700), 5)]  # (corner east, south in m), places
cell = {}
for (e0, s0), n in CAMPUS:
    for i in range(n):
        cell[f'{len(cell):06d}'] = (e0 + 20 * (i % 5), s0 + 20 * (i // 5))
train_ids = list(cell)
test_ids = []
for i in range(4):
    test_ids.append(f'{len(cell):06d}')
    cell[test_ids[-1]] = (1100 + 20 * i, 1100)
lonlat = lambda e, s: (LON0 + e / (111320 * math.cos(math.radians(LAT0))), LAT0 - s / 110540)

if not os.path.exists(root):
    world = np.zeros((N, N, 3), np.float32)
    for k, a in ((4, 1.0), (16, 0.6), (64, 0.3)):
        world += a * cv2.resize(rng.normal(0, 1, (N // k, N // k, 3)).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
    world = np.clip(127 + 40 * world, 0, 255).astype(np.uint8)
    cut = lambda c, w, h: cv2.getRectSubPix(world, (round(w / MPP), round(h / MPP)), (cell[c][0] / MPP, cell[c][1] / MPP))
    gps = []
    for c in train_ids + test_ids:
        drone_dir = f'{root}/train/drone/{c}' if c in train_ids else f'{root}/test/query_drone/{c}'
        os.makedirs(drone_dir)
        for h in (80, 90, 100):
            cv2.imwrite(f'{drone_dir}/H{h}.JPG', cv2.resize(cut(c, h, 0.75 * h), (400, 300)), [cv2.IMWRITE_JPEG_QUALITY, 92])
            gps.append(f'{os.path.relpath(drone_dir, root).replace(os.sep, "/")}/H{h}.JPG')
        for split in (['train/satellite'] if c in train_ids else []) + ['test/gallery_satellite']:
            os.makedirs(f'{root}/{split}/{c}')
            for h, side in ((80, 82.5), (90, 99.0), (100, 115.5)):
                tile = cv2.resize(cut(c, side, side), (256, 256))
                cv2.imwrite(f'{root}/{split}/{c}/H{h}.tif', tile)
                cv2.imwrite(f'{root}/{split}/{c}/H{h}_old.tif', np.clip(tile.astype(int) + 12, 0, 255).astype(np.uint8))
                gps += [f'{split}/{c}/H{h}.tif', f'{split}/{c}/H{h}_old.tif']
    open(f'{root}/Dense_GPS_ALL.txt', 'w').write(''.join(
        f'{p} E{lonlat(*cell[p.split("/")[-2]])[0]:.9f} N{lonlat(*cell[p.split("/")[-2]])[1]:.9f} 100.0\n' for p in gps))

# no weight downloads: in this process and in every subprocess that has `hook` on its PYTHONPATH
hook = os.path.join(work, 'hook')
os.makedirs(hook, exist_ok=True)
open(f'{hook}/sitecustomize.py', 'w').write(
    'import timm\n_cm = timm.create_model\n'
    'def _no_download(*a, **k):\n    k["pretrained"] = False\n    return _cm(*a, **k)\n'
    'timm.create_model = _no_download\n')
os.environ['PYTHONPATH'] = os.pathsep.join([hook, os.environ.get('PYTHONPATH', '')])
sys.path[:0] = [hook] + [p for p in os.environ['PYTHONPATH'].split(os.pathsep) if p]
import sitecustomize  # noqa: E402,F401

for d in ('DenseUAV', 'tang1_val', 'wplus_campus', 'wplus_variants', 'onew_diff', 'wplus', 'as_test', 'logs', 'cache', 'attached'):
    shutil.rmtree(os.path.join(work, d), ignore_errors=True)
shutil.copytree(r'D:\densev4\DenseUAV_repo', f'{work}/DenseUAV', ignore=shutil.ignore_patterns('.git', 'checkpoints'))

# the attached full-train checkpoint: random weights, the real name and options of vitb_global
import subprocess  # noqa: E402
os.makedirs(f'{work}/attached/vitb_global')
subprocess.run([sys.executable, '-c', f'''
import sys, os, yaml, torch
from types import SimpleNamespace
sys.path.insert(0, r"{work}/DenseUAV")
for p in ("datasets", "losses", "optimizers", "tool"):
    open(rf"{work}/DenseUAV/{{p}}/__init__.py", "a").close()
s = open(r"{work}/DenseUAV/models/Backbone/cvt.py", encoding="utf-8").read().replace("timm.models.layers", "timm.layers")
open(r"{work}/DenseUAV/models/Backbone/cvt.py", "w", encoding="utf-8").write(s)
from models.taskflow import make_model
opt = dict(name="vitb_global", backbone="ViTB-224", head="SingleBranch", head_pool="global", block=1, num_bottleneck=512,
           nclasses=30, droprate=0.5, h=224, w=224, load_from="no")
yaml.safe_dump(opt, open(r"{work}/attached/vitb_global/opts.yaml", "w"))
torch.save(make_model(SimpleNamespace(**opt)).state_dict(), r"{work}/attached/vitb_global/net_119.pth")
if {any(k in os.path.basename(nb_path) for k in ('variants', 'onew'))}:  # the four fold checkpoints: options of the real runs, classes of the other folds
    opt.update(lr=0.003, batchsize=16, sample_num=1, cls_loss="CELoss", feature_loss="HardMiningTripletLoss", kl_loss="no",
               ra="satellite", re="satellite", cj="no", rr="uav")
    for r, n in (("vitb_global", 25), ("vitb_fold1", 20), ("vitb_fold2", 20), ("vitb_fold3", 25)):
        d = rf"{work}/attached/run/fit_{{r}}"
        os.makedirs(d)
        opt.update(name="fit_" + r, nclasses=n)
        yaml.safe_dump(opt, open(d + "/opts.yaml", "w"))
        torch.save(make_model(SimpleNamespace(**opt)).state_dict(), d + "/net_119.pth")
'''], check=True, env=os.environ)

os.environ.update(WORK=work, INPUT=work, DENSEUAV_ROOT=root, TANG1_WORKERS='0', TANG1_DEADLINE_H='2', MPLBACKEND='Agg')


def execute(path):
    """Run every code cell of a notebook in fresh globals and return them."""
    nb = json.load(open(path, encoding='utf-8'))
    g = {'display': lambda x: print(x.to_string() if hasattr(x, 'to_string') else x), '__name__': '__main__'}
    for i, c in enumerate(c for c in nb['cells'] if c['cell_type'] == 'code'):
        print(f'---- {os.path.basename(path)} code cell {i}', flush=True)
        exec(compile(''.join(c['source']), f'cell{i}', 'exec'), g)
    return g


if 'onew' in os.path.basename(nb_path):
    a = execute(os.path.join(os.path.dirname(os.path.abspath(nb_path)), 'wplus_variants_denseuav.ipynb'))
    g = execute(nb_path)
    for name, u, v in (('stage 1', a['p1'], g['p1']), ('one W', a['p_single'], g['p_single']), ('hybrid', a['p_hybrid'], g['p_hybrid']),
                       ('votes', a['P_SUM']['votes, diff, mutual'], g['ROWS'][g['CHOSEN']][0])):
        assert (u == v).all(), name
    for p in g['P_ONE'].values():
        assert (np.linalg.norm(g['pos'][p] - g['pos'][g['p1']], axis=1) <= 50 + 1e-6).all(), 'the chosen place must be a candidate'
    assert len(pd.read_csv(f'{work}/onew_diff/tests.csv')) == 8 and len(pd.read_csv(f'{work}/onew_diff/gain_split.csv')) == 3
    print('dry run OK: stage 1, hybrid and votes of the voting run reproduced query by query')
    sys.exit()

if 'variants' in os.path.basename(nb_path):
    a = execute(os.path.join(os.path.dirname(os.path.abspath(nb_path)), 'wplus_campus_denseuav.ipynb'))
    g = execute(nb_path)
    for name, u, v in (('stage 1', a['p1'], g['p1']), ('one W', a['p_single'], g['p_single']), ('hybrid', a['p_hybrid'], g['p_hybrid'])):
        assert (u == v).all(), name
    assert np.allclose(a['VOTE'], g['ALONE']['votes'], atol=1e-3) and min(g['AGREE'].values()) == 100
    PQ = pd.read_csv(f'{work}/wplus_variants/per_query.csv')
    true = PQ[['true east (m)', 'true south (m)']].to_numpy()
    for c, r in g['SUM_ROW'].items():
        kept, kept_true, all_true = g['N_VOTE'][c].T
        assert (kept_true <= np.minimum(kept, all_true)).all() and (kept > 0).all()
        assert ('mutual' in c) == bool((kept < kept.max()).any()), 'only the mutual check may drop votes'
        e = np.linalg.norm(PQ[[f'{r}: east (m)', f'{r}: south (m)']].to_numpy() - true, axis=1)
        assert np.allclose(e, PQ[f'{r}: err (m)'], atol=1e-3), r
        cand = np.linalg.norm(g['pos'][g['P_SUM'][c]] - g['pos'][g['p1']], axis=1)
        assert (cand <= 50 + 1e-6).all(), 'the chosen place must be a candidate'
    assert len(pd.read_csv(f'{work}/wplus_variants/tests.csv')) == 10 and g['CHOSEN'] in g['SUM_ROW'].values()
    print('dry run OK: four configurations, first run reproduced query by query')
    sys.exit()

g = execute(nb_path)

if 'campus' in os.path.basename(nb_path):
    out = f'{work}/wplus_campus'
    split, PQ = pd.read_csv(f'{out}/split.csv'), pd.read_csv(f'{out}/per_query.csv')
    assert split.fold.value_counts().sort_index().tolist() == [5, 10, 10, 5] and split.groupby('campus').fold.nunique().eq(1).all()
    assert len(PQ) == 90 and len(pd.read_csv(f'{out}/by_campus.csv')) == 4 and not os.path.exists(f'{work}/cache')
    for k, r in enumerate(g['RUNS']):  # a model never saw its own fold: one class per place of the other folds
        sd = __import__('torch').load(g['ckpt'](r), map_location='cpu')
        assert any(v.shape[0] == 30 - [5, 10, 10, 5][k] for n, v in sd.items() if 'classifier' in n and n.endswith('bias')), r
    e = np.linalg.norm(PQ[['vote + dense east (m)', 'vote + dense south (m)']].to_numpy()
                       - PQ[['true east (m)', 'true south (m)']].to_numpy(), axis=1)
    assert np.allclose(e, PQ['F1 W+: vote + dense: err (m)'], atol=1e-6)
    # fold 1 as the test set of the unchanged W+ notebook, with the same checkpoint
    K, alt = 1, f'{work}/as_test'
    rows = np.flatnonzero(g['FOLD'][g['q_lab']] == K)
    for c in sorted({g['q_cls'][i] for i in rows}):
        shutil.copytree(f'{root}/train/drone/{c}', f'{alt}/data/test/query_drone/{c}')
    shutil.copytree(f'{root}/train/satellite', f'{alt}/data/test/gallery_satellite')
    shutil.copy(f'{root}/Dense_GPS_ALL.txt', f'{alt}/data')
    shutil.copytree(os.path.dirname(g['ckpt'](list(g['RUNS'])[K])), f'{alt}/input/ckpt')
    os.environ.update(DENSEUAV_ROOT=f'{alt}/data', INPUT=f'{alt}/input')
    h = execute(os.path.join(os.path.dirname(os.path.abspath(nb_path)), 'wplus_denseuav.ipynb'))
    R = h['RES'][g['K_CAM']]
    for name, a, b in (('stage 1', g['p1'][rows], h['p1']), ('one W', g['p_single'][rows], h['p_single']),
                       ('hybrid', g['p_hybrid'][rows], h['p_hybrid']), ('dense', g['p_dense'][rows], R['dense'].argmax(1)),
                       ('stage 1 + dense', g['p_s1dense'][rows], h['top'](h['Z1'] + h['zc'](R['dense'])))):
        assert (a == b).all(), name
    for name, a, b in (('vote', g['VOTE'], R['vote']), ('vote + dense', g['VOTE_DENSE'], R['vote_dense']), ('support', g['SUPPORT'], R['support'])):
        print(f'{name}: largest difference from wplus_denseuav.ipynb {np.abs(a[rows] - b).max():.2e}')
        assert np.allclose(a[rows], b, atol=1e-3), name
    print('dry run OK: four folds, frozen W+ identical to wplus_denseuav.ipynb on fold', K)
    sys.exit()

out = f'{work}/tang1_val'
split = pd.read_csv(f'{out}/split.csv', dtype={'place': str})
val = set(split.place[split.role == 'val'])
campus_of = {c: next(j for j, ((e0, s0), n) in enumerate(CAMPUS) if e0 <= cell[c][0] < e0 + 100 and s0 <= cell[c][1] < s0 + 100)
             for c in train_ids}
assert len({campus_of[c] for c in val}) == 1 and len(val) == 5, 'validation must be one whole 5-place campus'
assert (split.role == 'buffer').sum() == 0 and (split.role == 'fit').sum() == 25
V, T = pd.read_csv(f'{out}/val.csv', index_col=0), pd.read_csv(f'{out}/test.csv', index_col=0)
assert list(V.index) == ['vitb_global', 'global_lr01', 'lpn', 'global'] and V.shape[1] == 4
assert 'full: vitb_global' in T.index and T['chosen on validation'].sum() == 1
h = np.load(f'{out}/hits.npz')
assert len(h['val_lab']) == 15 and len(h['test_lab']) == 12
assert g['CHOSEN'] == min(V.index, key=lambda r: (-V.loc[r, 'D4 + DBA years'], r == 'vitb_global'))  # tie: ViT-S wins
for r in g['RUNS']:  # the fit checkpoints never saw a validation place: 25 classes in the classifier
    sd = __import__('torch').load(g['ckpt'](r), map_location='cpu')
    assert any(v.shape[0] == 25 for k, v in sd.items() if 'classifier' in k and k.endswith('bias')), r
print('dry run OK: chosen', g['CHOSEN'])
