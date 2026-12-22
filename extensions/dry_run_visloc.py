# Dry run of wplus_visloc.ipynb on a fake UAV-VisLoc: two flights over a synthetic world, maps as lat/lon GeoTIFFs with
# the real anisotropic pixels (0.26 m east, 0.30 m north; flight 02 split into two files like 09), drone images rendered
# at a known pose with K_CAM = K_TRUE (not the nominal K0) and image-up bearing = Phi1, flat terrain GROUND m above sea.
# The ViT becomes a fixed random patch projection and the terrain service the flat ground. Checks that the label-free
# K_CAM, the positions and the heading convention come back. Usage: dry_run_visloc.py notebook.ipynb workdir
import json, math, os, re, sys
import numpy as np
import cv2
from PIL import Image, TiffImagePlugin, TiffTags

nb_path, work = sys.argv[1], sys.argv[2]
MIRROR = 'mirror' in os.path.basename(nb_path)
if MIRROR:  # its own copy of the data: photos 4..8 of flight 02 show the place logged 2 rows further down
    work = os.path.join(work, 'mirror')
root = os.path.join(work, 'fake_visloc')
K_TRUE, GROUND, AGL, WM, N = 0.79, 40.0, 300.0, 0.5, 4000  # camera constant on the notebook's grid, terrain, height, world m/px, px
LAT_TOP, LON_LEFT, EARTH_R, GX, GY = 30.02, 119.98, 6378137.0, 0.26, 0.30
KY = math.radians(1) * EARTH_R
KX = KY * math.cos(math.radians(LAT_TOP - N * WM / 2 / KY))  # equirectangular about the world centre (= both flights' centre)
rng = np.random.default_rng(0)


def save_geotiff(a, path, lon, lat):
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info.tagtype[33550] = info.tagtype[33922] = TiffTags.DOUBLE
    info[33550] = (GX / KX, GY / KY, 0.0)             # ModelPixelScale
    info[33922] = (0.0, 0.0, 0.0, lon, lat, 0.0)      # ModelTiepoint
    Image.fromarray(a).save(path, tiffinfo=info)


def render(world, e, s, beta, w, h, gsd):
    """w x h image at gsd m/px whose pixel offset o from its centre sees world point (e, s) + Rot_beta o (east, south)."""
    A = np.array([[math.cos(beta), -math.sin(beta)], [math.sin(beta), math.cos(beta)]]) * gsd / WM
    b = np.array([e, s]) / WM - 0.5 - A @ np.array([(w - 1) / 2, (h - 1) / 2])
    return cv2.warpAffine(world, np.c_[A, b], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


if not os.path.exists(root):
    world = np.zeros((N, N, 3), np.float32)
    for s, a in ((16, 1.0), (48, 0.6), (128, 0.3)):  # smooth multi-scale colour texture, features 8 to 64 m
        world += a * cv2.resize(rng.normal(0, 1, (N // s, N // s, 3)).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
    world = np.clip(127 + 40 * world, 0, 255).astype(np.uint8)
    raw = cv2.resize(world, (round(N * WM / GX), round(N * WM / GY)), interpolation=cv2.INTER_LINEAR)  # the lat/lon raster
    track = np.arange(500.0, 1501.0, 75.0)
    for fl, pts, size, parts in (('01', [(e, 1000.0) for e in track], (600, 400), 1),
                                 ('02', [(1000.0, s) for s in track[::-1]], (450, 300), 2)):
        os.makedirs(f'{root}/{fl}/drone')
        cut = raw.shape[1] // 2 if parts == 2 else raw.shape[1]
        save_geotiff(raw[:, :cut], f'{root}/{fl}/satellite{fl}{"_01-01" if parts == 2 else ""}.tif', LON_LEFT, LAT_TOP)
        if parts == 2:
            save_geotiff(raw[:, cut:], f'{root}/{fl}/satellite{fl}_01-02.tif', LON_LEFT + cut * GX / KX, LAT_TOP)
        rows = []
        for k, (e, s) in enumerate(pts):
            agl, beta = AGL * rng.uniform(0.93, 1.07), rng.uniform(-math.pi, math.pi)
            name = f'{fl}_{k + 1:04d}.JPG'
            Image.fromarray(render(world, e, s, beta, *size, K_TRUE * agl / min(size))).save(f'{root}/{fl}/drone/{name}', quality=92)
            rows.append(f'{k + 1},{name},2020-01-01T00:00:{k:02d},{LAT_TOP - s / KY:.9f},{LON_LEFT + e / KX:.9f},'
                        f'{GROUND + agl:.2f},{rng.normal(0, 2):.4f},{rng.normal(0, 2):.4f},{math.degrees(beta):.4f},'
                        f'{math.degrees(beta) + 3:.4f}')
        open(f'{root}/{fl}/{fl}.csv', 'w').write('num,filename,date,lat,lon,height,Omega,Kappa,Phi1,Phi2\n' + '\n'.join(rows) + '\n')
    open(f'{root}/satellite_ coordinates_range.csv', 'w').write('mapname,LT_lat_map,LT_lon_map,RB_lat_map,RB_lon_map,region\n')

    if MIRROR:
        im = {n: open(f'{root}/02/drone/02_{n:04d}.JPG', 'rb').read() for n in range(4, 11)}
        for n in range(4, 9):
            open(f'{root}/02/drone/02_{n:04d}.JPG', 'wb').write(im[n + 2])

nb = json.load(open(nb_path, encoding='utf-8'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
STUB_VIT = '''
D_FAKE = 64
_P = torch.randn(3 * 16 * 16, D_FAKE, generator=torch.Generator().manual_seed(1))


def tokens(x):
    """fake ViT: a fixed random projection of every 16 x 16 patch (row-major token order, like timm)."""
    p = F.unfold(x.float() / 255, 16, stride=16).transpose(1, 2)  # (bs, 196, 768)
    return (p @ _P.to(x.device)).half()
'''
assert sum('CKPT = sorted(glob' in s for s in code) <= 1 and sum('elevation-tiles-prod' in s for s in code) == 1  # no ViT-B: gate_dino_visloc
code = [STUB_VIT if 'CKPT = sorted(glob' in s else
        f'dem = lambda lat, lon: np.full(len(np.asarray(lat)), {GROUND})\n' if 'elevation-tiles-prod' in s else s for s in code]
STUB_DINO = '''
_P2 = torch.randn(3 * 16 * 16, D_FAKE, generator=torch.Generator().manual_seed(2))


def tokens_dino(x):
    """second fake density: another fixed random patch projection"""
    return (F.unfold(x.float() / 255, 16, stride=16).transpose(1, 2) @ _P2.to(x.device)).half()


TOKENS = {'ViT-B DenseUAV': tokens, 'DINOv2-B/14 reg': tokens_dino}
'''
# dino_visloc.ipynb: stub DINOv2, and the fixed K_CAM of the real flights becomes the fake camera's
code = [STUB_VIT if 'tokens = tokens_dino' in s else  # gate_dino_visloc.ipynb: DINOv2 is the only density
        STUB_DINO if 'timm.create_model(DINO' in s else
        re.sub(r"K_RUN = \{[^}]*\}", f"K_RUN = {{'01': {K_TRUE}, '02': {K_TRUE}}}", s) for s in code]
if MIRROR:  # the fake flights are 1 km long: a wrong disc 2 V away is all they hold
    code = [s.replace("SHIFTED = {'06': (99, 184, 6)}", "SHIFTED = {'02': (4, 8, 2)}").replace('FAR_V = 3.0 ', 'FAR_V = 2.0 ')
            for s in code]
    assert sum("'02': (4, 8, 2)" in s for s in code) == sum('FAR_V = 2.0 ' in s for s in code) == 1
os.environ.update(WORK=work, INPUT=work, MPLBACKEND='Agg')
g = {'display': print, '__name__': '__main__'}
for i, s in enumerate(code):
    print(f'===== code cell {i}', flush=True)
    exec(compile(s, f'cell{i}', 'exec'), g)

R = g['R']
assert (R.K_CAM == K_TRUE).all(), R.groupby('flight').K_CAM.first()
if MIRROR:  # both flights localise (the repaired photos too), the mirror gate accepts right answers only, no wrong-disc hit
    assert (R.groupby('flight')['err vote'].apply(lambda e: (e <= 25).mean()) >= 0.9).all() and R['shifted'].sum() == 5
    assert (R.loc[R['shifted'], 'err vote'] <= 25).all() and R.has_far.any() and (R.loc[R.has_far, 'err far'] > 100).all()
    assert np.allclose(np.hypot(R['e photo'] - R.e, R['s photo'] - R.s), R['err vote'])
    N = g['SUM'].loc[('normal: true place in the disc', 'mirror')]
    assert N['wrong among accepted %'] == 0 and N['right ones kept %'] >= 80, N
    # exchanging every photo with its mirror image must exchange the winners and keep the threshold rule label-free
    acc = g['mirror_gate'](R['n1 mirror'].to_numpy(), R['n1 photo'].to_numpy())[0]
    assert not (acc & (R['n1 photo'] > R['n1 mirror']).to_numpy()).any()
    print(f'dry run OK: K_CAM {K_TRUE}; vote median error {R["err vote"].median():.1f} m')
    sys.exit()
for k in ('vote_dense', 'dense'):
    if f'err {k}' in R:  # gate_visloc.ipynb has no `dense`
        assert (R.groupby('flight')[f'err {k}'].apply(lambda e: (e <= 25).mean()) >= 0.9).all(), k
if 'HD' in g:  # wplus_visloc.ipynb: the heading table
    HD = g['HD']
    assert (HD['psi - Phi1 mean'].abs() < 10).all() and (HD['psi - Phi1 circ std'] < 10).all(), HD
    print(f'heading - Phi1 {HD["psi - Phi1 mean"].round(1).to_dict()} deg')
if 'CERT' in g:  # gate_visloc.ipynb: every fake frame is textured, W+ beats the 0.2 V prior, the proposition holds
    C, GT = g['CERT']['d_0 25 m'], g['GATES']
    assert (g['CERT'].loc['of which wrong by more than d_0 (proposition says 0)'] == 0).all(), g['CERT']
    assert GT.loc['always W+', 'right choice %'] >= 90 and GT.loc['oracle (labels; upper bound)', 'right choice %'] == 100, GT
    print(f"gate: margin > own eps on {C['margin > own eps']} of {C['answered frames']} frames, certificate gate open on "
          f"{C['certificate gate open (eps_max)']}")
if 'e_dense' in R:  # gate notebooks: the saved positions give the errors back
    A = R[R.answered]
    top = np.array([json.loads(h)[0][:2] for h in A.hyps])
    assert np.allclose(np.hypot(A.e_dense - A.e, A.s_dense - A.s), A['err vote_dense'], atol=0.01)
    assert np.allclose(np.hypot(*(top - A[['e', 's']].to_numpy()).T), A['err vote'], atol=0.01)
if 'TESTS' in g:  # gate_dino_visloc.ipynb: with the gate notebook's dry run in the same workdir the stubs are equal
    T = g['TESTS']
    print(T.round(3).to_string())
    if g['VIT_RUN']:
        row = T.loc['DINOv2 vs ViT-B, vote + dense <= 25 m, every frame']
        assert row.lost == row.gained == 0 and row.new == row.ref, row
if 'PAIR' in g:  # dino_visloc.ipynb: both densities on the same frames
    assert R.groupby('density').size().nunique() == 1 and len(g['PAIR']) == 4, g['PAIR']
    print(g['SUM'].loc[['<= 25 m %', 'median err (m)', 'median eps', 'median Delta_hat 25 m']].round(3).to_string())
print(f'dry run OK: K_CAM {K_TRUE} found on both flights; vote + dense median error {R["err vote_dense"].median():.1f} m')
