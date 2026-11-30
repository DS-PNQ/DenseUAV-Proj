# Dry run of wplus_visloc.ipynb on a fake UAV-VisLoc: two flights over a synthetic world, maps as lat/lon GeoTIFFs with
# the real anisotropic pixels (0.26 m east, 0.30 m north; flight 02 split into two files like 09), drone images rendered
# at a known pose with K_CAM = K_TRUE (not the nominal K0) and image-up bearing = Phi1, flat terrain GROUND m above sea.
# The ViT becomes a fixed random patch projection and the terrain service the flat ground. Checks that the label-free
# K_CAM, the positions and the heading convention come back. Usage: dry_run_visloc.py notebook.ipynb workdir
import json, math, os, sys
import numpy as np
import cv2
from PIL import Image, TiffImagePlugin, TiffTags

nb_path, work = sys.argv[1], sys.argv[2]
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
assert sum('CKPT = sorted(glob' in s for s in code) == 1 and sum('elevation-tiles-prod' in s for s in code) == 1
code = [STUB_VIT if 'CKPT = sorted(glob' in s else
        f'dem = lambda lat, lon: np.full(len(np.asarray(lat)), {GROUND})\n' if 'elevation-tiles-prod' in s else s for s in code]
os.environ.update(WORK=work, INPUT=work, MPLBACKEND='Agg')
g = {'display': print, '__name__': '__main__'}
for i, s in enumerate(code):
    print(f'===== code cell {i}', flush=True)
    exec(compile(s, f'cell{i}', 'exec'), g)

R, HD = g['R'], g['HD']
assert (R.K_CAM == K_TRUE).all(), R.groupby('flight').K_CAM.first()
for k in ('vote_dense', 'dense'):
    assert (R.groupby('flight')[f'err {k}'].apply(lambda e: (e <= 25).mean()) >= 0.9).all(), k
assert (HD['psi - Phi1 mean'].abs() < 10).all() and (HD['psi - Phi1 circ std'] < 10).all(), HD
print(f'dry run OK: K_CAM {K_TRUE} found on both flights; vote + dense median error {R["err vote_dense"].median():.1f} m; '
      f'heading - Phi1 {HD["psi - Phi1 mean"].round(1).to_dict()} deg')
