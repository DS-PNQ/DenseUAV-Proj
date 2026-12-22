# Builds wplus_denseuav.ipynb (Feature 1 W+ on DenseUAV), f1_paper_denseuav.ipynb (Feature 1 as in the paper), both on
# ViT-B patch tokens, mask_wplus_denseuav.ipynb (Feature 1 and W+ on building masks of the Inria network, as on
# AIRS / Inria) and wplus_visloc.ipynb (Feature 1 and W+ on the real UAV flights of UAV-VisLoc, ViT-B tokens), its
# known-heading variant wplus_visloc_known.ipynb and gate_visloc.ipynb (a label-free gate: W+ or the prior position) from
# shared cells, and hsd_denseuav.ipynb (training notebook: Li et al. 2026, Hierarchical Spatial Discrimination, on
# DenseUAV). Usage: build_notebooks.py [out_dir]
import json, os, sys

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else r'D:\theproject1'

# ------------------------------------------------------------------ shared cells
SETUP = r'''
import copy, glob, math, os, re, subprocess, sys, time
from multiprocessing.pool import ThreadPool
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import binomtest

INPUT = os.environ.get('INPUT', '/kaggle/input')
WORK = os.environ.get('WORK', '/kaggle/working')
OUT = f'{WORK}/@OUT@'
os.makedirs(OUT, exist_ok=True)
DEVS = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]  # Kaggle T4 x2: cuda:0, cuda:1
assert DEVS, 'no GPU: set Accelerator to GPU T4 x2'
DEV = DEVS[0]  # matching; feature extraction uses every GPU
print(len(DEVS), 'GPU |', os.cpu_count(), 'vCPUs | torch', torch.__version__)


@torch.no_grad()
def run(fn, X, bs, dev=None):
    """fn over X on one device in batches of exactly bs (the last one padded), results on the CPU."""
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        n = len(x)
        if n < bs:
            x = torch.cat([x, x[:1].expand(bs - n, *x.shape[1:])])
        out.append(fn(x.to(dev or DEV)).cpu()[:n])
    return torch.cat(out)


def run2(fn, X, bs):
    """run() with X split over all GPUs, one thread per GPU; fn picks its model from x.device."""
    parts = [i for i in np.array_split(np.arange(len(X)), len(DEVS)) if len(i)]
    with ThreadPool(len(parts)) as pool:
        return torch.cat(pool.starmap(lambda d, i: run(fn, X[i[0]:i[-1] + 1], bs, d), zip(DEVS, parts)))
'''

COMMON_MD = r'''
Mọi toạ độ ở dạng (cột, hàng) của ảnh, trục $y$ hướng xuống. Trên mặt đất dùng (Đông, Nam) tính bằng mét, nên một ô vệ tinh hướng Bắc có trục trùng với trục của nó. Góc tăng từ trục cột sang trục hàng.

- `disc_kernels`: $K[i,kj,p]=\int_{U_{kj}(c_i)\cap p} f\,dm\,/\!\int_{U_{kj}(c_i)} f\,dm$ trên đĩa bán kính $R$ (đơn vị token) quanh tâm $c_i$, tổng Riemann $16\times16$ điểm mỗi token. Đây là công thức (3.3) với $V=\Omega$ ($O=\emptyset$) và trung bình ô (Định nghĩa 5.2), như densev4.
- `describe`: $w_{kj}$ = trung bình token trên ô, chuẩn hoá $L^2$ từng ô; tức vector $W$ với mật độ là trường token.
- `rot_match`: độ giống $=\max_s$ cosine trung bình giữa $W_q$ và $W_r$ dịch vòng $s$ quạt. Ảnh quay $s$ quạt thì vector dịch vòng $s$ (`ringKey_le_dRot`, `dRot_shift_self` trong `Feature1Plus.lean`). Với một phép dịch duy nhất ($s=0$) thì quạt cố định theo bản đồ, như bài báo giả thiết đã biết hướng.
- `synthetic_world`, `synthetic_queries`: thế giới tổng hợp cho ô tự kiểm. Thế giới là một trường ngẫu nhiên trơn 32 kênh (1 m mỗi pixel). Các "ô" nằm trên lưới 20 m như DenseUAV, mỗi ô là $14\times14$ token hướng Bắc phủ 82,5 m (H80). Ảnh drone đặt tại một ô, phủ 80 m (`K_CAM` = 1), quay một góc ngẫu nhiên.
'''

COMMON = r'''
G = 14                        # ViT-B/16 token grid at 224 px
R_TOK, N_R, N_T = 3.0, 2, 16  # local disc radius (satellite tokens), rings, sectors (22.5 degree heading steps)
DTH = 2 * math.pi / N_T
_c = torch.arange(G, dtype=torch.float32) + 0.5
CT = torch.stack(torch.meshgrid(_c, _c, indexing='xy'), -1).reshape(-1, 2).to(DEV)  # token p = row * G + col -> (col, row)


def rot(v, psi):
    """Rot_psi on (col, row) offsets v (..., 2): the angle grows from the col axis towards the row axis."""
    cs, sn = torch.cos(psi), torch.sin(psi)
    return torch.stack([cs * v[..., 0] - sn * v[..., 1], sn * v[..., 0] + cs * v[..., 1]], -1)


def lattice(R):
    """Token centres (col, row) whose disc of radius R (tokens) lies inside the grid, nearest the grid centre first."""
    cc = CT[((CT >= R - 1e-6) & (CT <= G - R + 1e-6)).all(1)]
    assert len(cc), f'no token centre fits a disc of radius {R:.2f}'
    return cc[(cc - G / 2).norm(dim=1).argsort(stable=True)]


def disc_kernels(centres, R, n_r=N_R, n_t=N_T, weight='uniform', ss=16):
    """(n, n_r * n_t, G * G): K[i, kj, p] = int_{U_kj(c_i) and token p} f dm / int_{U_kj(c_i)} f dm on the disc of radius R
    (tokens) around c_i = (col, row), token p covering [col, col + 1) x [row, row + 1); ring k, sector j of the angle
    atan2(row, col), sector boundaries half a sector off the axes. f = 1 (the paper's W(1)) or f_decay = 1 - r / R.
    Riemann sum on ss x ss sub-samples per token."""
    t = (torch.arange(G * ss, dtype=torch.float64) + 0.5) / ss
    y, x = torch.meshgrid(t, t, indexing='ij')
    i = torch.arange(G * ss) // ss
    pix = (i[:, None] * G + i[None, :]).flatten()
    out = []
    for cx, cy in centres.tolist():
        r = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2) / R
        f = torch.where(r < 1, 1 - r if weight == 'decay' else torch.ones_like(r), torch.zeros_like(r)).flatten()
        ring = (r * n_r).long().clamp(max=n_r - 1).flatten()
        ang = (torch.atan2(y - cy, x - cx) + math.pi / n_t) % (2 * math.pi)
        sec = (ang / (2 * math.pi) * n_t).long().clamp(max=n_t - 1).flatten()
        A = torch.zeros(n_r * n_t, G * G, dtype=torch.float64)
        A.index_put_((ring * n_t + sec, pix), f, accumulate=True)
        assert (A.sum(1) > 0).all(), f'empty ring-sector cell: radius {R:.2f} is too small for {n_r} x {n_t}'
        out.append(A / A.sum(1, keepdim=True))
    return torch.stack(out).float().to(DEV)


def query_kernels(R):
    """Drone kernels and their centres for a disc of R drone tokens."""
    lq = lattice(R)
    return disc_kernels(lq, R), lq


LR = lattice(R_TOK)          # satellite tile centres (64 for R = 3)
KR = disc_kernels(LR, R_TOK)


def describe(T, K):
    """tokens T (b, G*G, d), kernels K (n, cells, G*G) -> (b, n, cells, d): cell averages of the token field, each
    L2-normalised (the vector-valued W of densev4's stage 2)."""
    return F.normalize(torch.einsum('bpd,ncp->bncd', T.float(), K), dim=-1)


def rot_match(dq, dr, n_s=N_T):
    """dq (m, cells, d), dr (V, cells, d) -> (similarity, shift), both (m, V): the max over cyclic sector shifts s < n_s of
    the mean cosine between dq and dr rolled by s sectors. A view turned by s sectors rolls its vector by s; n_s = 1 keeps
    the sectors in the map frame (heading assumed known, as in the paper)."""
    q, r = dq.flatten(1).half(), dr.unflatten(1, (N_R, N_T)).half()
    return torch.stack([q @ r.roll(s, 2).flatten(1).T for s in range(n_s)]).float().div(N_R * N_T).max(0)


def synthetic_world(seed=0):
    """Self-check scaffold: a smooth random 32-channel field (1 m per pixel, axes east and south), 7 x 7 places 20 m apart
    with north-up 14 x 14 token tiles of 82.5 m (H80), and view(C, psi, sp): the tokens of a view centred at C turned by
    psi, sp metres per token (token offset o sees the point C + Rot_psi o)."""
    g = torch.Generator().manual_seed(seed)
    world = F.avg_pool2d(torch.randn(1, 32, 400, 400, generator=g), 15, 1, 7).to(DEV)
    grid = torch.arange(140.0, 261.0, 20.0)
    ppos = torch.cartesian_prod(grid, grid).to(DEV)

    def view(C, psi, sp):
        u = (C + rot((CT - G / 2) * sp, torch.tensor(psi, device=DEV))) / world.shape[-1] * 2 - 1
        return F.grid_sample(world, u[None, :, None], align_corners=False)[0, :, :, 0].T

    sp_g = 82.5 / G
    return ppos, torch.stack([view(p, 0.0, sp_g) for p in ppos]), view, sp_g


def synthetic_queries(ppos, n, seed=0):
    """n draws of (true place, heading, candidates <= 50 m) at places with neighbours on every side."""
    inner = np.flatnonzero(((ppos - 200).abs() <= 40).all(1).cpu().numpy())
    rng = np.random.default_rng(seed)
    for _ in range(n):
        i, psi = int(rng.choice(inner)), float(rng.uniform(0, 2 * np.pi))
        yield i, psi, torch.nonzero((ppos - ppos[i]).norm(dim=1) <= 50)[:, 0]
'''

DATA_MD = r'''
## 2. Dữ liệu

Giống `baseline09` và `hybrid_denseuav_feature1.ipynb`: 777 ô có query $\times$ 3 độ cao (2331 ảnh drone), gallery 3033 ô $\times$ 6 ảnh vệ tinh (3 tỉ lệ $\times$ 2 năm). Tầng 1 dùng cả ảnh ép về $224\times224$ như `test.py`; token của ảnh drone lấy trên hình vuông giữa ảnh để giữ đúng hình học.

- Vị trí của ô: GPS trong `Dense_GPS_ALL.txt`, đổi sang mét (Đông, Nam). Ô vệ tinh được cắt quanh GPS của drone trên ảnh lớn hướng Bắc (`tool/dataset_preprocess/1-generateSatelliteByUav.py`), cạnh 640/768/896 px zoom 20 cho H80/H90/H100, tức khoảng 82,5/99/115,5 m.
- Một token vệ tinh ở độ cao $h$ rộng (cạnh ô)/14 m; một token drone rộng `K_CAM`$\cdot h/14$ m.
- Hai năm của cùng một ô và cùng tỉ lệ (`H80.tif`, `H80_old.tif`) đứng cạnh nhau khi sắp xếp tên file: tầng 1 gộp đặc trưng của chúng (DBA), Feature 1 lấy trung bình token của chúng.
'''

DATA = r'''
_gps = sorted(glob.glob(f'{INPUT}/**/Dense_GPS_ALL.txt', recursive=True))
assert os.environ.get('DENSEUAV_ROOT') or _gps, \
    f'DenseUAV not found under {INPUT}: attach the dataset netvoych1k/denseuav (Add Input). Attached: {os.listdir(INPUT)}'
ROOT = os.environ.get('DENSEUAV_ROOT') or os.path.dirname(_gps[0])
EARTH_R = 6378137.0  # same radius as evaluateDistance.latlog2meter
NG = 6               # satellite images per place; place scores reshape (query, place, NG)
HEIGHTS = (80, 90, 100)


def load_gps(root):
    """class folder name -> (lon, lat), parsed the same way as evaluateDistance.py."""
    gps = {}
    for line in open(f'{root}/Dense_GPS_ALL.txt'):
        p = line.split(' ')
        gps[p[0].split('/')[-2]] = (float(p[1].split('E')[-1]), float(p[2].split('N')[-1]))
    return gps


def index(view):
    """Sorted image paths of a split/view and their class folder names (sorted = grouped by class)."""
    paths = sorted(glob.glob(f'{ROOT}/{view}/*/*'))
    return paths, [os.path.basename(os.path.dirname(p)) for p in paths]


q_paths, q_cls = index('test/query_drone')
g_paths, g_cls = index('test/gallery_satellite')
names = sorted(set(g_cls))
place = {n: i for i, n in enumerate(names)}
q_lab, g_lab = np.array([place[c] for c in q_cls]), np.array([place[c] for c in g_cls])
assert (np.bincount(g_lab) == NG).all() and (np.diff(g_lab) >= 0).all()
if 'DENSEUAV_ROOT' not in os.environ:  # counts from the repo README
    assert (len(q_paths), len(g_paths), len(names)) == (2331, 18198, 3033)
Q = len(q_lab)
gps = load_gps(ROOT)
lon0, lat0 = np.mean(list(gps.values()), 0)
ll = np.array([gps[n] for n in names])  # (lon, lat), for SDM
xy = np.radians(ll - [lon0, lat0]) * [np.cos(np.radians(lat0)), 1] * EARTH_R  # metres (east, north), equirectangular
pos = np.c_[xy[:, 0], -xy[:, 1]]  # (east, south): the (col, row) axes of a north-up tile
height = lambda p: int(re.search(r'H(\d+)', os.path.basename(p)).group(1))
q_h, g_h = np.array([height(p) for p in q_paths]), np.array([height(p) for p in g_paths])
q_hi = np.searchsorted(HEIGHTS, q_h)
Z20 = 156543.03392 * np.cos(np.radians(lat0)) / 2 ** 20  # Google zoom-20 metres per pixel at the data's latitude
SAT_SIDE = {h: px * Z20 for h, px in zip(HEIGHTS, (640, 768, 896))}  # tile side (m)
key = g_lab * len(HEIGHTS) + np.searchsorted(HEIGHTS, g_h)  # (place, height): the two years of one tile share a key
assert (key[0::2] == key[1::2]).all(), 'expected H*.tif and H*_old.tif next to each other in sorted order'


def load(p, size=224):
    """Centre square (side = short side) resized to size x size, uint8 HWC."""
    im = Image.open(p)
    im.draft('RGB', (size, size))  # JPEG: decode at the smallest scale that still covers size
    im = im.convert('RGB')
    s = min(im.size)
    l, t = (im.width - s) / 2, (im.height - s) / 2
    return np.asarray(im.resize((size, size), Image.BICUBIC, box=(l, t, l + s, t + s)))


def load_full(p):
    """test.py: Resize((224, 224)) of the whole image (the 4:3 drone image is squashed, not cropped)."""
    im = Image.open(p)
    im.draft('RGB', (224, 224))
    return np.asarray(im.convert('RGB').resize((224, 224), Image.BICUBIC))


def load_all(paths, fn):
    with ThreadPool(os.cpu_count()) as pool:  # PIL releases the GIL while decoding
        return torch.from_numpy(np.stack(pool.map(fn, paths))).permute(0, 3, 1, 2)


t = time.time()
XQ, XQC, XG = load_all(q_paths, load_full), load_all(q_paths, load), load_all(g_paths, load_full)
print(f'{Q} queries, {len(g_paths)} satellite images, {len(names)} places, decoded in {time.time() - t:.0f} s; '
      f'tile sides {[round(v, 1) for v in SAT_SIDE.values()]} m')
'''

STAGE1_MD = r'''
## 3. Tầng 1 và hai mốc của densev4

Chép nguyên từ `baseline09` (đã chạy trên Kaggle, `baseline09onkag.ipynb`):
- **Tầng 1.** Đặc trưng head Global, TTA D4 cho cả hai view, gộp hai năm của một ô (DBA); điểm của ô = max theo 6 ảnh. Dòng `flip` là giao thức gốc của `test.py`. Mốc: flip $88{,}37$, D4 + DBA $90{,}26$, 17,9 ứng viên mỗi query, oracle $97{,}21$.
- **Ứng viên:** mọi ô cách top-1 của tầng 1 không quá 50 m.
- **Một $W$ ở tâm ảnh, đĩa nội tiếp** (tầng 2 của densev4). Patch token, đĩa nội tiếp lưới $14\times14$, $4\times8$ ô, $f_{\rm decay}$, dò hướng bằng dịch vòng; điểm của ô = max theo 6 ảnh. `s2 only` dùng nó một mình; `hybrid` = $z(s_1)+z(s_W)$ trên tập ứng viên, cấu hình cố định của densev4 (mốc $94{,}12$).
- Sau đó: token của hai năm cùng một ô được lấy trung bình, làm "bản đồ" cho Feature 1.
'''

VIT = r'''
CKPT = sorted(glob.glob(f'{INPUT}/**/net_119.pth', recursive=True))
assert len(CKPT) == 1 and os.path.exists(f'{os.path.dirname(CKPT[0])}/opts.yaml'), \
    f'attach exactly one ViT-B Global checkpoint (mutilationnqk/vitb-global: net_119.pth + opts.yaml); found {CKPT}'
REPO = f'{WORK}/DenseUAV'
if not os.path.exists(REPO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/Dmmm1997/DenseUAV.git', REPO], check=True)
    subprocess.run(['git', '-C', REPO, 'checkout', '-q', 'b8de187'], check=True)
    cvt = f'{REPO}/models/Backbone/cvt.py'
    s = open(cvt).read()  # read first: open(cvt, 'w') truncates the file before its argument is evaluated
    open(cvt, 'w').write(s.replace('timm.models.layers', 'timm.layers'))  # timm 1.x
try:
    import einops, timm
except ImportError:  # --no-deps: keep Kaggle's torch
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'timm', 'einops'], check=True)
    __import__('importlib').invalidate_caches()  # make the fresh install importable in this process
import yaml
sys.path.insert(0, REPO)
from models.taskflow import make_model

vit = make_model(SimpleNamespace(**yaml.safe_load(open(f'{os.path.dirname(CKPT[0])}/opts.yaml'))))
vit.load_state_dict(torch.load(CKPT[0], map_location='cpu'))
VITS = {d: copy.deepcopy(vit).to(d).eval() for d in DEVS}
IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
norm = lambda f: F.normalize(F.normalize(f, dim=1).flatten(1), dim=1)  # per part as test.py, then the whole vector


def d4_features(x):
    """(bs, 3, 224, 224) uint8 -> (bs, 2, d): features summed over [identity, flip] (test.py) and over all 8 D4 views."""
    d = x.device
    x = (x.float() / 255 - IN_MEAN.to(d)) / IN_STD.to(d)
    acc, out = 0, []
    for j, (k, fl) in enumerate([(k, fl) for k in range(4) for fl in (False, True)]):
        with torch.autocast('cuda', torch.float16):
            acc = acc + VITS[d](torch.rot90(x.flip(3) if fl else x, k, (2, 3)), None)[0][1].float()
        if j in (1, 7):
            out.append(norm(acc))
    return torch.stack(out, 1)


def tokens(x):
    """(bs, 3, 224, 224) uint8 -> backbone patch tokens (class token dropped), fp16."""
    d = x.device
    with torch.autocast('cuda', torch.float16):
        return VITS[d].backbone((x.float() / 255 - IN_MEAN.to(d)) / IN_STD.to(d))[:, 1:].half()
'''

STAGE1 = VIT + r'''

t = time.time()
fq, fg = run2(d4_features, XQ, 64).numpy(), run2(d4_features, XG, 64).numpy()
dba = np.zeros((key.max() + 1, fg.shape[2]), np.float32)
np.add.at(dba, key, fg[:, 1])
dba /= np.linalg.norm(dba, axis=1, keepdims=True)
S_flip = (fq[:, 0] @ fg[:, 0].T).reshape(Q, -1, NG).max(2)  # test.py protocol, sanity check only
S1 = (fq[:, 1] @ dba[key].T).reshape(Q, -1, NG).max(2)      # D4 on both views + the two years of a tile (DBA)
p1 = S1.argmax(1)
RADIUS_M = 50.0
cand = np.linalg.norm(xy[None] - xy[p1][:, None], axis=2) <= RADIUS_M  # (query, place): candidates of stage 2
print(f'ViT-B R@1: flip {100 * (S_flip.argmax(1) == q_lab).mean():.2f} (baseline09: 88.37), D4 + DBA '
      f'{100 * (p1 == q_lab).mean():.2f} (90.26); {cand.sum(1).mean():.1f} candidates per query (17.9), oracle '
      f'{100 * cand[np.arange(Q), q_lab].mean():.2f} (97.21); {time.time() - t:.0f} s', flush=True)
del fq, fg, XQ

gi = np.flatnonzero(cand.any(0)[g_lab])  # every image of every place that is a candidate of some query
Tq = run2(tokens, XQC, 64)               # (query, G*G, d): drone centre squares
Tg = run2(tokens, XG[torch.from_numpy(gi)], 64)
del XQC, XG

# one W at the image centre (densev4 stage 2): 4 x 8, f_decay, disc inscribed in the token grid, sector-shift heading
K48 = disc_kernels(torch.tensor([[G / 2, G / 2]]), G / 2, 4, 8, 'decay')[0].view(4, 8, -1)
dq, dg = (torch.cat([F.normalize(torch.einsum('bpc,rsp->brsc', T[i:i + 256].to(DEV).float(), K48), dim=-1).half()
                     for i in range(0, len(T), 256)]) for T in (Tq, Tg))
best = None
for t in range(8):
    g = dg.roll(t, 2).flatten(1)
    s = torch.cat([(q @ g.T).float() for q in dq.flatten(1).split(256)]) / 32
    best = s if best is None else torch.maximum(best, s)
S_W = np.full((Q, len(g_lab)), -np.inf, np.float32)
S_W[:, gi] = best.cpu().numpy()
S_W = S_W.reshape(Q, -1, NG).max(2)
del dq, dg, best, g, s
torch.cuda.empty_cache()

CI = np.argsort(~cand, 1, kind='stable')[:, :cand.sum(1).max()]  # (query, slot): candidate places first
PAD = np.where(np.take_along_axis(cand, CI, 1), 0, -np.inf).astype(np.float32)


def zc(Sc):
    """Place scores on the candidate slots, z-scored per query over its candidates, 0 on the padding."""
    s = np.where(PAD == 0, np.take_along_axis(Sc, CI, 1).astype(np.float64), np.nan)
    return np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9)).astype(np.float32)


top = lambda score: CI[np.arange(Q), (score + PAD).argmax(-1)]  # (query, slot) scores -> chosen place
Z1 = zc(S1)
assert (top(Z1) == p1).all()  # lambda = 0 is stage 1
p_single, p_hybrid = top(zc(S_W)), top(Z1 + zc(S_W))
print(f'one W at the image centre (s2 only) {100 * (p_single == q_lab).mean():.2f}, densev4 hybrid fixed '
      f'{100 * (p_hybrid == q_lab).mean():.2f} (94.12)')

# the map of Feature 1: the two years of every candidate tile, tokens averaged
k2 = key[gi]
assert (k2[0::2] == k2[1::2]).all()
TM = Tg[0::2] / 2 + Tg[1::2] / 2  # (place-height, G*G, d) fp16
row_of = np.full(key.max() + 1, -1)
row_of[k2[0::2]] = np.arange(len(TM))
del Tg
print(f'{len(TM)} year-averaged tiles of {len(np.unique(g_lab[gi]))} candidate places')
'''

LOOP_HEAD = r'''
K_CAMS = (0.9, 1.0, 1.1, 1.2)  # drone ground short side / flight height: unpublished, chosen below without labels
QK = {(h, k): query_kernels(R_TOK * SAT_SIDE[h] / (k * h)) for h in HEIGHTS for k in K_CAMS}
POS = torch.from_numpy(pos).float().to(DEV)
'''

HELPERS = r'''
def nearest(C):
    """Place whose GPS is nearest each estimated position (Q, 2) metres."""
    return torch.cdist(torch.from_numpy(C).float(), torch.from_numpy(pos).float()).argmin(1).numpy()


def mcnemar(new, ref):
    """Exact McNemar: (lost, gained, two-sided p) of per-query top-1 hits new against ref."""
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    return b, c, binomtest(c, b + c).pvalue if b + c else 1.0


place_err = lambda pred, P: (pred, np.linalg.norm(P - pos[q_lab], axis=1))  # (chosen place, position error in metres)


def metrics(pred, err, refs):
    """R@1, position-error rates, SDM@1, and exact McNemar of R@1 against every (name, hits) in refs."""
    hit = pred == q_lab
    out = {'R@1': 100 * hit.mean(), 'err <= 5 m': 100 * (err <= 5).mean(), 'err <= 10 m': 100 * (err <= 10).mean(),
           'MA@20': 100 * (err <= 20).mean(), 'median err (m)': np.median(err),
           'SDM@1': 100 * np.where(pred >= 0, np.exp(-5e3 * np.linalg.norm(ll[pred] - ll[q_lab], axis=1)), 0).mean()}  # -1: no answer
    for name, ref in refs:
        out.update(zip((f'lost vs {name}', f'gained vs {name}', f'p vs {name}'), mcnemar(hit, ref)))
    return out


ANCHORS = {'stage 1: ViT-B D4 + DBA': place_err(p1, pos[p1]),
           'one W at the image centre (s2 only)': place_err(p_single, pos[p_single]),
           'hybrid: stage 1 + one W, fixed (densev4)': place_err(p_hybrid, pos[p_hybrid])}
REFS = [('stage 1', p1 == q_lab), ('hybrid', p_hybrid == q_lab)]
pd.set_option('display.width', 250)
'''

WPLUS_CORE = COMMON + r'''


VOTE_K, VOTE_RHO, N_TOP = 3, 1.0, 5  # votes per drone centre, cluster radius (satellite tokens), clusters checked densely
PSI_DENSE = 32                       # headings tried by `dense`
INNER = (CT - G / 2).norm(dim=1) <= G / 2  # tokens of the inscribed disc: what every heading of the view still sees
STEP = torch.cartesian_prod(*[torch.tensor([-0.5, 0.0, 0.5])] * 2).to(DEV)  # dense refinement offsets (satellite tokens)
DPSI = torch.tensor([-0.5, 0.0, 0.5], device=DEV) * DTH                      # and heading offsets


def vote_pose(oq, P, d, s, K=VOTE_K, rho=8.0, n_top=N_TOP):
    """vote_pose of airs_wplus.ipynb in ground metres. Drone centre i, at offset oq_i (m, 2) metres from the image centre,
    votes with its K nearest tile centres P_j (V, 2) metres (descriptor distances d (m, V), best sector shifts s (m, V))
    for the pose: heading psi = -s_ij * DTH, position C = P_j - Rot_psi oq_i. Score of a vote = number of votes within
    rho metres and 1.5 sectors of it; ties go to the smaller distance. Up to n_top clusters, best first: (C, psi, score)."""
    dk, idx = d.topk(min(K, d.shape[1]), 1, largest=False)
    psi = -s.gather(1, idx).float() * DTH
    C = (P[idx] - rot(oq[:, None], psi)).reshape(-1, 2)
    psi, dk = psi.reshape(-1), dk.reshape(-1)
    near = torch.cdist(C, C) <= rho
    near &= ((psi[:, None] - psi[None] + math.pi) % (2 * math.pi) - math.pi).abs() <= 1.5 * DTH
    score = near.sum(1) - 0.5 * dk / dk.max().clamp_min(1e-9)
    out, alive = [], torch.ones_like(near[0])
    while alive.any() and len(out) < n_top:
        w = torch.where(alive, score, score.new_tensor(-1.0)).argmax()
        mem = near[w]
        out.append((C[mem].mean(0), math.atan2(float(torch.sin(psi[mem]).mean()), float(torch.cos(psi[mem]).mean())),
                    float(score[w])))
        alive &= ~mem
    return out


def dense_scores(D, od, tiles, ppos, C, psi, sp_g, chunk=128):
    """Dense check: mean cosine between the drone tokens D (m, d), at ground offsets od (m, 2) metres from the image
    centre, and the satellite tokens they fall on from each pose (C (P, 2) metres, psi (P,)), read bilinearly in the
    candidate tile nearest C (tiles (n, d, G, G) north-up, centres ppos (n, 2), sp_g metres per token). Tokens that fall
    outside that tile are left out; a pose that keeps less than half of them scores -1."""
    # simplification: one tile per pose, the view's rim past that tile is dropped; mosaic all candidate tiles if that matters
    out = []
    for a in range(0, len(C), chunk):
        c, p = C[a:a + chunk], psi[a:a + chunk]
        t = torch.cdist(c, ppos).argmin(1)
        uv = (c[:, None] + rot(od[None], p[:, None]) - ppos[t][:, None]) / sp_g + G / 2  # (P, m, 2) tile (col, row)
        ok = ((uv > 0.5) & (uv < G - 0.5)).all(-1)
        f = F.grid_sample(tiles[t], (uv * 2 / G - 1)[:, :, None], align_corners=False)[..., 0]  # (P, d, m)
        s = (torch.einsum('pdm,md->pm', F.normalize(f, dim=1), D) * ok).sum(1) / ok.sum(1).clamp_min(1)
        out.append(torch.where(ok.float().mean(1) >= 0.5, s, torch.full_like(s, -1.0)))
    return torch.cat(out)


@torch.no_grad()
def localize_one(tq, maps, ppos, sp_q, sp_g, kq, lq):
    """W+ for one drone image: tq (G*G, d) tokens of its centre square (sp_q metres per token); maps (n, G*G, d) tokens
    of the candidate tiles at its height (north-up, centred at ppos (n, 2) metres east-south, sp_g metres per token);
    kq, lq the drone kernels and their centres. Returns the positions of `vote` and `vote_dense`, the heading and support
    of the winning vote cluster, the number of voting centres and the `dense` score of every candidate."""
    dr = describe(maps, KR).flatten(0, 1)                    # (n * 64, cells, d)
    P = (ppos[:, None] + (LR - G / 2) * sp_g).flatten(0, 1)  # their ground positions
    sim, s = rot_match(describe(tq[None], kq)[0], dr)
    hyps = vote_pose((lq - G / 2) * sp_q, P, 1 - sim, s, rho=VOTE_RHO * sp_g)
    D, od = F.normalize(tq[INNER].float(), dim=1), (CT[INNER] - G / 2) * sp_q
    tiles = F.normalize(maps.float(), dim=2).transpose(1, 2).reshape(len(maps), -1, G, G)
    Ch = torch.stack([h[0] for h in hyps])
    ph = torch.tensor([h[1] for h in hyps], device=Ch.device)
    Cp = (Ch[:, None, None] + STEP[None, :, None] * sp_g).expand(-1, -1, len(DPSI), -1).reshape(-1, 2)
    pp = (ph[:, None, None] + DPSI).expand(-1, len(STEP), -1).reshape(-1)
    sc = dense_scores(D, od, tiles, ppos, Cp, pp, sp_g)
    psis = torch.arange(PSI_DENSE, device=Ch.device) * 2 * math.pi / PSI_DENSE
    sd = dense_scores(D, od, tiles, ppos, ppos.repeat_interleave(PSI_DENSE, 0), psis.repeat(len(ppos)), sp_g)
    return dict(vote=Ch[0], vote_dense=Cp[sc.argmax()], psi=hyps[0][1], support=hyps[0][2], m=len(lq),
                dense=sd.view(-1, PSI_DENSE).amax(1))


def selfcheck_wplus(n=24):
    ppos, maps, view, sp_g = synthetic_world()
    sp_q = 80 / G  # H80, K_CAM = 1
    kq, lq = query_kernels(R_TOK * sp_g / sp_q)
    hit, err, dpsi = dict(vote=0, vote_dense=0, dense=0), [], []
    for i, psi, cand in synthetic_queries(ppos, n):
        r = localize_one(view(ppos[i], psi, sp_q), maps[cand], ppos[cand], sp_q, sp_g, kq, lq)
        for k in ('vote', 'vote_dense'):
            hit[k] += int((ppos - r[k]).norm(dim=1).argmin()) == i
        hit['dense'] += int(cand[r['dense'].argmax()]) == i
        err.append(float((r['vote_dense'] - ppos[i]).norm()))
        dpsi.append(abs((r['psi'] - psi + math.pi) % (2 * math.pi) - math.pi))
    print(f'selfcheck_wplus: places found {hit} of {n}; vote + dense median error {np.median(err):.2f} m; heading of the '
          f'winning cluster off by {np.degrees(np.median(dpsi)):.1f} deg median, {np.degrees(max(dpsi)):.1f} deg max; '
          f'{len(lq)} drone centres vote')
    assert min(hit.values()) >= 0.9 * n, hit
    assert max(dpsi) <= DTH, 'the winning heading is more than one sector off: check the sign of psi in vote_pose'


selfcheck_wplus()
'''

# ------------------------------------------------------------------ W+ notebook
WPLUS = [
('markdown', r'''
# $W^+$ của Feature 1 trên DenseUAV: bỏ phiếu tư thế, kiểm chứng dày, dò hướng bay (Kaggle GPU T4 ×2)

**Feature 1** (`D:\feature1`: `airs_wplus.ipynb`, `inria_wplus.ipynb`, `airs_vote.ipynb`) cho thấy chỗ yếu của bài báo là dùng **một** đỉnh. Với đa giác do mạng tách, một đỉnh chỉ định vị đúng (sai số ≤ 5 m) $74{,}2\%$ truy vấn trên AIRS và $38{,}9\%$ trên Inria. Giữ nguyên $W$ làm đặc trưng cục bộ nhưng cho **mọi đỉnh trong ảnh bỏ phiếu** cho tư thế rồi **kiểm chứng dày** các cụm thắng thì lên $99{,}1\%$ và $97{,}5\%$; bỏ phiếu một mình đã cho $98{,}8\%$. Khi không biết hướng bay, dò bằng phép dịch vòng quạt và gom phiếu theo cả vị trí lẫn hướng: $3{,}4\% \to 93{,}8\%$ (AIRS).

**DenseUAV** (`D:\densev4`) đang dừng ở bước tương ứng với "một đỉnh": tầng 2 tốt nhất (`baseline09`) tính **một** $W$ ở tâm ảnh drone trên patch token ViT-B rồi so với $W$ ở tâm từng ô vệ tinh ứng viên: R@1 $90{,}26 \to 93{,}95$ (2-fold), cố định `4 x 8 shift`, $\lambda=1$: $94{,}12$. Notebook này thay bước đó bằng đúng công thức $W^+$.

**So với Feature 1 không nâng cấp.** Notebook `f1_paper_denseuav.ipynb` (cùng thư mục) chạy Feature 1 đúng như bài báo (một tâm, một phép khớp) với cùng $W$ cục bộ, cùng ứng viên, cùng lưới `K_CAM`, và lưu kết quả từng query cho mọi `K_CAM`. Chạy nó trước rồi gắn output của nó vào notebook này: Mục 5 sẽ thêm hai dòng `F1 paper` và so cặp từng query (McNemar, cột `vs F1 paper`) ở đúng `K_CAM` mà notebook này chọn, như bảng `single` / `vote` / `vote+dense` của `airs_wplus.ipynb`.

| Feature 1 ($W^+$ trên AIRS, Inria) | Ở đây (DenseUAV) |
|---|---|
| bản đồ = đa giác nhà, toạ độ mét | bản đồ = các ô vệ tinh ứng viên (hướng Bắc, tâm tại GPS của ô); mỗi token biết toạ độ mét của nó |
| mật độ hình dạng = mặt nạ nhà $\chi_\Omega$ | patch token ViT-B của DenseUAV (đã train để hai view khớp nhau; mặt nạ zero-shot đã thất bại ở `baseline08v4`) |
| đỉnh $q_i$ của ảnh UAV, đỉnh $v_j$ của bản đồ | tâm token của ảnh drone, tâm token của ô vệ tinh (đĩa nằm trọn trong ảnh) |
| $W(1)$, $R=13{,}55$ m, $3\times24$ ô | $W(1)$, $R=3$ token vệ tinh (18 đến 25 m), $2\times16$ ô, cosine trung bình theo ô |
| phiếu $C=v_j-\mathrm{Rot}_\psi(q_i-c)$, $K=3$, $\rho=3$ m | như vậy; $K=3$, $\rho$ = 1 token vệ tinh (6 đến 8 m), $\psi=-s\cdot22{,}5^\circ$ với $s$ là phép dịch quạt tốt nhất |
| kiểm chứng dày: $m(P\triangle G_t)$ cho 5 cụm đầu, tinh chỉnh $\pm8$ px | cosine token trung bình giữa ảnh drone và ô vệ tinh nhìn từ tư thế, 5 cụm đầu, tinh chỉnh $\pm\tfrac12$ token và $\pm\tfrac12$ quạt |
| `dense`: hiệu đối xứng tại mọi vị trí trong vùng tìm | mọi ô ứng viên $\times$ 32 hướng |
| vùng tìm: đĩa 150 m quanh vị trí ước lượng lệch 30 m | các ô cách top-1 của tầng 1 không quá 50 m (không cần GPS) |
| thành công: sai số vị trí ≤ 5 m | R@1 (ô gần vị trí ước lượng nhất là ô đúng) và sai số vị trí (m) |

**Tỉ lệ ảnh drone / ảnh vệ tinh.** Hằng số camera `K_CAM` (cạnh ngắn trên mặt đất / độ cao bay) không được công bố. Notebook quét `K_CAM` $\in\{0{,}9;\,1{,}0;\,1{,}1;\,1{,}2\}$ và chọn **không dùng nhãn**: giá trị có số phiếu trung bình của cụm thắng lớn nhất.

**Mốc trong cùng lần chạy:** tầng 1 (phải ra khoảng $90{,}26$) và hybrid cố định của densev4 (khoảng $94{,}12$). Mọi dòng được so cặp với hai mốc này bằng McNemar chính xác. Không tham số nào được chọn bằng nhãn test.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`, Input: dataset `netvoych1k/denseuav`, model `mutilationnqk/vitb-global` (`net_119.pth` cùng thư mục với `opts.yaml`), và (nên có) output của `f1_paper_denseuav.ipynb`. *Save & Run All*. Không train. Thời gian ước chừng 40 đến 60 phút, phần lớn là giải mã ảnh trên 4 vCPU; chưa đo.

Mục 1 (tự kiểm trên thế giới tổng hợp) không cần dữ liệu.

**Output** `/kaggle/working/wplus/`: `summary.csv`, `by_k_cam.csv`, `by_height.csv`, `per_query.csv`.
'''),
('code', SETUP.replace('@OUT@', 'wplus')),
('markdown', r'''
## 1. Các khối của $W^+$ và tự kiểm trên thế giới tổng hợp
''' + COMMON_MD + r'''- `vote_pose`: chép từ `airs_wplus.ipynb`, chỉ đổi đơn vị sang mét. Mỗi tâm token $q_i$ của ảnh drone lấy $K$ tâm token vệ tinh giống nhất; mỗi cặp cho một phiếu $(C,\psi)$ với $\psi=-s\,\Delta\theta$ và $C=P_j-\mathrm{Rot}_\psi(q_i-c)$. Điểm của phiếu = số phiếu cách nó không quá $\rho$ và lệch hướng không quá $1{,}5$ quạt (định lý `vote_mode_near_truth`).
- `dense_scores`: kiểm chứng dày. Mỗi token trong đĩa nội tiếp của ảnh drone, nhìn từ tư thế $(C,\psi)$, rơi vào một điểm của ô vệ tinh ứng viên gần $C$ nhất; điểm = cosine trung bình với token vệ tinh nội suy song tuyến tại đó. Ở Feature 1 điểm này là $m(P\triangle G_t)$; với mật độ là token thì khoảng cách tự nhiên là cosine.
- `localize_one`: ba phương pháp cho một ảnh: `vote` (tâm cụm thắng), `vote + dense` (5 cụm đầu, mỗi cụm thử $3\times3$ vị trí cách $\tfrac12$ token và 3 hướng cách $\tfrac12$ quạt, lấy điểm dày cao nhất), `dense` (mọi ô ứng viên tại đúng tâm của nó $\times$ 32 hướng).

**Tự kiểm.** Ba phương pháp phải tìm đúng ô, và hướng của cụm thắng phải lệch không quá một quạt. Kiểm tra hướng là chỗ bắt được sai dấu của phép quay: vị trí vẫn có thể đúng nhờ các tâm gần giữa ảnh, nhưng hướng thì không.
'''),
('code', WPLUS_CORE),
('markdown', DATA_MD),
('code', DATA),
('markdown', STAGE1_MD),
('code', STAGE1),
('markdown', r'''
## 4. $W^+$ trên DenseUAV

Với mỗi query: bản đồ = các ô ứng viên **ở cùng độ cao** với ảnh drone (token trung bình hai năm). `localize_one` cho `vote`, `vote + dense`, `dense`; ô dự đoán của hai phương pháp đầu là ô có GPS gần vị trí ước lượng nhất (trong cả 3033 ô).

**`K_CAM`.** Bán kính đĩa của ảnh drone tính theo token là $R\cdot$(token vệ tinh)/(token drone), và phiếu dùng độ lệch tính bằng mét, nên tỉ lệ sai làm phiếu của các tâm khác nhau toả ra thay vì chụm lại. Vì vậy số phiếu của cụm thắng là thước đo không cần nhãn: lấy `K_CAM` có trung bình đó lớn nhất. Các giá trị khác vẫn được báo ở `by_k_cam.csv` để thấy độ nhạy.
'''),
('code', LOOP_HEAD + r'''
RES = {k: dict(vote=np.zeros((Q, 2)), vote_dense=np.zeros((Q, 2)), psi=np.zeros(Q), support=np.zeros(Q),
               m=np.zeros(Q, int), dense=np.full((Q, len(names)), -np.inf, np.float32)) for k in K_CAMS}
t = time.time()
for i in range(Q):
    pl, h = np.flatnonzero(cand[i]), int(q_h[i])
    maps, tq = TM[row_of[pl * len(HEIGHTS) + q_hi[i]]].to(DEV), Tq[i].to(DEV)
    for k in K_CAMS:
        r, R = localize_one(tq, maps, POS[pl], k * h / G, SAT_SIDE[h] / G, *QK[h, k]), RES[k]
        for f in ('vote', 'vote_dense'):
            R[f][i] = r[f].cpu().numpy()
        R['psi'][i], R['support'][i], R['m'][i] = r['psi'], r['support'], r['m']
        R['dense'][i, pl] = r['dense'].cpu().numpy()
    if i % 500 == 0 or i == Q - 1:
        print(f'{i + 1}/{Q} queries, {time.time() - t:.0f} s', flush=True)

support = pd.Series({k: RES[k]['support'].mean() for k in K_CAMS}, name='mean support of the winning cluster')
K_STAR = support.idxmax()
print(support.round(2).to_dict(), '-> K_CAM =', K_STAR, '(chosen without labels)')
'''),
('markdown', r'''
## 5. Kết quả

- `summary`: mỗi dòng một phương pháp trên cùng 2331 query. `R@1` = ô được chọn là ô đúng. `err` = khoảng cách từ vị trí ước lượng đến GPS của ô đúng: với các dòng chọn ô thì đó là khoảng cách giữa hai ô (0 nếu đúng); với các dòng trả về vị trí (`vote`, `vote + dense`, `F1 paper`) thì là vị trí liên tục, nên `err <= 5 m` đo đúng tiêu chí của Feature 1. `MA@20`, `SDM@1` như DenseUAV. `lost / gained / p`: McNemar chính xác của R@1 so với tầng 1, so với hybrid của densev4, và (nếu đã gắn output của `f1_paper_denseuav.ipynb`) so với `F1 paper: one centre, heading searched` ở cùng `K_CAM`; cột `vs vote + dense` so mọi dòng với `F1 W+: vote + dense` ở `K_CAM` đã chọn (ở dòng `dense`: bỏ phiếu có thêm gì cho kiểm chứng dày không). Hai dòng `F1 paper` lấy từ output đó; trước khi so, ô này kiểm tra tầng 1 của hai lần chạy trùng nhau.
- `by_k_cam`: các dòng $W^+$ với từng `K_CAM` (dòng được báo là `K_CAM` chọn ở trên, không phải dòng tốt nhất của bảng này).
- `by_height`: R@1 theo độ cao bay.
'''),
('code', HELPERS + r'''

def wplus_rows(R):
    """method -> (chosen place, position error in metres) for the W+ rows of one K_CAM."""
    pd_, pf = R['dense'].argmax(1), top(Z1 + zc(R['dense']))
    return {'F1 W+: vote': place_err(nearest(R['vote']), R['vote']),
            'F1 W+: vote + dense': place_err(nearest(R['vote_dense']), R['vote_dense']),
            'F1 W+: dense': place_err(pd_, pos[pd_]), 'F1 W+: stage 1 + dense, lambda 1': place_err(pf, pos[pf])}


# Feature 1 without the upgrade: the output of f1_paper_denseuav.ipynb, paired query by query at this run's K_CAM
PAPER_ROWS, PAPER_CSV = {}, sorted(glob.glob(f'{INPUT}/**/f1_paper/per_query.csv', recursive=True))
if PAPER_CSV:
    pq = pd.read_csv(PAPER_CSV[0]).set_index('query').loc[[os.path.relpath(p, ROOT) for p in q_paths]]
    same = (pq['stage 1: ViT-B D4 + DBA: place'].to_numpy() == p1).mean()
    print(f'{PAPER_CSV[0]}: its stage 1 agrees with this run on {100 * same:.2f}% of queries (100% expected)')
    for m in ('F1 paper: one centre, north assumed', 'F1 paper: one centre, heading searched'):
        c = f'{m} (K_CAM {K_STAR})'
        PAPER_ROWS[c] = (pq[f'{c}: place'].to_numpy(), pq[f'{c}: err (m)'].to_numpy())
    REFS.append(('F1 paper', PAPER_ROWS[f'F1 paper: one centre, heading searched (K_CAM {K_STAR})'][0] == q_lab))
else:
    print('output of f1_paper_denseuav.ipynb not attached: W+ is compared with stage 1 and the hybrid only')
REFS.append(('vote + dense', wplus_rows(RES[K_STAR])['F1 W+: vote + dense'][0] == q_lab))  # does voting add to `dense`?

ROWS = {**ANCHORS, **PAPER_ROWS, **{f'{m} (K_CAM {K_STAR})': v for m, v in wplus_rows(RES[K_STAR]).items()}}
SUM = pd.DataFrame({k: metrics(*v, REFS) for k, v in ROWS.items()}).T
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(4))

BYK = pd.DataFrame({(k, m): {**metrics(*v, REFS), 'winning support': RES[k]['support'].mean(), 'voting centres': RES[k]['m'].mean()}
                    for k in K_CAMS for m, v in wplus_rows(RES[k]).items()}).T.rename_axis(['K_CAM', 'method'])
BYK.to_csv(f'{OUT}/by_k_cam.csv')
display(BYK[['R@1', 'err <= 5 m', 'err <= 10 m', 'median err (m)', 'winning support', 'voting centres']].round(2))

BYH = pd.DataFrame({k: 100 * pd.Series(v[0] == q_lab).groupby(q_h).mean() for k, v in ROWS.items()}).T.add_prefix('R@1 H')
BYH.to_csv(f'{OUT}/by_height.csv')
display(BYH.round(2))

PQ = pd.DataFrame({'query': [os.path.relpath(p, ROOT) for p in q_paths], 'height': q_h, 'true place': q_lab,
                   'candidates': cand.sum(1), 'support': RES[K_STAR]['support'], 'psi (deg)': np.degrees(RES[K_STAR]['psi']),
                   **{f'{k}: place': v[0] for k, v in ROWS.items()}, **{f'{k}: err (m)': v[1] for k, v in ROWS.items()}})
PQ.to_csv(f'{OUT}/per_query.csv', index=False)
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Đọc kết quả (viết trước khi chạy, chưa có số)

Hai dòng mốc phải khớp lần chạy trước (tầng 1 $90{,}26$, hybrid $94{,}12$; cùng checkpoint nên lệch nhiều hơn vài phần trăm điểm là dấu hiệu sai input). Sau đó đọc theo bảng:

| Kết quả | Kết luận |
|---|---|
| `F1 W+: vote + dense` hơn `F1 paper: one centre, heading searched` với p < 0.05 (cột `vs F1 paper`, cần output của `f1_paper_denseuav.ipynb`) | Phần nâng cấp của Feature 1 có tác dụng trên DenseUAV như trên AIRS ($50{,}9 \to 93{,}8\%$ khi không biết hướng). |
| `F1 W+: vote + dense` hơn `hybrid` với p < 0.05 | Bỏ phiếu chuyển được sang DenseUAV và vượt đóng góp của densev4. Đây là số báo cáo: cấu hình cố định, `K_CAM` chọn không nhãn. |
| `F1 W+: vote` hơn `F1 paper` nhưng không hơn `hybrid` | Bỏ phiếu thắng một đỉnh như Feature 1, nhưng một mình chưa bằng đặc trưng học được: xem dòng `stage 1 + dense`. |
| `F1 W+: vote` không hơn `F1 paper` | $W$ cục bộ trên đĩa 3 token chưa đủ phân biệt: token rộng 6 đến 8 m, thô hơn rất nhiều so với đỉnh nhà ở 0,3 m của AIRS. Thử `R_TOK` = 4, hoặc lưới token mịn hơn. |
| `dense` gần bằng `vote + dense` | Như Feature 1 (98,6 so với 99,1): kiểm chứng dày gánh phần lớn; bỏ phiếu chủ yếu thu hẹp vùng cần kiểm. |
| `stage 1 + dense` hơn `hybrid` | Thay một $W$ ở tâm bằng so khớp dày có dò hướng là đủ, không cần phân hoạch vòng $\times$ quạt ở tầng 2. |
| `err <= 10 m` của dòng $W^+$ cao hơn R@1 của nó | Vị trí liên tục tốt hơn việc chọn ô: lỗi còn lại là chọn nhầm sang ô kề khi vị trí rơi giữa hai ô. |
| `K_CAM` chọn được nằm ở biên lưới | Mở rộng `K_CAMS` rồi chạy lại; số phiếu vẫn là tiêu chí, không chọn theo R@1. |

**Giới hạn.** Một checkpoint (seed 666); ứng viên lấy từ tầng 1 nên mọi dòng chọn ô bị chặn bởi oracle $97{,}21$; lưới token $14\times14$ quyết định độ mịn của vị trí; hướng bay theo bước $22{,}5^\circ$ trước khi tinh chỉnh; chỉ dùng ô vệ tinh cùng độ cao với ảnh drone; kiểm chứng dày đọc một ô vệ tinh cho mỗi tư thế; giả sử ô vệ tinh có tâm đúng tại GPS và hướng Bắc. Chứng chỉ `dense_margin` của Feature 1 chưa được chuyển sang (cần so bản đồ với chính nó tại mọi tư thế sai).
'''),
]

# ------------------------------------------------------------------ paper notebook
PAPER = [
('markdown', r'''
# Feature 1 nguyên bản trên DenseUAV: một tâm, một phép khớp, không nâng cấp (Kaggle GPU T4 ×2)

Notebook này là phần đối chứng của `wplus_denseuav.ipynb`: chạy Feature 1 **đúng như bài báo**, không có phần nâng cấp $W^+$ (không bỏ phiếu, không kiểm chứng dày), trên cùng dữ liệu, cùng ứng viên, cùng $W$ cục bộ và cùng lưới `K_CAM`. Ở Feature 1 (`D:\feature1`), phần đối chứng tương ứng là dòng `single` của `airs_wplus.ipynb`: khi biết hướng bay, một đỉnh định vị đúng (≤ 5 m) $74{,}2\%$ truy vấn trên AIRS và $38{,}9\%$ trên Inria; khi không biết hướng, bài báo nguyên trạng còn $3{,}4\%$, thêm dò hướng bằng dịch quạt được $50{,}9\%$ (AIRS).

| Bài báo (Mục 4.2) | Ở đây (DenseUAV) |
|---|---|
| $x^*$ = đỉnh gần hình chiếu UAV (tâm ảnh) nhất | tâm token của ảnh drone gần tâm ảnh nhất (đĩa nằm trọn trong ảnh) |
| bản đồ: các đỉnh đa giác, mỗi đỉnh một $W$ | mọi tâm token của các ô vệ tinh ứng viên ở cùng độ cao (64 tâm mỗi ô), toạ độ mét từ GPS của ô |
| $\Omega$ = mặt nạ nhà | patch token ViT-B của DenseUAV (như tầng 2 của densev4) |
| $W(1)$, $N_r\times N_\theta$ ô | $W(1)$, $R=3$ token vệ tinh (18 đến 25 m), $2\times16$ ô, cosine trung bình theo ô |
| khớp: đỉnh tham chiếu gần nhất | tâm vệ tinh giống nhất; tư thế suy ra từ đúng một cặp: $C=P_j-\mathrm{Rot}_\psi(q-c)$ |
| hướng bay coi như đã biết (*Limitations*) | `north assumed`: quạt cố định theo bản đồ, $\psi=0$ (bài báo nguyên trạng); `heading searched`: dò hướng bằng dịch quạt, $\psi=-s\cdot22{,}5^\circ$ |
| thành công: sai số vị trí ≤ 5 m | R@1 (ô gần vị trí suy ra nhất là ô đúng) và sai số vị trí (m) |

**`K_CAM`** (cạnh ngắn trên mặt đất / độ cao bay, không được công bố) được quét trong $\{0{,}9;\,1{,}0;\,1{,}1;\,1{,}2\}$. Dòng báo cáo dùng `K_CAM` = 1,0 **chọn trước**, không chọn theo dữ liệu: bài báo chỉ có một cặp khớp nên không có số phiếu để đo tỉ lệ như $W^+$, còn độ giống của cặp khớp tốt nhất thì thiên về đĩa drone lớn (ô lớn trung bình nhiều token hơn nên mượt hơn), đúng như densev4 đã thấy với tiêu chí margin. Kết quả của mọi `K_CAM` đều được lưu vào `per_query.csv`, để `wplus_denseuav.ipynb` so cặp ở đúng `K_CAM` mà nó chọn.

**Mốc trong cùng lần chạy:** tầng 1 (khoảng $90{,}26$), một $W$ ở tâm với đĩa nội tiếp (`s2 only`) và hybrid cố định của densev4 (khoảng $94{,}12$), McNemar chính xác so với tầng 1 và hybrid.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`, Input: dataset `netvoych1k/denseuav` và model `mutilationnqk/vitb-global` (`net_119.pth` cùng thư mục với `opts.yaml`). *Save & Run All*. Không train. Thời gian ước chừng 40 đến 60 phút, phần lớn là giải mã ảnh trên 4 vCPU; chưa đo. Chạy notebook này **trước** `wplus_denseuav.ipynb` và gắn output của nó vào đó.

Mục 1 (tự kiểm trên thế giới tổng hợp) không cần dữ liệu.

**Output** `/kaggle/working/f1_paper/`: `summary.csv`, `by_k_cam.csv`, `by_height.csv`, `per_query.csv` (mọi `K_CAM`; là input của `wplus_denseuav.ipynb`).
'''),
('code', SETUP.replace('@OUT@', 'f1_paper')),
('markdown', r'''
## 1. Feature 1 như bài báo và tự kiểm trên thế giới tổng hợp
''' + COMMON_MD + r'''- `localize_paper`: bài báo cho một ảnh. Tâm token gần tâm ảnh nhất lấy **một** tâm vệ tinh có $W$ giống nhất trong mọi ô ứng viên; tư thế suy ra từ đúng cặp đó. `single` dò hướng bằng dịch quạt; `single_north` giữ quạt theo bản đồ (bài báo nguyên trạng).

**Tự kiểm.** `single` phải tìm đúng ô, và hướng suy ra phải lệch không quá một quạt. Kiểm tra hướng là chỗ bắt được sai dấu của $\psi$: tâm được chọn gần giữa ảnh nên vị trí gần như không đổi khi dấu sai, còn hướng thì đổi. `single_north` chỉ được in ra, không kiểm: nó là mốc, không phải thứ cần đúng.
'''),
('code', COMMON + r'''


@torch.no_grad()
def localize_paper(tq, maps, ppos, sp_q, sp_g, kq, lq):
    """Feature 1 as in the paper for one drone image: the token centre nearest the image centre (lq[0]) takes the single
    tile centre whose W is most similar, and the pose follows from that one match. tq (G*G, d) tokens of the drone centre
    square (sp_q metres per token); maps (n, G*G, d) tokens of the candidate tiles at its height (north-up, centred at
    ppos (n, 2) metres east-south, sp_g metres per token); kq, lq the drone kernels and their centres. Returns the
    positions of `single` (heading searched by sector shift) and `single_north` (sectors in the map frame, the paper as
    is), and the heading and similarity of the `single` match."""
    dr = describe(maps, KR).flatten(0, 1)                    # (n * 64, cells, d)
    P = (ppos[:, None] + (LR - G / 2) * sp_g).flatten(0, 1)  # their ground positions
    dq, o = describe(tq[None], kq[:1])[0], (lq[0] - G / 2) * sp_q
    out = {}
    for name, n_s in (('single', N_T), ('single_north', 1)):
        sim, s = rot_match(dq, dr, n_s)
        j = int(sim[0].argmax())
        psi = -float(s[0, j]) * DTH
        out[name] = P[j] - rot(o, torch.tensor(psi, device=o.device))
        if name == 'single':
            out.update(psi=psi, sim=float(sim[0, j]))
    return out


def selfcheck_paper(n=24):
    ppos, maps, view, sp_g = synthetic_world()
    sp_q = 80 / G  # H80, K_CAM = 1
    kq, lq = query_kernels(R_TOK * sp_g / sp_q)
    hit, dpsi = dict(single=0, single_north=0), []
    for i, psi, cand in synthetic_queries(ppos, n):
        r = localize_paper(view(ppos[i], psi, sp_q), maps[cand], ppos[cand], sp_q, sp_g, kq, lq)
        for k in hit:
            hit[k] += int((ppos - r[k]).norm(dim=1).argmin()) == i
        dpsi.append(abs((r['psi'] - psi + math.pi) % (2 * math.pi) - math.pi))
    print(f'selfcheck_paper: places found {hit} of {n}; heading of the single match off by '
          f'{np.degrees(np.median(dpsi)):.1f} deg median, {np.degrees(max(dpsi)):.1f} deg max')
    assert hit['single'] >= 0.9 * n, hit
    assert max(dpsi) <= DTH, 'the matched heading is more than one sector off: check the sign of psi in localize_paper'


selfcheck_paper()
'''),
('markdown', DATA_MD),
('code', DATA),
('markdown', STAGE1_MD),
('code', STAGE1),
('markdown', r'''
## 4. Feature 1 nguyên bản trên DenseUAV

Với mỗi query: bản đồ = các ô ứng viên **ở cùng độ cao** với ảnh drone (token trung bình hai năm). `localize_paper` cho `single` và `single_north`; ô dự đoán là ô có GPS gần vị trí suy ra nhất (trong cả 3033 ô).

**`K_CAM`.** Bán kính đĩa của ảnh drone tính theo token là $R\cdot$(token vệ tinh)/(token drone), nên mỗi `K_CAM` cho một bộ nhân khác. Dòng báo cáo dùng `K_CAM` = 1,0 chọn trước. Độ giống trung bình của cặp khớp tốt nhất chỉ được in ra để thấy vì sao nó không dùng để chọn được: nó tăng đều khi đĩa drone lớn lên (`K_CAM` nhỏ đi), kể cả trên dữ liệu giả có tỉ lệ đúng là 1,0.
'''),
('code', LOOP_HEAD + r'''
RES = {k: dict(single=np.zeros((Q, 2)), single_north=np.zeros((Q, 2)), psi=np.zeros(Q), sim=np.zeros(Q)) for k in K_CAMS}
t = time.time()
for i in range(Q):
    pl, h = np.flatnonzero(cand[i]), int(q_h[i])
    maps, tq = TM[row_of[pl * len(HEIGHTS) + q_hi[i]]].to(DEV), Tq[i].to(DEV)
    for k in K_CAMS:
        r, R = localize_paper(tq, maps, POS[pl], k * h / G, SAT_SIDE[h] / G, *QK[h, k]), RES[k]
        for f in ('single', 'single_north'):
            R[f][i] = r[f].cpu().numpy()
        R['psi'][i], R['sim'][i] = r['psi'], r['sim']
    if i % 500 == 0 or i == Q - 1:
        print(f'{i + 1}/{Q} queries, {time.time() - t:.0f} s', flush=True)

K_STAR = 1.0  # fixed in advance: one match gives no vote count, and its similarity favours the larger drone disc
similarity = pd.Series({k: RES[k]['sim'].mean() for k in K_CAMS}, name='mean similarity of the best match')
print(similarity.round(4).to_dict(), '(not used to choose: it grows with the drone disc) -> reported at K_CAM =', K_STAR)
'''),
('markdown', r'''
## 5. Kết quả

- `summary`: mỗi dòng một phương pháp trên cùng 2331 query. `R@1` = ô được chọn là ô đúng. `err` = khoảng cách từ vị trí suy ra đến GPS của ô đúng: với các dòng chọn ô (mốc) thì đó là khoảng cách giữa hai ô (0 nếu đúng); với hai dòng `F1 paper` thì là vị trí liên tục, nên `err <= 5 m` đo đúng tiêu chí của Feature 1. `MA@20`, `SDM@1` như DenseUAV. `lost / gained / p`: McNemar chính xác của R@1 so với tầng 1 và so với hybrid của densev4.
- `by_k_cam`: hai dòng `F1 paper` với từng `K_CAM`, để thấy độ nhạy (dòng được báo là `K_CAM` = 1,0 chọn trước, không phải dòng tốt nhất của bảng này).
- `by_height`: R@1 theo độ cao bay.
- `per_query.csv`: mốc và hai dòng `F1 paper` ở **mọi** `K_CAM`, cho `wplus_denseuav.ipynb`.
'''),
('code', HELPERS + r'''

def paper_rows(R):
    """method -> (chosen place, position error in metres) for the two paper rows of one K_CAM."""
    return {'F1 paper: one centre, north assumed': place_err(nearest(R['single_north']), R['single_north']),
            'F1 paper: one centre, heading searched': place_err(nearest(R['single']), R['single'])}


ROWS = {**ANCHORS, **{f'{m} (K_CAM {K_STAR})': v for m, v in paper_rows(RES[K_STAR]).items()}}
SUM = pd.DataFrame({k: metrics(*v, REFS) for k, v in ROWS.items()}).T
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(4))

BYK = pd.DataFrame({(k, m): {**metrics(*v, REFS), 'mean best similarity': RES[k]['sim'].mean()}
                    for k in K_CAMS for m, v in paper_rows(RES[k]).items()}).T.rename_axis(['K_CAM', 'method'])
BYK.to_csv(f'{OUT}/by_k_cam.csv')
display(BYK[['R@1', 'err <= 5 m', 'err <= 10 m', 'median err (m)', 'mean best similarity']].round(3))

BYH = pd.DataFrame({k: 100 * pd.Series(v[0] == q_lab).groupby(q_h).mean() for k, v in ROWS.items()}).T.add_prefix('R@1 H')
BYH.to_csv(f'{OUT}/by_height.csv')
display(BYH.round(2))

ALL = {**ANCHORS, **{f'{m} (K_CAM {k})': v for k in K_CAMS for m, v in paper_rows(RES[k]).items()}}  # every K_CAM
PQ = pd.DataFrame({'query': [os.path.relpath(p, ROOT) for p in q_paths], 'height': q_h, 'true place': q_lab,
                   'candidates': cand.sum(1), 'psi (deg)': np.degrees(RES[K_STAR]['psi']), 'similarity': RES[K_STAR]['sim'],
                   **{f'{k}: place': v[0] for k, v in ALL.items()}, **{f'{k}: err (m)': v[1] for k, v in ALL.items()}})
PQ.to_csv(f'{OUT}/per_query.csv', index=False)
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Đọc kết quả (viết trước khi chạy, chưa có số)

Hai dòng mốc phải khớp lần chạy trước (tầng 1 $90{,}26$, hybrid $94{,}12$; cùng checkpoint nên lệch nhiều hơn vài phần trăm điểm là dấu hiệu sai input). Sau đó đọc theo bảng:

| Kết quả | Kết luận |
|---|---|
| `F1 paper: one centre, north assumed` gần 0 | Như AIRS ($3{,}4\%$) và densev4 (`none` $0{,}13$): ảnh drone DenseUAV không hướng Bắc, bài báo nguyên trạng không dùng được. |
| `F1 paper: one centre, heading searched` thấp hơn `one W at the image centre (s2 only)` | Với một tâm, đĩa lớn (nội tiếp, 7 token) mang nhiều thông tin hơn đĩa 3 token; giống Feature 1: một đỉnh với $R=27{,}1$ m đạt $84{,}1\%$ so với $74{,}2\%$ ở $R=13{,}55$ m (AIRS). Phần nâng cấp nhắm đúng chỗ này: nhiều tâm bù cho đĩa nhỏ. |
| `F1 paper: one centre, heading searched` thấp hơn tầng 1 | Một cặp khớp không định vị tốt hơn đặc trưng học được; đây là mức mà $W^+$ phải vượt. |
| `err <= 10 m` cao hơn R@1 | Vị trí suy ra gần đúng nhưng rơi giữa hai ô; lỗi còn lại là chọn nhầm sang ô kề. |
| R@1 trong `by_k_cam` đổi nhiều theo `K_CAM` | Một cặp khớp nhạy với tỉ lệ camera; so với $W^+$ luôn ở `K_CAM` mà $W^+$ chọn (theo số phiếu), không ở dòng tốt nhất của bảng này. |

**So với $W^+$:** gắn output của notebook này (thư mục `f1_paper`) vào `wplus_denseuav.ipynb`; nó thêm hai dòng `F1 paper` vào bảng của nó và so cặp từng query (McNemar) ở `K_CAM` mà nó chọn.

**Giới hạn.** Một checkpoint (seed 666); ứng viên lấy từ tầng 1 nên mọi dòng chọn ô bị chặn bởi oracle $97{,}21$; lưới token $14\times14$ quyết định độ mịn của vị trí; hướng bay theo bước $22{,}5^\circ$; chỉ dùng ô vệ tinh cùng độ cao với ảnh drone; giả sử ô vệ tinh có tâm đúng tại GPS và hướng Bắc.
'''),
]

# ------------------------------------------------------------------ mask notebook: Feature 1 as on AIRS / Inria
MASK_FUNCS = r'''
import cv2

GSD = 0.3                                     # metres per pixel of every mask: the scale the Inria network was trained at
R_M, NR, NT_M = 13.55, 3, 96                  # the paper's W(1) disc, Feature 1's unknown-heading grid (3.75 degree sectors)
R_PX, DTH_M = R_M / GSD, 2 * math.pi / NT_M
MIN_AREA_M2, EPS_M = 40, 1.0                  # polygon filter and Douglas-Peucker tolerance, as tier11 / inria_wplus
MAX_Q, VOTE_K_M, VOTE_RHO_M, N_VERIFY, REFINE_PX = 64, 3, 3.0, 5, 8  # as inria_wplus
PSI_DENSE_M = 64                              # headings tried by `dense` (5.6 degree steps)
PLACE_M = 10.0                                # stage 1 + dense: a place scores the best pose within this distance of it


# ---- copied unchanged from inria_wplus.ipynb (D:\feature1, read-only)
def shape_vectors(env, verts, R, Nr, Nt, weight="uniform"):
    # W(x*) for every row of verts (B,2) = (col,row) in px on the 0/1 map env (H,W): disc radius R px, Nr rings x Nt
    # sectors, polar midpoint rule with ~1 px steps. Angles counter-clockwise with y up; component i = (k-1)*Nt + j.
    dev = verts.device
    sr, st = max(2, math.ceil(R / Nr)), max(2, math.ceil(2 * math.pi * R / Nt))
    dr, dt = R / (Nr * sr), 2 * math.pi / (Nt * st)
    r = (torch.arange(Nr * sr, device=dev) + 0.5) * dr
    t = (torch.arange(Nt * st, device=dev) + 0.5) * dt
    w_r = r * dr * dt * {"uniform": 1.0, "decay": 1 - r / R, "grow": r / R}[weight]  # f(r) times the Jacobian r dr dtheta
    cos, sin = torch.cos(t)[:, None], torch.sin(t)[:, None]
    H, W = env.shape
    chunk = max(8, int(3e7 / (len(r) * len(t))))  # about 3e7 samples per batch
    out = []
    for s in range(0, len(verts), chunk):
        v = verts[s:s + chunk]
        x = v[:, 0, None, None] + r * cos  # (b,T,Rr) columns
        y = v[:, 1, None, None] - r * sin  # rows grow downwards, so y-up means minus
        g = torch.stack([x / (W - 1) * 2 - 1, y / (H - 1) * 2 - 1], -1)
        val = F.grid_sample(env[None, None], g.reshape(1, -1, g.shape[2], 2), align_corners=True).view(g.shape[:3])
        w = (val * w_r).view(len(v), Nt, st, Nr, sr).sum((2, 4))  # (b, Nt, Nr)
        out.append(w.transpose(1, 2).reshape(len(v), -1))
    return torch.cat(out)


def buildings(mask, gsd, min_area_m2, eps_m):
    # binary mask -> (vertices (V,2) float32 col,row ; building id per vertex (V,) ; id map: 0 = none, b + 1 = building b)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = [cv2.approxPolyDP(c, eps_m / gsd, True) for c in cnts if cv2.contourArea(c) * gsd ** 2 >= min_area_m2]
    polys = [p for p in polys if len(p) >= 3]
    idm = np.zeros(mask.shape, np.int32)
    for b, p in enumerate(polys):
        cv2.fillPoly(idm, [p], b + 1)
    if not polys:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.int64), idm
    verts = np.concatenate([p[:, 0] for p in polys]).astype(np.float32)
    ids = np.concatenate([np.full(len(p), b) for b, p in enumerate(polys)])
    return verts, ids, idm


def desc_dist(Wq, Wref, Nr, shifts=None):
    # l1 distances (m,V) between query and reference descriptors. With shifts (heading unknown): the minimum over
    # sector shifts s of ||Wq - roll(Wref, s)||_1, and the best s for every pair.
    if shifts is None:
        return torch.cdist(Wq, Wref, p=1), None
    Wr = Wref.view(len(Wref), Nr, -1)
    d = torch.stack([torch.cdist(Wq, torch.roll(Wr, s, 2).reshape(len(Wref), -1), p=1) for s in shifts])
    dmin, a = d.min(0)
    return dmin, torch.as_tensor(list(shifts), device=Wq.device)[a]


def vote_pose(q, ref, d, sh, c, dtheta, K=3, rho=10.0, n_top=5):
    # Every query vertex q_i (m,2) votes with its K nearest reference vertices (ref (V,2), distances d (m,V), sector
    # shifts sh (m,V) or None) for the pose: psi = sh * dtheta, C = ref_j - Rot_psi (q_i - c).
    # Score of a vote = number of votes within rho px of it (and within 1.5 sectors in heading); ties go to the smaller
    # descriptor distance. Returns up to n_top clusters, best first: [(C (2,), psi, score)].
    dk, idx = d.topk(min(K, d.shape[1]), 1, largest=False)
    psi = torch.zeros_like(dk) if sh is None else sh.gather(1, idx).float() * dtheta
    C = (ref[idx] - rot((q - c)[:, None], psi)).reshape(-1, 2)
    psi, dk = psi.reshape(-1), dk.reshape(-1)
    near = torch.cdist(C, C) <= rho
    if sh is not None:
        near &= ((psi[:, None] - psi[None] + math.pi) % (2 * math.pi) - math.pi).abs() <= 1.5 * dtheta
    score = near.sum(1) - 0.5 * dk / dk.max().clamp_min(1e-9)
    out, alive = [], torch.ones_like(near[0])
    while alive.any() and len(out) < n_top:
        w = torch.where(alive, score, score.new_tensor(-1.0)).argmax()
        mem = near[w]
        out.append((C[mem].mean(0), math.atan2(float(torch.sin(psi[mem]).mean()), float(torch.cos(psi[mem]).mean())),
                    float(score[w])))
        alive &= ~mem
    return out


def view(a, C, psi, S, nearest=False):
    # S x S view of the tile array a: crop pixel p shows the tile point C + Rot_psi (p - c), c = (S - 1) / 2
    c = (S - 1) / 2
    if psi == 0:
        x, y = int(round(C[0] - c)), int(round(C[1] - c))
        return a[y:y + S, x:x + S]
    cs, sn = math.cos(psi), math.sin(psi)
    M = np.array([[cs, -sn, C[0] - cs * c + sn * c], [sn, cs, C[1] - sn * c - cs * c]])
    return cv2.warpAffine(a, M, (S, S), flags=(cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP)


def sample_map(ref, C, psi, S, pad=0):
    # the map as the crop sees it from pose (C, psi), on the crop grid enlarged by pad px on every side
    g = torch.arange(S + 2 * pad, device=ref.device, dtype=torch.float32) - pad - (S - 1) / 2
    py, px = torch.meshgrid(g, g, indexing="ij")
    cs, sn = math.cos(psi), math.sin(psi)
    x, y = C[0] + cs * px - sn * py, C[1] + sn * px + cs * py
    H, W = ref.shape
    grid = torch.stack([x / (W - 1) * 2 - 1, y / (H - 1) * 2 - 1], -1)[None]
    return F.grid_sample(ref[None, None], grid, padding_mode="zeros", align_corners=True)[0, 0]


def noisy_seg(seed=0, p_drop=0.08, amp=2.5):
    # stand-in for a segmentation network: drops whole buildings and moves every boundary by a smooth random field
    rng = np.random.default_rng(seed)

    def fn(_, gts):
        out = []
        for g in gts:
            n, lab = cv2.connectedComponents(np.ascontiguousarray(g))
            keep = rng.random(n) >= p_drop
            keep[0] = False
            f = cv2.GaussianBlur(keep[lab].astype(np.float32), (0, 0), 1.5) + \
                amp * cv2.GaussianBlur(rng.normal(0, 1, g.shape).astype(np.float32), (0, 0), 3)
            out.append((f > 0.5).astype(np.uint8))
        return out
    return fn


# ---- new here: the inscribed disc as window (heading unknown), dense search over headings, one call per drone view
def disc_window(S):
    """(S, S) 0/1: the disc inscribed in an S x S view, the part of the ground that every heading of the view sees."""
    g = torch.arange(S, device=DEV, dtype=torch.float32) - (S - 1) / 2
    return (g[None] ** 2 + g[:, None] ** 2 <= (S / 2) ** 2).float()


def sd_window(G, P, Wn):
    """sd_map of inria_wplus.ipynb inside a window: m((P sdiff G_t) and Wn) = m(P) + m(G_t and Wn) - 2 m(P and G_t) for
    every placement t of the S x S arrays P (zero outside Wn; batched (b, S, S) allowed) and Wn in G (h, w), both
    correlations by FFT. Wn = 1 everywhere gives sd_map."""
    (h, w), S = G.shape, P.shape[-1]
    Gf = torch.fft.rfft2(G)
    corr = lambda K: torch.fft.irfft2(Gf * torch.fft.rfft2(K, s=(h, w)).conj(), s=(h, w))[..., :h - S + 1, :w - S + 1]
    return P.sum((-2, -1))[..., None, None] + corr(Wn) - 2 * corr(P)


def verify_w(ref, P, hyps, S, w=REFINE_PX):
    """verify of inria_wplus.ipynb on the inscribed disc: symmetric difference between the drone mask and the map seen
    from the pose of each vote cluster, minimised over shifts of up to w px. Returns the best (C (2,), psi, sd)."""
    Wn, best = disc_window(S), None
    for C, psi, _ in hyps:
        sd = sd_window(sample_map(ref, C, psi, S, w), P * Wn, Wn)
        i = int(sd.argmin())
        dy, dx = i // sd.shape[1] - w, i % sd.shape[1] - w
        if best is None or float(sd.flatten()[i]) < best[2]:
            C2 = C + torch.tensor([math.cos(psi) * dx - math.sin(psi) * dy, math.sin(psi) * dx + math.cos(psi) * dy],
                                  device=C.device)
            best = (C2, psi, float(sd.flatten()[i]))
    return best


def dense_rot(M, P, centre, prior, n_psi=PSI_DENSE_M):
    """dense of inria_wplus.ipynb with the heading unknown: the drone mask P (S, S), cut to its inscribed disc and turned
    into the map frame for each of n_psi headings, against the map M at every placement (one batched FFT). Returns the
    best pose (C (2,) px, psi) among placements centred within prior px of centre, the score map min over headings
    (placement (i, j) puts the view centre at (j + c, i + c)) and c = (S - 1) / 2."""
    S = P.shape[0]
    c, Wn = (S - 1) / 2, disc_window(S)
    psis = [2 * math.pi * a / n_psi for a in range(n_psi)]
    # pose (C, psi): drone pixel c + o sees the map point C + Rot_psi o, so in the map frame the mask is P(c + Rot_-psi u)
    sd = sd_window(M, torch.stack([sample_map(P * Wn, (c, c), -p, S) for p in psis]), Wn)
    ys, xs = (torch.arange(n, device=M.device) + c for n in sd.shape[1:])
    far = (xs[None] - centre[0]) ** 2 + (ys[:, None] - centre[1]) ** 2 > prior ** 2
    a, k = divmod(int(sd.masked_fill(far, float('inf')).argmin()), far.numel())
    return torch.tensor([k % far.shape[1] + c, k // far.shape[1] + c], device=M.device), psis[a], sd.amin(0), c


def polygons(mask):
    """0/1 mask -> (its simplified polygons filled, float tensor on DEV; their vertices (V, 2) (col, row) px), as the
    map and the crops are prepared in inria_wplus.ipynb."""
    v, _, idm = buildings(mask, GSD, MIN_AREA_M2, EPS_M)
    return torch.from_numpy((idm > 0).astype(np.float32)).to(DEV), v


@torch.no_grad()
def localize_mask(P, qv, M, mv, Wref, centre, prior):
    """Feature 1 on masks for one drone view, heading unknown. P (S, S) drone polygons at GSD, qv their vertices; M the
    local map polygons, mv their vertices, Wref their W; centre (px) and prior (px) the search disc. Poses in M's px:
    `single_north` (the paper as is: vertex nearest the centre, sectors in the map frame), `single` (same vertex, heading
    by sector shift), `vote` (every vertex votes, winning cluster), `vote_dense` (top clusters checked densely),
    `dense` (every placement x heading). The first four are None when no vertex of the view has its disc inside it."""
    S = P.shape[0]
    c = (S - 1) / 2
    out = dict(single_north=None, single=None, vote=None, vote_dense=None, psi=np.nan, support=0.0, m=0)
    ok = (qv.min(1) >= R_PX + 1) & (qv.max(1) <= S - 2 - R_PX) if len(qv) else np.zeros(0, bool)
    # as Inria's `allowed`: map vertices that a view centred in the search disc can see
    keep = np.linalg.norm(mv - np.asarray(centre), axis=1) <= prior + S / math.sqrt(2) if len(mv) else np.zeros(0, bool)
    if ok.any() and keep.any():
        sel = np.flatnonzero(ok)
        sel = sel[np.argsort(np.linalg.norm(qv[sel] - c, axis=1))[:MAX_Q]]  # nearest the centre first: row 0 = the paper's
        q, ref = torch.from_numpy(qv[sel]).to(DEV), torch.from_numpy(mv[keep]).to(DEV)
        Wk = Wref[torch.from_numpy(keep).to(DEV)]
        Wq = shape_vectors(P, q, R_PX, NR, NT_M)
        dn = desc_dist(Wq[:1], Wk, NR)[0]
        d, sh = desc_dist(Wq, Wk, NR, range(NT_M))
        hyps = vote_pose(q, ref, d, sh, c, DTH_M, VOTE_K_M, VOTE_RHO_M / GSD, N_VERIFY)
        out.update(single_north=vote_pose(q[:1], ref, dn, None, c, 0.0, 1)[0][0],
                   single=vote_pose(q[:1], ref, d[:1], sh[:1], c, DTH_M, 1)[0][0], vote=hyps[0][0],
                   vote_dense=verify_w(M, P, hyps, S)[0], psi=hyps[0][1], support=hyps[0][2], m=len(q))
    out['dense'], out['dense_psi'], out['sd'], out['c'] = dense_rot(M, P, centre, prior)
    return out


def selfcheck_mask(n=20):
    """Synthetic city (as inria_wplus.ipynb, GSD per pixel); H80 drone views turned at random, up to 45 m from the centre
    of the search disc. Exact masks: vote, vote + dense and dense must land within 5 m on 90 % of the views, and the
    dense heading must be right (a flipped sign of psi fails here). Noisy masks: vote + dense must not do worse than the
    paper's single vertex."""
    rng = np.random.default_rng(0)
    city = np.zeros((1600, 1600), np.uint8)
    for _ in range(220):
        (x, y), (a, b) = rng.integers(60, 1540, 2), rng.integers(20, 70, 2)
        box = cv2.boxPoints(((float(x), float(y)), (float(a), float(b)), float(rng.uniform(0, 90))))
        cv2.fillPoly(city, [box.astype(np.int32)], 1)
    Mt = torch.from_numpy(city[600:900, 600:900].astype(np.float32)).to(DEV)  # windowed symmetric difference, directly
    Wn = disc_window(100)
    Pt = Mt[40:140, 60:160] * Wn
    assert abs(float(sd_window(Mt, Pt, Wn)[7, 11]) - float((Wn * (Pt - Mt[7:107, 11:111]).abs()).sum())) < 0.5
    S, prior = round(80 / GSD), 50 / GSD
    L = int(math.ceil(prior + S / math.sqrt(2) + R_PX + 10))
    meths, noisy, dpsi = ('single_north', 'single', 'vote', 'vote_dense', 'dense'), noisy_seg(), []
    err = {mode: {m: [] for m in meths} for mode in ('exact', 'noisy')}
    for _ in range(n):
        cx, cy = (int(v) for v in rng.integers(L + 60, 1600 - L - 60, 2))
        a, rr, psi = rng.uniform(0, 2 * np.pi), 45 / GSD * math.sqrt(rng.uniform()), float(rng.uniform(0, 2 * np.pi))
        Ct = np.array([cx + rr * math.cos(a), cy + rr * math.sin(a)])
        M, mv = polygons(city[cy - L:cy + L + 1, cx - L:cx + L + 1])
        Wref = shape_vectors(M, torch.from_numpy(mv).to(DEV), R_PX, NR, NT_M)
        exact = view(city, Ct, psi, S, True)
        for mode, mask in (('exact', exact), ('noisy', noisy(None, [exact])[0])):
            r = localize_mask(*polygons(mask), M, mv, Wref, (L, L), prior)
            for m in meths:
                err[mode][m].append(np.inf if r[m] is None else
                                    GSD * float(np.linalg.norm(r[m].cpu().numpy() + [cx - L, cy - L] - Ct)))
            if mode == 'exact':
                dpsi.append(abs((r['dense_psi'] - psi + math.pi) % (2 * math.pi) - math.pi))
    rate = {mode: {m: round(float(np.mean(np.array(e) <= 5)), 2) for m, e in d.items()} for mode, d in err.items()}
    print(f'selfcheck_mask: share within 5 m of {n} views {rate}; dense heading off by {np.degrees(np.median(dpsi)):.1f} '
          f'deg median')
    assert min(rate['exact'][m] for m in ('vote', 'vote_dense', 'dense')) >= 0.9, rate
    assert rate['noisy']['vote_dense'] >= rate['noisy']['single'], rate
    assert np.median(dpsi) <= 2 * math.pi / PSI_DENSE_M, 'dense heading wrong: check the sign of psi in dense_rot'


selfcheck_mask()
'''

MASK = [
('markdown', r'''
# Feature 1 nguyên gốc trên DenseUAV: mặt nạ nhà, đỉnh đa giác, bài báo và $W^+$ (Kaggle GPU T4 ×2)

`f1_paper_denseuav.ipynb` và `wplus_denseuav.ipynb` chuyển Feature 1 sang DenseUAV bằng cách **thay mặt nạ nhà bằng patch token ViT-B**: $90{,}26$ (tầng 1) $\to$ $93{,}09$ (bài báo, một tâm, dò hướng) và $95{,}50$ ($W^+$ vote + dense), hybrid của densev4 $94{,}17$. Notebook này chạy Feature 1 **đúng như trên AIRS và Inria**: mật độ hình dạng là mặt nạ nhà do mạng tách, các đỉnh là đỉnh đa giác, bản đồ là đa giác nhà tách từ ảnh vệ tinh. Các hàm `shape_vectors`, `buildings`, `desc_dist`, `vote_pose`, `sample_map`, `view`, `noisy_seg` chép **nguyên văn** từ `inria_wplus.ipynb`.

DenseUAV không có nhãn nhà, nên không train được mạng phân đoạn trên nó. Mạng dùng ở đây là `seg.pt` của Inria (DeepLabV3-ResNet50, 0,3 m/px, lần chạy `notebook0612e96991`), **không train lại, không fine-tune**. Đây là phép thử chuyển miền: mạng học trên ảnh trực giao Mỹ và Áo, chạy trên ảnh vệ tinh Google và ảnh drone của DenseUAV. Kết quả sẽ cho biết mặt nạ của mạng này có đủ tốt để Feature 1 nguyên gốc chạy được hay không; `examples.png` cho thấy mặt nạ trông ra sao.

| Inria (`inria_wplus.ipynb`) | Ở đây (DenseUAV) |
|---|---|
| bản đồ: đa giác gt của ô 5000 px | đa giác tách từ **ảnh vệ tinh**: mỗi ô H100 (hai năm) đưa về 0,3 m/px rồi phân đoạn riêng; xác suất của các ô chồng nhau được lấy trung bình (trọng số giảm dần ra mép ô), ngưỡng 0,5, rồi `buildings` như Inria. Mỗi query dựng bản đồ cục bộ quanh top-1 của tầng 1 |
| ảnh UAV: ô vuông 512 px cắt từ ảnh trực giao | hình vuông giữa ảnh drone, đưa về 0,3 m/px theo `K_CAM` (cạnh = `K_CAM` $\cdot h$ m), phân đoạn bằng cùng mạng |
| $W(1)$, $R=13{,}55$ m, $3\times96$ (hướng chưa biết) | như vậy |
| phiếu: $K=3$, $\rho=3$ m, 64 đỉnh gần tâm nhất, 5 cụm kiểm chứng dày, tinh chỉnh $\pm8$ px | như vậy; điểm dày tính trên đĩa nội tiếp ảnh (mọi hướng đều thấy đĩa này) |
| `dense`: FFT mọi vị trí, hướng đã biết | FFT mọi vị trí trong vùng tìm $\times$ 64 hướng |
| vùng tìm: 150 m quanh vị trí lệch 30 m; phiếu chỉ tới các đỉnh bản đồ trong vùng | tâm ảnh trong 50 m quanh top-1 của tầng 1 (cùng tập ứng viên với hai notebook token); phiếu chỉ tới các đỉnh bản đồ mà một ảnh có tâm trong vùng đó nhìn thấy (50 m + nửa đường chéo ảnh). Như bản token, cụm thắng có thể nằm ngoài 50 m nên `vote` không bị chặn cứng bởi oracle; `dense` thì bị |
| thành công: sai số ≤ 5 m | R@1 (ô có GPS gần vị trí ước lượng nhất), sai số (m), tỉ lệ trả lời được |

**Các dòng.** `F1 mask paper: one vertex, north assumed` (bài báo nguyên trạng), `F1 mask paper: one vertex, heading searched`, `F1 mask W+: vote`, `F1 mask W+: vote + dense`, `F1 mask W+: dense`, `F1 mask W+: stage 1 + dense, lambda 1` (điểm của ô = điểm dày tốt nhất trong 10 m quanh GPS của ô, $z(s_1)+z(s_{\rm dense})$ trên tập ứng viên). Ảnh không có đỉnh nào mà đĩa nằm trọn trong ảnh thì bốn dòng đầu không trả lời và bị tính sai (như Inria).

**`K_CAM`** báo cáo ở $1{,}0$, **cố định trước**: đó là giá trị `wplus_denseuav.ipynb` đã chọn không dùng nhãn (theo số phiếu) trên cùng camera. Mọi `K_CAM` trong $\{0{,}9;\,1{,}0;\,1{,}1;\,1{,}2\}$ vẫn được chạy và báo ở `by_k_cam.csv`; giá trị mà tỉ lệ phiếu của chính notebook này chọn chỉ được in ra.

**Mốc:** tầng 1 ($\approx90{,}26$), một $W$ token ở tâm ảnh, hybrid cố định của densev4 ($\approx94{,}17$). McNemar chính xác so với tầng 1, hybrid và dòng `F1 mask paper: one vertex, heading searched`.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`. Input: dataset `netvoych1k/denseuav`, model `mutilationnqk/vitb-global` (`net_119.pth` cùng thư mục với `opts.yaml`), và *Add Input → Your Work →* output của `notebook0612e96991` (chứa `seg.pt` của Inria; chỉ gắn **một** `seg.pt`, không gắn bản AIRS của `tier12`). *Save & Run All*. Không train. Thời gian chưa đo.

Mục 1 (tự kiểm trên thành phố tổng hợp) không cần dữ liệu.

**Output** `/kaggle/working/mask_wplus/`: `summary.csv`, `by_k_cam.csv`, `by_height.csv`, `per_query.csv`, `examples.png`.
'''),
('code', SETUP.replace('@OUT@', 'mask_wplus')),
('markdown', r'''
## 1. Các khối của Feature 1 trên mặt nạ và tự kiểm

Ô dưới gồm các khối dùng chung với hai notebook token (cần cho tầng 1 và mốc), các hàm chép nguyên văn từ `inria_wplus.ipynb`, và bốn hàm mới:

- `sd_window`: `sd_map` của Inria trong một cửa sổ $W_n$: $m((P\triangle G_t)\cap W_n)=m(P)+m(G_t\cap W_n)-2m(P\cap G_t)$, hai phép tương quan FFT. $W_n\equiv1$ cho lại `sd_map`.
- `verify_w`: `verify` của Inria với cửa sổ là đĩa nội tiếp ảnh drone.
- `dense_rot`: `dense` của Inria khi chưa biết hướng: mặt nạ drone cắt theo đĩa nội tiếp, quay về khung bản đồ cho 64 hướng, so với bản đồ tại mọi vị trí (một FFT theo lô). Tư thế $(C,\psi)$: pixel $c+o$ của ảnh drone nhìn điểm $C+\mathrm{Rot}_\psi o$ của bản đồ, nên trong khung bản đồ mặt nạ là $P(c+\mathrm{Rot}_{-\psi}u)$.
- `localize_mask`: năm phương pháp cho một ảnh drone, đúng thứ tự của `localize_plus` ở Inria.

**Tự kiểm** trên thành phố tổng hợp (như Inria, 0,3 m/px), ảnh H80 quay ngẫu nhiên, cách tâm vùng tìm tới 45 m. Mặt nạ đúng: `vote`, `vote + dense`, `dense` phải trúng (≤ 5 m) ở 90% ảnh và hướng của `dense` phải đúng (sai dấu $\psi$ sẽ hỏng ở đây). Mặt nạ nhiễu (`noisy_seg` của Inria): `vote + dense` không được kém một đỉnh.
'''),
('code', COMMON + MASK_FUNCS),
('markdown', DATA_MD.replace('Feature 1 lấy trung bình token của chúng', 'Feature 1 lấy trung bình xác suất nhà của chúng')),
('code', DATA),
('markdown', STAGE1_MD.replace('- Sau đó: token của hai năm cùng một ô được lấy trung bình, làm "bản đồ" cho Feature 1.\n',
                               '- Token chỉ dùng cho các mốc; bản đồ của Feature 1 ở đây là mặt nạ nhà (Mục 4).\n')),
('code', STAGE1),
('markdown', r'''
## 4. Mạng phân đoạn, bản đồ nhà và mặt nạ drone

- **Mạng:** `seg.pt` của Inria (DeepLabV3-ResNet50, 1 lớp, logit > 0 là nhà), nạp đúng như `inria_wplus.ipynb`; không cần tải trọng số ImageNet vì cả mạng được nạp từ file.
- **Bản đồ:** ô H100 của mọi ô (cả hai năm, cạnh khoảng 115,5 m) được đưa về 0,3 m/px (khoảng 385 px) và phân đoạn riêng. Các ô vệ tinh cắt từ cùng một ảnh lớn hướng Bắc quanh GPS, nên chúng ghép đúng chỗ theo GPS. Xác suất của các ô chồng nhau (hai năm, các ô lân cận cách 20 m) được lấy trung bình với trọng số giảm tuyến tính ra mép ô.
- **Ảnh drone:** hình vuông giữa ảnh được giải mã một lần ở cạnh lớn nhất cần dùng, rồi với mỗi `K_CAM` đưa về cạnh $S=\mathrm{round}(K_{\rm CAM}h/0{,}3)$ px và phân đoạn.

Ô cuối in tỉ lệ diện tích nhà trên bản đồ và trên ảnh drone: hai số này lệch nhau nhiều là dấu hiệu sớm của lỗi chuyển miền.
'''),
('code', r'''
del TM, Tq  # tokens are only needed for the anchors above
SEG_CKPT = sorted(glob.glob(f'{INPUT}/**/seg.pt', recursive=True))
assert len(SEG_CKPT) == 1, f'attach exactly one seg.pt (Inria: the output of notebook0612e96991); found {SEG_CKPT}'
from torchvision.models.segmentation import deeplabv3_resnet50

seg = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=1, aux_loss=False)
seg.load_state_dict(torch.load(SEG_CKPT[0], map_location='cpu'))
SEGS = {d: copy.deepcopy(seg).to(d).eval() for d in DEVS}


def seg_logits(x):
    """(bs, 3, s, s) RGB in 0..255 -> (bs, s, s) building logits of the Inria network (> 0: building)."""
    d = x.device
    with torch.autocast('cuda', torch.float16):
        return SEGS[d]((x.float() / 255 - IN_MEAN.to(d)) / IN_STD.to(d))['out'][:, 0].float()
'''),
('code', r'''
K_CAMS = (0.9, 1.0, 1.1, 1.2)  # drone ground short side / flight height
NT = round(SAT_SIDE[100] / GSD)  # H100 tile side in mask pixels
ti = np.flatnonzero(g_h == 100)  # H100.tif and H100_old.tif of every place, in place order
assert (g_lab[ti] == np.repeat(np.arange(len(names)), 2)).all()
t = time.time()
X = load_all([g_paths[j] for j in ti], lambda p: load(p, NT))
TP = run2(lambda x: seg_logits(x).sigmoid().mul(255).round().to(torch.uint8), X, 32).to(DEV)  # (2 * place, NT, NT)
del X
O = pos.min(0)                                                        # metres of global mask pixel (0, 0)
TILE0 = np.round((pos - O) / GSD - (NT - 1) / 2).astype(int)          # top-left global pixel of every place's tile
_u = 1 - (torch.arange(NT, device=DEV) - (NT - 1) / 2).abs() / (NT / 2)
WT = (_u[None] * _u[:, None]).clamp_min(1e-3)                         # tile weight: 1 at the centre, ~0 at the rim
print(f'{len(TP)} satellite tiles segmented at {NT} px ({time.time() - t:.0f} s)', flush=True)

t = time.time()
QROW = np.zeros(Q, int)
XM = {}
for h in HEIGHTS:
    idx = np.flatnonzero(q_h == h)
    QROW[idx] = np.arange(len(idx))
    XM[h] = load_all([q_paths[i] for i in idx], lambda p, s=round(max(K_CAMS) * h / GSD): load(p, s))
QM = {}  # (K_CAM, query) -> drone building mask (S, S) uint8 at GSD
for k in K_CAMS:
    for h in HEIGHTS:
        S = round(k * h / GSD)
        resize = lambda x, S=S: F.interpolate(x.float(), size=(S, S), mode='bilinear', antialias=True, align_corners=False)
        m = run2(lambda x: (seg_logits(resize(x)) > 0).to(torch.uint8), XM[h], 32).numpy()
        QM.update(((k, i), mi) for i, mi in zip(np.flatnonzero(q_h == h), m))
tile_frac = sum(int((t_ > 127).sum()) for t_ in TP.split(256)) / TP.numel()
print(f'drone masks for {len(K_CAMS)} K_CAM ({time.time() - t:.0f} s); building share: satellite tiles {tile_frac:.3f}, '
      f'drone squares at K_CAM 1.0 {np.mean([QM[1.0, i].mean() for i in range(Q)]):.3f}')
'''),
('markdown', r'''
## 5. Feature 1 trên mặt nạ cho từng query

Với mỗi query: bản đồ cục bộ là hình vuông cạnh $2L+1$ px quanh GPS của top-1 tầng 1, đủ rộng để mọi tư thế trong vùng tìm 50 m nhìn trọn ảnh drone lớn nhất ($L$ = 50 m + nửa đường chéo ảnh H100 ở `K_CAM` 1,2 + $R$ + 10 px). Đa giác và $W$ của bản đồ tính một lần cho mọi `K_CAM`. Vị trí ước lượng đổi sang mét; ô dự đoán là ô có GPS gần nhất trong cả 3033 ô.
'''),
('code', r'''
L = int(math.ceil((RADIUS_M + max(K_CAMS) * max(HEIGHTS) / math.sqrt(2)) / GSD + R_PX + 10))  # local map half side, px
PRIOR, K_STAR = RADIUS_M / GSD, 1.0  # K_STAR: fixed in advance, the K_CAM wplus_denseuav.ipynb chose without labels
EX = np.linspace(0, Q - 1, 4).astype(int)  # queries shown in examples.png
METHODS = ('single_north', 'single', 'vote', 'vote_dense', 'dense')
RES = {k: {**{f: np.full((Q, 2), np.nan) for f in METHODS}, 'psi': np.full(Q, np.nan), 'support': np.zeros(Q),
           'm': np.zeros(Q, int), 'ds': np.full((Q, len(names)), -np.inf, np.float32)} for k in K_CAMS}
FIG, n_map = {}, np.zeros(Q, int)
t = time.time()
for i in range(Q):
    o, n = np.round((pos[p1[i]] - O) / GSD).astype(int) - L, 2 * L + 1  # local map: global pixels o .. o + n - 1
    acc, ws = torch.zeros(n, n, device=DEV), torch.zeros(n, n, device=DEV)
    for j in np.flatnonzero(((TILE0 - o < n) & (TILE0 - o + NT > 0)).all(1)):  # places whose tile overlaps it
        x0, y0 = TILE0[j] - o
        xa, xb, ya, yb = max(x0, 0), min(x0 + NT, n), max(y0, 0), min(y0 + NT, n)
        tw = WT[ya - y0:yb - y0, xa - x0:xb - x0]
        acc[ya:yb, xa:xb] += TP[2 * j:2 * j + 2, ya - y0:yb - y0, xa - x0:xb - x0].float().sum(0) * tw
        ws[ya:yb, xa:xb] += 2 * tw
    M, mv = polygons((acc > 127.5 * ws).cpu().numpy())  # mean building probability > 0.5 (TP holds 255 x probability)
    Wref = shape_vectors(M, torch.from_numpy(mv).to(DEV), R_PX, NR, NT_M) if len(mv) else None
    n_map[i] = len(mv)
    pl = np.flatnonzero(cand[i])
    cp = torch.from_numpy((pos[pl] - O) / GSD - o).float().to(DEV)  # candidate places in local px
    for k in K_CAMS:
        r, R = localize_mask(*polygons(QM[k, i]), M, mv, Wref, (L, L), PRIOR), RES[k]
        for f in METHODS:
            if r[f] is not None:
                R[f][i] = (r[f].cpu().numpy() + o) * GSD + O
        R['psi'][i], R['support'][i], R['m'][i] = r['psi'], r['support'], r['m']
        ys, xs = (torch.arange(s, device=DEV) + r['c'] for s in r['sd'].shape)
        near = (xs - cp[:, :1, None]) ** 2 + (ys[:, None] - cp[:, 1:, None]) ** 2 <= (PLACE_M / GSD) ** 2
        best = r['sd'][None].masked_fill(~near, float('inf')).amin((1, 2))
        assert torch.isfinite(best).all(), 'a candidate place has no placement within PLACE_M: enlarge L'
        R['ds'][i, pl] = -best.cpu().numpy()  # stage 1 + dense: the best dense score near each candidate
    if i in EX:
        S = round(K_STAR * q_h[i] / GSD)
        x, y = np.round((pos[q_lab[i]] - O) / GSD - o - (S - 1) / 2).astype(int)
        FIG[i] = M[max(y, 0):y + S, max(x, 0):x + S].cpu().numpy()
    if i % 250 == 0 or i == Q - 1:
        print(f'{i + 1}/{Q} queries, {time.time() - t:.0f} s', flush=True)

frac = pd.Series({k: (RES[k]['support'] / np.maximum(RES[k]['m'], 1)).mean() for k in K_CAMS})
print(f'map vertices per local map: median {np.median(n_map):.0f}; vote support / voting vertices by K_CAM '
      f'{frac.round(3).to_dict()} (would pick {frac.idxmax()}; not used) -> reported at K_CAM {K_STAR}, fixed in advance')
'''),
('markdown', r'''
## 6. Kết quả

- `summary`: mỗi dòng một phương pháp trên cùng 2331 query, như hai notebook token. Các dòng `F1 mask` cho vị trí liên tục nên `err <= 5 m` là tiêu chí của Feature 1; ảnh không trả lời được có sai số $\infty$ và ô $-1$ (sai). `lost / gained / p`: McNemar chính xác của R@1 so với tầng 1, hybrid của densev4, và `F1 mask paper: one vertex, heading searched` ở `K_CAM` 1,0 (so sánh `single` / `vote` của AIRS và Inria).
- `by_k_cam`: mọi dòng `F1 mask` ở mọi `K_CAM`, kèm tỉ lệ trả lời, số đỉnh bỏ phiếu và số phiếu của cụm thắng.
- `by_height`: R@1 theo độ cao bay. `examples.png`: ảnh drone, mặt nạ drone và mặt nạ bản đồ tại vị trí thật (hướng Bắc) của 4 query.
'''),
('code', HELPERS + r'''

def as_place(Cm):
    """Estimated positions (Q, 2) metres, NaN = no answer -> (nearest place or -1, position error in metres or inf)."""
    ok = np.isfinite(Cm).all(1)
    pred = np.full(len(Cm), -1)
    pred[ok] = nearest(Cm[ok])
    return pred, np.where(ok, np.linalg.norm(np.nan_to_num(Cm) - pos[q_lab], axis=1), np.inf)


def mask_rows(R):
    """method -> (chosen place, position error in metres) for the Feature 1 mask rows of one K_CAM."""
    pf = top(Z1 + zc(R['ds']))
    return {'F1 mask paper: one vertex, north assumed': as_place(R['single_north']),
            'F1 mask paper: one vertex, heading searched': as_place(R['single']),
            'F1 mask W+: vote': as_place(R['vote']), 'F1 mask W+: vote + dense': as_place(R['vote_dense']),
            'F1 mask W+: dense': as_place(R['dense']), 'F1 mask W+: stage 1 + dense, lambda 1': place_err(pf, pos[pf])}


REFS.append(('mask paper', mask_rows(RES[K_STAR])['F1 mask paper: one vertex, heading searched'][0] == q_lab))
ROWS = {**ANCHORS, **{f'{m} (K_CAM {K_STAR})': v for m, v in mask_rows(RES[K_STAR]).items()}}
SUM = pd.DataFrame({k: {**metrics(*v, REFS), 'answered': 100 * np.isfinite(v[1]).mean()} for k, v in ROWS.items()}).T
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(4))

BYK = pd.DataFrame({(k, m): {**metrics(*v, REFS), 'answered': 100 * np.isfinite(v[1]).mean(),
                             'voting vertices': RES[k]['m'].mean(), 'winning support': RES[k]['support'].mean()}
                    for k in K_CAMS for m, v in mask_rows(RES[k]).items()}).T.rename_axis(['K_CAM', 'method'])
BYK.to_csv(f'{OUT}/by_k_cam.csv')
display(BYK[['R@1', 'err <= 5 m', 'err <= 10 m', 'median err (m)', 'answered', 'voting vertices', 'winning support']].round(2))

BYH = pd.DataFrame({k: 100 * pd.Series(v[0] == q_lab).groupby(q_h).mean() for k, v in ROWS.items()}).T.add_prefix('R@1 H')
BYH.to_csv(f'{OUT}/by_height.csv')
display(BYH.round(2))

PQ = pd.DataFrame({'query': [os.path.relpath(p, ROOT) for p in q_paths], 'height': q_h, 'true place': q_lab,
                   'candidates': cand.sum(1), 'map vertices': n_map, 'voting vertices': RES[K_STAR]['m'],
                   'support': RES[K_STAR]['support'], 'psi (deg)': np.degrees(RES[K_STAR]['psi']),
                   **{f'{k}: place': v[0] for k, v in ROWS.items()}, **{f'{k}: err (m)': v[1] for k, v in ROWS.items()}})
PQ.to_csv(f'{OUT}/per_query.csv', index=False)

import matplotlib.pyplot as plt
fig, ax = plt.subplots(len(EX), 3, figsize=(9, 3 * len(EX)), squeeze=False)
for a, i in zip(ax, EX):
    S = round(K_STAR * q_h[i] / GSD)
    rgb = F.interpolate(XM[q_h[i]][QROW[i]][None].float(), size=(S, S), mode='bilinear', antialias=True)[0]
    for b, im, title in zip(a, (rgb.permute(1, 2, 0).clamp(0, 255).byte().numpy(), QM[K_STAR, i], FIG[i]),
                            (os.path.relpath(q_paths[i], ROOT), 'drone mask (K_CAM 1.0)', 'map mask at the true GPS, north up')):
        b.imshow(im, cmap='gray', vmin=0, vmax=1 if im.ndim == 2 else None)
        b.set_title(title, fontsize=8)
        b.axis('off')
plt.tight_layout()
plt.savefig(f'{OUT}/examples.png', dpi=80)
plt.show()
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 7. Đọc kết quả (viết trước khi chạy, chưa có số)

Hai dòng mốc phải khớp các lần chạy trước (tầng 1 $90{,}26$, hybrid $94{,}17$). Sau đó đọc theo thứ tự:

| Kết quả | Kết luận |
|---|---|
| `examples.png`: mặt nạ drone và mặt nạ bản đồ ở vị trí thật không giống nhau (một bên gần trống, hoặc nhà ở chỗ khác) | Mạng Inria không chuyển được sang DenseUAV. Các dòng `F1 mask` khi đó đo chất lượng phân đoạn, không đo phương pháp; muốn thử phương pháp thì cần mạng có nhãn nhà ở miền này. |
| tỉ lệ nhà trên bản đồ và trên ảnh drone lệch nhau nhiều (in ở Mục 4) | Như trên, nhưng phát hiện sớm và không cần nhìn ảnh. |
| `answered` thấp ở các dòng một đỉnh và vote | Ít đỉnh có đĩa $R=13{,}55$ m nằm trọn trong ảnh: ảnh H80 chỉ rộng 80 m (Inria 154 m), nhà trong khuôn viên trường lớn. `dense` vẫn trả lời mọi ảnh. |
| `F1 mask W+: vote + dense` hơn `F1 mask paper: one vertex, heading searched` (p < 0,05) | Bỏ phiếu vẫn có tác dụng như AIRS ($50{,}9 \to 93{,}8\%$) và Inria, kể cả với mặt nạ chuyển miền. |
| mọi dòng `F1 mask` thấp hơn tầng 1 | Mặt nạ không đủ để định vị một mình; như CLIPSeg ở `baseline08v3` (tối đa $34{,}41$). Bản token (`wplus_denseuav.ipynb`, $95{,}50$) là cách chuyển đúng. |
| `F1 mask W+: stage 1 + dense, lambda 1` hơn tầng 1 (p < 0,05) | Mặt nạ mang thông tin bổ sung cho đặc trưng học được; so với tầng 2 ngữ nghĩa của densev4 ($90{,}69$, p = 0,24). |

**Giới hạn.** Một mạng phân đoạn học trên miền khác, không có nhãn nhà để đo IoU trên DenseUAV; giả sử ảnh drone chụp thẳng đứng và mặt đất phẳng (mái nhà cao lệch khỏi chân tường ở mép ảnh drone, ảnh vệ tinh cũng có độ nghiêng riêng); ô vệ tinh giả sử có tâm đúng tại GPS và hướng Bắc; hướng của `dense` theo bước $5{,}6^\circ$, của phiếu theo bước $3{,}75^\circ$; một checkpoint ViT-B cho tầng 1; ứng viên từ tầng 1 nên mọi dòng chọn ô bị chặn bởi oracle $97{,}21$. Chứng chỉ `dense_margin` của Inria chưa được chuyển sang (cần hướng đã biết).
'''),
]

# ------------------------------------------------------------------ UAV-VisLoc notebook (real UAV flights, W and W+)
VISLOC = [
('markdown', r'''
# $W$ và $W^+$ của Feature 1 trên ảnh UAV thật: UAV-VisLoc (Kaggle GPU T4 ×2)

**Vì sao cần bộ dữ liệu này.** Các kết quả trước (tóm tắt ở `README.md` của repo) đều còn một chỗ chưa thật. Trên AIRS và Inria, ảnh "UAV" được cắt ra từ chính ảnh trực giao làm bản đồ: cùng cảm biến, cùng ngày, đúng tỉ lệ, quay đúng một góc. Trên DenseUAV ảnh drone là thật, nhưng bài toán là chọn ô (các ô cách nhau 20 m, ứng viên do tầng 1 đưa ra) ở độ cao 80 đến 100 m. **UAV-VisLoc** (Xu và cộng sự, 2024, arXiv 2405.11936) là đúng bài toán của bài báo: UAV cánh bằng bay 290 đến 780 m trên mặt đất ở 11 vùng của Trung Quốc (2016 đến 2023); mỗi ảnh có vĩ độ, kinh độ của tâm ảnh, độ cao và góc tư thế; mỗi chuyến bay có một bản đồ vệ tinh trực giao (Google, khoảng 0,3 m) biết toạ độ của từng pixel. Định vị là tìm vị trí tâm ảnh trên bản đồ; sai số tính bằng mét.

**Kết quả mang sang.** Trên AIRS, Inria và DenseUAV, bỏ phiếu tư thế là thay đổi quyết định, kiểm chứng dày thêm một chút, và khi không biết hướng thì dò bằng phép dịch vòng quạt. Trên DenseUAV, mật độ hình dạng tốt là patch token ViT-B của DenseUAV ($W^+$ vote + dense $95{,}50$ so với hybrid $94{,}17$); mặt nạ nhà của mạng Inria không chuyển được ($W^+$ trên mặt nạ: vote + dense $12{,}87$, dense $28{,}53$, đều dưới tầng 1 $90{,}26$; `feat1-huh.ipynb`). Notebook này giữ nguyên $W^+$ của `wplus_denseuav.ipynb` (cùng `vote_pose`, `dense_scores`, `describe`, `rot_match`, cùng ViT-B) và chỉ thay phần dữ liệu: một bản đồ liên tục thay cho các ô rời.

**Sắc thái của dữ liệu** (kiểm tra ngày 28/11/2026 trên metadata, EXIF và header GeoTIFF của bản Kaggle `hailong1610/uav-visloc-dataset`; Mục 2 in lại từ dữ liệu):

| Sắc thái | Bằng chứng | Cách xử lý ở đây |
|---|---|---|
| `height` là độ cao so với mực nước biển, không phải so với mặt đất | Yunnan 2313 m, Shandan 2573 m; mặt đất (DEM) 1937 m và 1795 m | độ cao trên mặt đất (AGL) = `height` trừ DEM (AWS Terrain Tiles, zoom 12, khoảng 30 m) tại **vị trí ước lượng**, không tại GPS thật |
| AGL thay đổi trong một chuyến | chuyến 05 (đồi): 15 % ảnh lệch hơn 20 % so với trung vị; 06, 11 có đoạn cất cánh, leo cao | tỉ lệ ảnh tính theo AGL của từng ảnh; bỏ ảnh có AGL (tại vị trí ước lượng) ngoài $[0{,}6;\,1{,}5]\times$ trung vị: 20 ảnh, cùng 6 ảnh của 06 nằm ngoài bản đồ |
| Không có thông số camera | EXIF bị xoá; hai cỡ ảnh: 3976×2652 (01 đến 04, 06, 08, 09, 11) và 3000×2000 (05, 07, 10); README chỉ nói "0,1 đến 0,2 m/px" | `K_CAM` = cạnh ngắn trên mặt đất / AGL, quét 8 giá trị từ 0,45 đến 1,2, chọn **từng chuyến, không dùng nhãn** theo số phiếu, như DenseUAV |
| Bản đồ là lưới kinh, vĩ độ | EPSG:4326, $2{,}682\cdot10^{-6}$ độ/px: 0,23 đến 0,27 m theo Đông, 0,297 m theo Bắc | ô vệ tinh cắt với hai tỉ lệ riêng nên pixel vuông theo mét |
| Bản đồ 09 gồm 4 file; `satellite_ coordinates_range.csv` (tên có dấu cách) không khớp với chúng | tie point trong header từng file | ghép theo tie point, không dùng file csv |
| Chuyến 07 không dùng được | bản đồ 3000×170 px (690 m × 50 m), csv không có cột tư thế, ngày bị hỏng | bỏ |
| Hướng bay | Phi1 và Phi2 lệch nhau trung vị 2 đến 21°; Phi1 lệch hướng chuyển động 1,5 đến 20° (dạt gió); không biết đỉnh ảnh có trùng mũi máy bay | coi như **chưa biết hướng**: dò bằng dịch quạt (chế độ unknown heading của $W^+$); Phi1 chỉ dùng để so sau |
| Ảnh nghiêng | pitch, roll p95 từ 2 đến 8°: tâm ảnh lệch khỏi điểm ngay dưới máy bay AGL·tan(góc nghiêng), tới vài chục mét | README định nghĩa lat/lon là tâm ảnh; Mục 5 kiểm tra sai số có tăng theo độ nghiêng không |
| Nhãn có nhiễu | README: bộ mẫu 2 GB gồm các ảnh "sai số toạ độ nhỏ nhất", tức bộ đầy đủ có sai số | báo ≤ 5, 10, 25, 50 m; ngưỡng chính **25 m, chốt trước khi chạy** |
| Ảnh liên tiếp chồng nhau | cách nhau 60 đến 130 m, mỗi ảnh phủ 200 đến 550 m | ngoài McNemar gộp (lạc quan vì các ảnh không độc lập) có bảng từng chuyến và sign test qua các chuyến |
| Khác thời điểm | bay 2016 đến 2023, ngày chụp ảnh vệ tinh không rõ | không kiểm soát được; xem `examples.png` |
| Số ảnh | README ghi 6742, thực có 6774 JPG, bằng số dòng csv | in ra |

**Giao thức** (như AIRS, tính theo "khung nhìn danh nghĩa" $V = 0{,}7\times$ AGL trung vị của chuyến, từ 200 đến 545 m): vị trí ước lượng (mất GPS) = vị trí thật dời $0{,}2V$ theo một hướng ngẫu nhiên có seed; vùng tìm là đĩa bán kính $V$ quanh nó (AIRS: 30 m và 150 m với khung nhìn 154 m). Bản đồ của một ảnh là các ô vệ tinh hướng Bắc, cạnh `K_CAM`·AGL trung vị, đặt trên lưới bước $\tfrac14$ cạnh, tâm nằm trong vùng tìm. Ảnh drone là hình vuông giữa ảnh (cạnh = cạnh ngắn), $224\times224$, như DenseUAV.

**Các dòng** (cùng ảnh, cùng bản đồ, cùng `K_CAM`):
- `F1 paper: one centre, north assumed`: bài báo nguyên trạng (một tâm gần tâm ảnh nhất, một phép khớp, quạt cố định theo bản đồ).
- `F1 paper: one centre, heading searched`: bài báo cộng dò hướng bằng dịch quạt (mốc `single` của AIRS khi không biết hướng).
- `F1 W+: vote`, `F1 W+: vote + dense`, `F1 W+: dense` như `wplus_denseuav.ipynb`; ở đây `dense` = mọi vị trí trên lưới 1 token trong vùng tìm × 32 hướng, 5 tư thế tốt nhất được tinh chỉnh như `vote + dense`.

**Không làm ở đây:** $W$ trên mặt nạ nhà (đã thất bại trên DenseUAV vì mạng Inria không chuyển được; VisLoc phần lớn là ruộng, sông, đồi); dùng Phi1 làm hướng biết trước (chỉ kiểm tra độ khớp); backbone khác (DINOv2).

**Settings:** Accelerator `GPU T4 x2`, Internet `On` (clone repo DenseUAV, tải ô DEM), Input: dataset `hailong1610/uav-visloc-dataset` (17,7 GB) và model `mutilationnqk/vitb-global`. *Save & Run All*. Không train. Lần chạy ngày 28/11/2026 mất 13 672 s (3,8 giờ), phần lớn là `dense` trên một GPU.

**Output** `/kaggle/working/visloc/`: `nuances.csv`, `by_k_cam.csv`, `summary.csv`, `by_flight.csv`, `heading.csv`, `per_query.csv`, `examples.png`.
'''),
('code', SETUP.replace('@OUT@', 'visloc')),
('markdown', r'''
## 1. Các khối của $W^+$, bản đồ liên tục, tự kiểm

Ô đầu chép nguyên từ `wplus_denseuav.ipynb` (`vote_pose`, `dense_scores`, `localize_one` và tự kiểm `selfcheck_wplus`).
''' + COMMON_MD + r'''
Ô thứ hai thêm `localize_visloc`: cùng các khối đó nhưng trên các ô vệ tinh quanh vị trí ước lượng thay cho các ô ứng viên của tầng 1.
- `single`, `single_north`: bài báo, tâm token gần tâm ảnh nhất lấy **một** tâm vệ tinh giống nhất (như `localize_paper` của `f1_paper_denseuav.ipynb`).
- `vote`, `vote_dense`: như `localize_one`.
- `dense`: mọi vị trí trên lưới bước 1 token vệ tinh trong vùng tìm × 32 hướng, chấm bằng `dense_scores`; 5 tư thế tốt nhất được tinh chỉnh đúng như `vote_dense`. Khác `vote_dense` duy nhất ở chỗ lấy giả thuyết từ đâu.
- Hướng trả về là phương vị của đỉnh ảnh, theo chiều kim đồng hồ từ hướng Bắc: một token cách tâm ảnh $o$ (cột, hàng) nhìn thấy điểm $C+\mathrm{Rot}_\psi o$ (Đông, Nam), nên đỉnh ảnh $(0,-1)$ chỉ về phương vị $\psi$.

**Tự kiểm** trên thế giới tổng hợp: vị trí ước lượng lệch 10 m, vùng tìm 40 m, hướng ngẫu nhiên. `vote_dense` và `dense` phải trong 5 m ở ít nhất 90 % ảnh, hướng của `vote_dense` lệch không quá một quạt.
'''),
('code', WPLUS_CORE),
('code', r'''
@torch.no_grad()
def localize_visloc(tq, maps, ppos, sp_q, sp_g, kq, lq, prior, search, dense=True):
    """Feature 1 and W+ for one drone image on a continuous map. tq (G*G, d) tokens of the drone centre square, sp_q
    metres per token; maps (n, G*G, d) tokens of north-up satellite tiles centred at ppos (n, 2) metres (east, south)
    near the prior position (2,), sp_g metres per token; kq, lq drone kernels and centres; search = radius (m) of the
    search disc. Positions (metres) of single (the paper: the centre nearest the image centre takes its one most similar
    map centre, heading by sector shift), single_north (the same, sectors in the map frame: the paper as is), vote,
    vote_dense, dense; headings (radians) are bearings of image-up, clockwise from north."""
    dr = describe(maps, KR).flatten(0, 1)
    P = (ppos[:, None] + (LR - G / 2) * sp_g).flatten(0, 1)
    dq, oq = describe(tq[None], kq)[0], (lq - G / 2) * sp_q
    sim, s = rot_match(dq, dr)
    hyps = vote_pose(oq, P, 1 - sim, s, rho=VOTE_RHO * sp_g)
    j, jn = int(sim[0].argmax()), int(rot_match(dq[:1], dr, 1)[0][0].argmax())
    out = dict(single=P[j] - rot(oq[0], torch.tensor(-float(s[0, j]) * DTH, device=P.device)), single_north=P[jn] - oq[0],
               vote=hyps[0][0], psi_vote=hyps[0][1], support=hyps[0][2], m=len(lq))
    if not dense:
        return out
    D, od = F.normalize(tq[INNER].float(), dim=1), (CT[INNER] - G / 2) * sp_q
    tiles = F.normalize(maps.float(), dim=2).transpose(1, 2).reshape(len(maps), -1, G, G)

    def refine(C, psi):
        """Best of the poses C (h, 2), psi (h,) moved by STEP satellite tokens and DPSI: position, heading, dense score."""
        Cp = (C[:, None, None] + STEP[None, :, None] * sp_g).expand(-1, -1, len(DPSI), -1).reshape(-1, 2)
        pp = (psi[:, None, None] + DPSI).expand(-1, len(STEP), -1).reshape(-1)
        sc = dense_scores(D, od, tiles, ppos, Cp, pp, sp_g)
        k = int(sc.argmax())
        return Cp[k], float(pp[k]), float(sc[k])

    out['vote_dense'], out['psi_vote_dense'], out['score_vote_dense'] = refine(
        torch.stack([h[0] for h in hyps]), torch.tensor([h[1] for h in hyps], device=P.device))
    r = torch.arange(-search, search + 1e-6, sp_g, device=P.device)
    g = torch.cartesian_prod(r, r)
    g = prior + g[g.norm(dim=1) <= search]
    Cg, pg = g.repeat_interleave(PSI_DENSE, 0), (torch.arange(PSI_DENSE, device=P.device) * 2 * math.pi / PSI_DENSE).repeat(len(g))
    top = dense_scores(D, od, tiles, ppos, Cg, pg, sp_g).topk(N_TOP).indices
    out['dense'], out['psi_dense'], out['score_dense'] = refine(Cg[top], pg[top])
    return out


def selfcheck_visloc(n=24):
    ppos, maps, view, sp_g = synthetic_world()
    sp_q = 80 / G  # H80, K_CAM = 1
    kq, lq = query_kernels(R_TOK * sp_g / sp_q)
    rng, err, dpsi = np.random.default_rng(1), {k: [] for k in ('single', 'vote', 'vote_dense', 'dense')}, []
    for i, psi, _ in synthetic_queries(ppos, n):
        a = rng.uniform(0, 2 * np.pi)
        prior = ppos[i] + 10 * torch.tensor([math.cos(a), math.sin(a)], device=DEV)
        c = torch.nonzero((ppos - prior).norm(dim=1) <= 40)[:, 0]
        r = localize_visloc(view(ppos[i], psi, sp_q), maps[c], ppos[c], sp_q, sp_g, kq, lq, prior, 40.0)
        for k in err:
            err[k].append(float((r[k] - ppos[i]).norm()))
        dpsi.append(abs((r['psi_vote_dense'] - psi + math.pi) % (2 * math.pi) - math.pi))
    ok = {k: float(np.mean(np.array(v) <= 5)) for k, v in err.items()}
    print(f'selfcheck_visloc: share within 5 m {ok}; vote + dense heading off by {np.degrees(np.median(dpsi)):.1f} deg '
          f'median, {np.degrees(max(dpsi)):.1f} deg max')
    assert min(ok['vote_dense'], ok['dense']) >= 0.9, ok
    assert max(dpsi) <= DTH, 'the vote + dense heading is more than one sector off: check the sign of psi'


selfcheck_visloc()
'''),
('markdown', r'''
## 2. Dữ liệu và các sắc thái của nó

- `flight`: bảng ảnh của một chuyến, toạ độ mét (Đông, Nam) quanh vị trí trung bình của chuyến (phép chiếu equirectangular; sai lệch tỉ lệ dưới 0,1 % trên vài km), vị trí ước lượng, độ cao mặt đất (DEM) và AGL tại vị trí ước lượng. Khung nhìn danh nghĩa $V$ của chuyến lấy từ AGL trung vị tại GPS thật: một hằng số của chuyến bay (độ cao bay theo kế hoạch), không phải nhãn của từng ảnh.
- `georef`, `load_map`: header GeoTIFF (tie point, cỡ pixel theo độ) và bản đồ của chuyến; nhiều file thì ghép theo tie point.
- `sat_tile`: ô vệ tinh hướng Bắc cạnh cho trước (mét) quanh một điểm, cắt trên lưới kinh vĩ với hai tỉ lệ Đông, Bắc riêng; bỏ ô ra ngoài bản đồ hoặc hơn 20 % đen. `tile_set`: mọi ô trên lưới bước $\tfrac14$ cạnh có tâm trong vùng tìm của một ảnh nào đó, rồi token ViT của chúng.
- `dem`: độ cao địa hình từ AWS Terrain Tiles (ảnh PNG "terrarium", không cần khoá), cần Internet.

Bảng `nuances.csv` in lại các sắc thái ở đầu notebook từ chính dữ liệu: số ảnh, cỡ ảnh, ngày bay, độ cao so với mặt biển, mặt đất, AGL, khoảng cách giữa hai ảnh liên tiếp, kích thước và cỡ pixel của bản đồ (Đông, Bắc), số ảnh nằm ngoài bản đồ hoặc ngoài dải AGL, độ nghiêng, độ lệch giữa Phi1, Phi2 và hướng chuyển động.
'''),
('code', r'''
import cv2, functools, io, urllib.request
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
Image.MAX_IMAGE_PIXELS = None  # the maps are up to 0.85 gigapixel

_csv = sorted(glob.glob(f'{INPUT}/**/satellite*coordinates_range.csv', recursive=True))  # its name has a space
assert _csv, f'UAV-VisLoc not found under {INPUT}: attach hailong1610/uav-visloc-dataset (Add Input). Attached: {os.listdir(INPUT)}'
ROOT = os.path.dirname(_csv[0])
EARTH_R = 6378137.0
DROP = {'07': 'map is a 3000 x 170 px strip (690 m x 50 m); the csv has no attitude and a garbled date'}
FLIGHTS = [f for f in sorted(os.listdir(ROOT)) if re.fullmatch(r'\d\d', f) and f not in DROP]
AGL_BAND = (0.6, 1.5)     # frames outside this band of the flight's median height above ground: take-off, climb, ridges
K0 = 0.7                  # nominal camera constant (README: 0.1-0.2 m/px at 390-780 m); sizes the prior and the search only
SEARCH, DRIFT = 1.0, 0.2  # search radius and prior drift in nominal views K0 x median AGL (AIRS: 150 m and 30 m, view 154 m)
print(f'{ROOT}: flights {FLIGHTS}; dropped {DROP}')


def flight(fl):
    """Frames of flight fl: csv columns, image path, (e, s) metres east-south about the flight's mean position, the prior
    (truth moved DRIFT nominal views in a seeded random direction), terrain and height above ground at the prior. geo:
    the local frame and the nominal view side V (K0 x the flight's median height above ground)."""
    d = pd.read_csv(f'{ROOT}/{fl}/{fl}.csv')
    d.columns = d.columns.str.strip()
    d['path'] = [f'{ROOT}/{fl}/drone/{n.strip()}' for n in d.filename]
    lat_c, lon_c = d.lat.mean(), d.lon.mean()
    ky = math.radians(1) * EARTH_R
    kx = ky * math.cos(math.radians(lat_c))
    d['e'], d['s'] = (d.lon - lon_c) * kx, (lat_c - d.lat) * ky
    view = K0 * float(np.median(d.height - dem(d.lat, d.lon)))  # the flight plan's height above ground
    a = np.random.default_rng(int(fl)).uniform(0, 2 * np.pi, len(d))
    d['pe'], d['ps'] = d.e + DRIFT * view * np.cos(a), d.s + DRIFT * view * np.sin(a)
    d['ground'] = dem(lat_c - d.ps / ky, lon_c + d.pe / kx)
    d['agl'] = d.height - d.ground
    return d, SimpleNamespace(lat_c=lat_c, lon_c=lon_c, kx=kx, ky=ky, view=view)


def georef(fl, geo):
    """Lazy GeoTIFF parts of the flight's map, their pixel offsets in the mosaic and its (H, W); sets geo.lon0, lat0
    (top-left corner) and dlon, dlat (degrees per px). Parts are placed by their own tie points."""
    parts = []
    for p in sorted(glob.glob(f'{ROOT}/{fl}/satellite*.tif')):
        im = Image.open(p)
        (dlon, dlat, _), tie = im.tag_v2[33550], im.tag_v2[33922]  # ModelPixelScale, ModelTiepoint
        parts.append((im, tie[3], tie[4], dlon, dlat))
    geo.lon0, geo.lat0 = min(q[1] for q in parts), max(q[2] for q in parts)
    geo.dlon, geo.dlat = parts[0][3], parts[0][4]
    assert all(abs(q[3] / geo.dlon - 1) < 1e-9 and abs(q[4] / geo.dlat - 1) < 1e-9 for q in parts), 'parts on different grids'
    off = [(round((q[1] - geo.lon0) / geo.dlon), round((geo.lat0 - q[2]) / geo.dlat)) for q in parts]
    shape = (max(r + q[0].height for (c, r), q in zip(off, parts)), max(c + q[0].width for (c, r), q in zip(off, parts)))
    return [q[0] for q in parts], off, shape


def load_map(fl, geo):
    """The flight's satellite raster (H, W, 3) uint8 on its EPSG:4326 grid, parts mosaicked."""
    ims, off, shape = georef(fl, geo)
    M = np.zeros((*shape, 3), np.uint8)
    for im, (c, r) in zip(ims, off):
        M[r:r + im.height, c:c + im.width] = np.asarray(im if im.mode == 'RGB' else im.convert('RGB'))
        im.close()
    return M


def to_px(geo, e, s):
    """Raster (col, row), pixel-corner convention, of ground points (e, s) metres."""
    return (geo.lon_c + e / geo.kx - geo.lon0) / geo.dlon, (geo.lat0 - geo.lat_c + s / geo.ky) / geo.dlat


def sat_tile(M, geo, e, s, side, size=224):
    """North-up tile of side metres centred at (e, s): separate east and north scales make its pixels square. None if it
    leaves the raster or is more than 20 % no-data (black)."""
    (x0, x1), (y0, y1) = (np.rint(v).astype(int) for v in to_px(geo, np.array([e - side / 2, e + side / 2]),
                                                                  np.array([s - side / 2, s + side / 2])))
    if x0 < 0 or y0 < 0 or x1 > M.shape[1] or y1 > M.shape[0]:
        return None
    t = cv2.resize(M[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    return None if (t.max(2) == 0).mean() > 0.2 else t


def tile_set(M, geo, priors, radius, side):
    """Satellite tiles of side metres on the lattice of side / 4 through the origin, every one whose centre lies within
    radius of a prior: (centres (n, 2) metres, tokens (n, G*G, d) fp16 on the CPU)."""
    st = side / 4
    lo, hi = np.floor((priors.min(0) - radius) / st), np.ceil((priors.max(0) + radius) / st)
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)), -1).reshape(-1, 2) * st
    g = g[cKDTree(priors).query(g, distance_upper_bound=radius)[0] <= radius]
    with ThreadPool(os.cpu_count()) as pool:  # cv2 releases the GIL
        ims = pool.map(lambda c: sat_tile(M, geo, c[0], c[1], side), g)
    ok = [i for i, t in enumerate(ims) if t is not None]
    assert ok, 'no satellite tile inside the map'
    return g[ok], run2(tokens, torch.from_numpy(np.stack([ims[i] for i in ok])).permute(0, 3, 1, 2), 64)


def sat_view(M, geo, C, psi, side, size=224):
    """The map as the drone centre square would show it from pose (C metres, psi = bearing of image-up): size px."""
    o = ((np.arange(size) + 0.5) / size - 0.5) * side
    ox, oy = np.meshgrid(o, o)
    cx, cy = to_px(geo, C[0] + math.cos(psi) * ox - math.sin(psi) * oy, C[1] + math.sin(psi) * ox + math.cos(psi) * oy)
    x0, y0 = max(int(cx.min()) - 1, 0), max(int(cy.min()) - 1, 0)
    w = M[y0:max(int(cy.max()) + 2, y0 + 1), x0:max(int(cx.max()) + 2, x0 + 1)]
    f = max(1, int(side / size / 0.3))  # shrink the window first: remap has no area filter
    w = cv2.resize(w, (max(1, w.shape[1] // f), max(1, w.shape[0] // f)), interpolation=cv2.INTER_AREA)
    return cv2.remap(w, ((cx - x0) / f - 0.5).astype(np.float32), ((cy - y0) / f - 0.5).astype(np.float32), cv2.INTER_LINEAR)


def load(p, size=224):
    """Centre square (side = short side) resized to size x size, uint8 HWC (as the DenseUAV notebooks)."""
    im = Image.open(p)
    im.draft('RGB', (size, size))  # JPEG: decode at the smallest scale that still covers size
    im = im.convert('RGB')
    s = min(im.size)
    l, t = (im.width - s) / 2, (im.height - s) / 2
    return np.asarray(im.resize((size, size), Image.BICUBIC, box=(l, t, l + s, t + s)))


def load_all(paths, fn):
    with ThreadPool(os.cpu_count()) as pool:  # PIL releases the GIL while decoding
        return torch.from_numpy(np.stack(pool.map(fn, paths))).permute(0, 3, 1, 2)
'''),
('code', r'''
DEM_Z, _DEM = 12, {}


def dem(lat, lon):
    """Terrain height (m) at every (lat, lon): AWS Terrain Tiles (terrarium PNG, zoom 12, about 30 m; SRTM over China),
    nearest pixel. Needs Internet On."""
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    n = 2 ** DEM_Z
    x, y = (lon + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n
    out = np.empty(len(x))
    for i, (u, v) in enumerate(zip(x, y)):
        k = (int(u), int(v))
        if k not in _DEM:
            url = f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{DEM_Z}/{k[0]}/{k[1]}.png'
            a = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=60).read())).convert('RGB'), np.float64)
            _DEM[k] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        out[i] = _DEM[k][min(int(v % 1 * 256), 255), min(int(u % 1 * 256), 255)]
    return out
'''),
('code', r'''
circ = lambda a: (np.asarray(a, np.float64) + 180) % 360 - 180  # degrees wrapped to [-180, 180)
NU = []
for fl in FLIGHTS:
    d, geo = flight(fl)
    ims, off, shape = georef(fl, geo)
    cx, cy = to_px(geo, d.e.to_numpy(), d.s.to_numpy())
    r = d.agl / d.agl.median()
    de, ds = np.diff(d.e), np.diff(d.s)
    NU.append({'flight': fl, 'frames': len(d), 'image px': 'x'.join(map(str, Image.open(d.path[0]).size)),
               'date': str(d.date.iloc[0]).strip()[:10], 'height median (m above sea)': d.height.median(),
               'ground median (m, DEM)': d.ground.median(), 'AGL p5': d.agl.quantile(.05), 'AGL median': d.agl.median(),
               'AGL p95': d.agl.quantile(.95), 'outside AGL band': int(((r < AGL_BAND[0]) | (r > AGL_BAND[1])).sum()),
               'outside map': int(((cx < 0) | (cy < 0) | (cx >= shape[1]) | (cy >= shape[0])).sum()),
               'spacing median (m)': np.median(np.hypot(de, ds)), 'view V (m)': geo.view, 'search (m)': SEARCH * geo.view,
               'drift (m)': DRIFT * geo.view, 'map parts': len(ims), 'map px': f'{shape[1]}x{shape[0]}',
               'map m/px E': geo.dlon * geo.kx, 'map m/px N': geo.dlat * geo.ky,
               '|pitch| p95': d.Omega.abs().quantile(.95), '|roll| p95': d.Kappa.abs().quantile(.95),
               '|Phi1 - Phi2| median': np.median(np.abs(circ(d.Phi1 - d.Phi2))),
               '|motion - Phi1| median': np.median(np.abs(circ(np.degrees(np.arctan2(de, -ds)) - d.Phi1[1:])))})
    for im in ims:
        im.close()
NU = pd.DataFrame(NU).set_index('flight')
NU.to_csv(f'{OUT}/nuances.csv')
pd.set_option('display.width', 250)
display(NU.round(2).T)
print(f'{NU.frames.sum()} frames in the kept flights (README: 6742 in all 11)')
'''),
('markdown', r'''
## 3. ViT-B của DenseUAV (chỉ dùng patch token)

Chép nguyên phần nạp mô hình của `wplus_denseuav.ipynb`; ở đây không có tầng 1 (không có gallery), `tokens` là mật độ hình dạng như trên DenseUAV.
'''),
('code', VIT),
('markdown', r'''
## 4. Chọn `K_CAM` từng chuyến rồi định vị mọi ảnh

Với mỗi chuyến (bản đồ nạp một lần):
1. Bỏ ảnh nằm ngoài bản đồ và ảnh có AGL ngoài dải; token của hình vuông giữa mọi ảnh còn lại.
2. **Chọn `K_CAM` không dùng nhãn** trên 60 ảnh trải đều theo chuyến: với mỗi `K_CAM`, các ô vệ tinh có cạnh `K_CAM`·AGL trung vị (nên token vệ tinh và token drone cùng cỡ, mỗi ảnh có khoảng 64 tâm bỏ phiếu); lấy `K_CAM` có số phiếu trung bình của cụm thắng lớn nhất, như DenseUAV. Sai số của `vote` và `single` theo từng `K_CAM` chỉ được ghi lại để xem độ nhạy (`by_k_cam.csv`), không dùng để chọn.
3. Định vị mọi ảnh ở `K_CAM` đã chọn: năm dòng của Mục 1. Ảnh drone có `K_CAM`·AGL mét (AGL của chính nó), ô vệ tinh `K_CAM`·AGL trung vị, nên bán kính đĩa drone là $R\cdot$AGL trung vị / AGL token (làm tròn 0,05 token để dùng lại kernel).
4. Một ảnh mỗi chuyến (ảnh đầu của tập chọn `K_CAM`, không chọn theo kết quả) cho `examples.png`: ảnh drone, bản đồ tại vị trí thật quay theo Phi1, và quay theo hướng $W^+$ tìm được.
'''),
('code', r'''
K_CAMS = tuple(np.round(np.geomspace(0.45, 1.2, 8), 2))  # ground short side / AGL: unpublished, chosen per flight without labels
N_CAL = 60                                                # frames per flight that choose K_CAM
METHODS = ('single_north', 'single', 'vote', 'vote_dense', 'dense')


@functools.lru_cache(maxsize=None)
def qk(r):
    """Drone kernels and centres for a disc of r drone tokens (callers round r to 0.05)."""
    return query_kernels(r)


def localize_all(q, Tq, M, geo, idx, K, dense):
    """Feature 1 and W+ for frames idx of the flight table q at camera constant K: satellite tiles of K x median AGL
    metres around the priors; a drone image covers K x its own AGL. One dict per frame (None: no tile in its disc)."""
    agl_med = float(q.agl.median())
    side, radius = K * agl_med, SEARCH * geo.view
    pri = q[['pe', 'ps']].to_numpy()
    cpos, TM = tile_set(M, geo, pri[idx], radius, side)
    tree, out = cKDTree(cpos), []
    for i in idx:
        c = np.array(tree.query_ball_point(pri[i], radius), dtype=np.int64)
        if len(c) == 0:
            out.append(None)
            continue
        ratio = agl_med / q.agl[i]
        kq, lq = qk(round(R_TOK * ratio / 0.05) * 0.05)  # simplification: disc radius rounded to 0.05 tokens (<= 2.5 %) to reuse kernels
        out.append(localize_visloc(Tq[i].to(DEV), TM[torch.from_numpy(c)].to(DEV), torch.from_numpy(cpos[c]).float().to(DEV),
                                   side / ratio / G, side / G, kq, lq, torch.from_numpy(pri[i]).float().to(DEV), radius, dense))
    return out


err_of = lambda r, t, k: np.inf if r is None else float(np.hypot(*(r[k].cpu().numpy() - t)))
ROWS, CAL, PANELS, t0 = [], [], [], time.time()
for fl in FLIGHTS:
    d, geo = flight(fl)
    M = load_map(fl, geo)
    cx, cy = to_px(geo, d.e.to_numpy(), d.s.to_numpy())
    r = d.agl / d.agl.median()
    q = d[(cx >= 0) & (cy >= 0) & (cx < M.shape[1]) & (cy < M.shape[0]) & (r >= AGL_BAND[0]) & (r <= AGL_BAND[1])]
    q = q.reset_index(drop=True)
    X = load_all(q.path, load)
    Tq, truth = run2(tokens, X, 64), q[['e', 's']].to_numpy()
    cal = np.unique(np.linspace(0, len(q) - 1, N_CAL).round().astype(int))
    for K in K_CAMS:
        for i, r in zip(cal, localize_all(q, Tq, M, geo, cal, K, False)):
            CAL.append(dict(flight=fl, K_CAM=K, frame=q.filename[i], support=np.nan if r is None else r['support'],
                            m=np.nan if r is None else r['m'], **{f'err {k}': err_of(r, truth[i], k) for k in ('single', 'vote')}))
    sup = pd.DataFrame(CAL).query('flight == @fl').groupby('K_CAM').support.mean()
    K = float(sup.idxmax())
    res = localize_all(q, Tq, M, geo, np.arange(len(q)), K, True)
    for i, r in enumerate(res):
        ROWS.append(dict(flight=fl, frame=q.filename[i], K_CAM=K, agl=q.agl[i], Phi1=q.Phi1[i], Phi2=q.Phi2[i],
                         pitch=q.Omega[i], roll=q.Kappa[i], answered=r is not None,
                         **({} if r is None else dict(support=r['support'], m=r['m'], psi_vote=np.degrees(r['psi_vote']),
                                                      psi_vote_dense=np.degrees(r['psi_vote_dense']), score_vote_dense=r['score_vote_dense'],
                                                      psi_dense=np.degrees(r['psi_dense']), score_dense=r['score_dense'])),
                         **{f'err {k}': err_of(r, truth[i], k) for k in METHODS}))
    i = cal[0]
    if res[i] is not None:
        PANELS.append((fl, X[i].permute(1, 2, 0).numpy(), sat_view(M, geo, truth[i], math.radians(q.Phi1[i]), K * q.agl[i]),
                       sat_view(M, geo, truth[i], res[i]['psi_vote_dense'], K * q.agl[i]), err_of(res[i], truth[i], 'vote_dense')))
    print(f'{fl}: {len(q)}/{len(d)} frames, K_CAM {K} (mean support {sup.round(1).to_dict()}), '
          f'{time.time() - t0:.0f} s', flush=True)
    del M, X, Tq
'''),
('markdown', r'''
## 5. Kết quả

- `summary`: năm dòng trên mọi ảnh của mọi chuyến. `err <= t m` = tỉ lệ ảnh có vị trí ước lượng cách tâm ảnh thật không quá $t$ m (ảnh không có câu trả lời tính là sai); McNemar chính xác ở **ngưỡng chính 25 m** so với `F1 paper: one centre, heading searched` (cột `vs single`) và với `F1 W+: vote + dense` (cột `vs vote_dense`). Các ảnh liên tiếp chồng nhau nên $p$ của phép thử gộp là lạc quan.
- `by_flight`: tỉ lệ ≤ 25 m từng chuyến; sign test qua các chuyến (mỗi chuyến một vùng, độc lập) cho `vote + dense` so với bài báo có dò hướng.
- `by_k_cam`: trên 60 ảnh chọn `K_CAM` của mỗi chuyến: số phiếu, số tâm bỏ phiếu, tỉ lệ ≤ 25 m của `vote` và `single` theo từng `K_CAM` (cột `chosen` là giá trị đã chọn không dùng nhãn, không phải giá trị tốt nhất).
- `heading`: trên các ảnh `vote + dense` định vị được (≤ 25 m), trung bình và độ lệch chuẩn vòng của (hướng tìm được − Phi1) và (− Phi2). Độ lệch chuẩn nhỏ nghĩa là có thể dùng Phi1 cộng một hằng số lắp camera làm hướng biết trước.
- Độ nghiêng: AGL·tan(góc nghiêng) có tương quan với sai số không (Spearman), và sai số trung vị theo ba nhóm độ nghiêng.
'''),
('code', r'''
R = pd.DataFrame(ROWS)
R.to_csv(f'{OUT}/per_query.csv', index=False)
NAMES = {'single_north': 'F1 paper: one centre, north assumed', 'single': 'F1 paper: one centre, heading searched',
         'vote': 'F1 W+: vote', 'vote_dense': 'F1 W+: vote + dense', 'dense': 'F1 W+: dense'}
THR, PRIMARY = (5, 10, 25, 50), 25  # metres; the primary threshold was fixed before the run


def mcnemar(new, ref):
    """Exact McNemar: (lost, gained, two-sided p) of per-query hits new against ref."""
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    return b, c, binomtest(c, b + c).pvalue if b + c else 1.0


hit = {k: R[f'err {k}'].to_numpy() <= PRIMARY for k in NAMES}
SUM = {}
for k, name in NAMES.items():
    e = R[f'err {k}'].to_numpy()
    SUM[name] = {**{f'err <= {t} m': 100 * (e <= t).mean() for t in THR}, 'median err (m)': np.median(e)}
    for ref in ('single', 'vote_dense'):
        SUM[name].update(zip((f'lost vs {ref}', f'gained vs {ref}', f'p vs {ref}'), mcnemar(hit[k], hit[ref])))
SUM = pd.DataFrame.from_dict(SUM, orient='index')
SUM.to_csv(f'{OUT}/summary.csv')
print(f'{len(R)} frames of {R.flight.nunique()} flights, answered {100 * R.answered.mean():.2f} %')
display(SUM.round(4))

BYF = pd.DataFrame.from_dict({fl: {'frames': len(g), 'K_CAM': g.K_CAM.iloc[0], 'AGL median': g.agl.median(),
                                    **{f'{NAMES[k]} <= {PRIMARY} m': 100 * (g[f'err {k}'] <= PRIMARY).mean() for k in NAMES},
                                    'median err vote + dense (m)': g['err vote_dense'].median()}
                               for fl, g in R.groupby('flight')}, orient='index')
BYF = BYF.join(NU[['date', 'image px', 'view V (m)']])
BYF.to_csv(f'{OUT}/by_flight.csv')
display(BYF.round(2))
a, b = (BYF[f'{NAMES[k]} <= {PRIMARY} m'].astype(float) for k in ('vote_dense', 'single'))
print(f'flights where W+ vote + dense beats the paper (heading searched) at {PRIMARY} m: {(a > b).sum()} of {len(BYF)}, '
      f'worse on {(a < b).sum()}; sign test p = {binomtest(int((a > b).sum()), int((a != b).sum())).pvalue if (a != b).any() else 1.0:.3g}')

CF = pd.DataFrame(CAL)
BYK = CF.groupby(['flight', 'K_CAM']).agg(support=('support', 'mean'), voters=('m', 'mean'),
                                          vote_25=('err vote', lambda e: 100 * (e <= PRIMARY).mean()),
                                          single_25=('err single', lambda e: 100 * (e <= PRIMARY).mean()))
BYK['chosen'] = [K == BYF.K_CAM[fl] for fl, K in BYK.index]
BYK.to_csv(f'{OUT}/by_k_cam.csv')
display(BYK.round(2).unstack('K_CAM')[['support', 'vote_25']])


def circ_stats(a):
    """Circular mean and circular standard deviation (degrees) of angles a (degrees)."""
    z = np.exp(1j * np.radians(np.asarray(a, np.float64))).mean()
    return np.degrees(np.angle(z)), np.degrees(np.sqrt(-2 * np.log(max(abs(z), 1e-12))))


ok = R[R['err vote_dense'] <= PRIMARY]
HD = pd.DataFrame.from_dict({fl: {'frames <= 25 m': len(g),
                                   **dict(zip(('psi - Phi1 mean', 'psi - Phi1 circ std'), circ_stats(g.psi_vote_dense - g.Phi1))),
                                   **dict(zip(('psi - Phi2 mean', 'psi - Phi2 circ std'), circ_stats(g.psi_vote_dense - g.Phi2)))}
                              for fl, g in ok.groupby('flight')}, orient='index')
HD.to_csv(f'{OUT}/heading.csv')
display(HD.round(1))

R['tilt offset (m)'] = R.agl * np.tan(np.radians(np.hypot(R.pitch, R.roll)))
near = R[R['err vote_dense'] <= 100]
print(f"AGL x tan(tilt): median {R['tilt offset (m)'].median():.1f} m, p95 {R['tilt offset (m)'].quantile(.95):.1f} m")
if len(near) > 30:
    rho, p = spearmanr(near['tilt offset (m)'], near['err vote_dense'])
    print(f'Spearman with the vote + dense error (frames within 100 m, n = {len(near)}): rho {rho:.3f}, p {p:.2g}')
    display(near.groupby(pd.qcut(near['tilt offset (m)'], 3, duplicates='drop'), observed=True)['err vote_dense'].median()
            .rename('median err (m)'))

import matplotlib.pyplot as plt
fig, ax = plt.subplots(len(PANELS), 3, figsize=(9, 3 * len(PANELS)), squeeze=False)
for row, (fl, drone, by_phi, by_psi, e) in zip(ax, PANELS):
    for a_, im, title in zip(row, (drone, by_phi, by_psi), (f'{fl}: drone centre square', 'map at truth, image-up = Phi1',
                                                            f'map at truth, W+ heading (err {e:.0f} m)')):
        a_.imshow(im)
        a_.set_title(title, fontsize=8)
        a_.axis('off')
fig.tight_layout()
fig.savefig(f'{OUT}/examples.png', dpi=80)
plt.show()
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Đọc kết quả (viết trước khi chạy, chưa có số)

| Kết quả | Kết luận |
|---|---|
| `F1 W+: vote + dense` hơn `F1 paper: one centre, heading searched` ở 25 m với $p<0{,}05$, và thắng ở đa số chuyến (sign test) | Phần nâng cấp của Feature 1 chuyển được sang ảnh UAV thật, như AIRS ($50{,}9\to93{,}8\%$ khi không biết hướng) và DenseUAV. |
| `F1 paper: one centre, north assumed` gần 0 | Đúng như dự đoán: chuyến bay thật có hướng tuỳ ý, bài báo nguyên trạng cần biết hướng (AIRS: $3{,}4\%$). |
| `err <= 5 m` thấp nhưng `err <= 25 m` cao | Độ mịn bị chặn bởi cỡ token ($V/14$, từ 15 đến 40 m; tinh chỉnh $\pm\tfrac12$ token) và bởi nhiễu nhãn, độ nghiêng. Không so trực tiếp với 5 m của AIRS. |
| $W^+$ thấp ở `K_CAM` đã chọn nhưng `by_k_cam` có một `K_CAM` cao hơn hẳn | Tiêu chí số phiếu chọn sai tỉ lệ; báo riêng con số chọn bằng nhãn là con số chọn trên tập test. |
| $W^+$ thấp ở mọi `K_CAM` | Token ViT-B học ở 80 đến 100 m không chuyển được lên 300 đến 800 m. Thử cắt hình vuông giữa nhỏ hơn (khoảng 100 m trên mặt đất, cỡ DenseUAV) hoặc backbone khác. |
| `dense` ngang `vote + dense` | Như AIRS (98,6 so với 99,1) và DenseUAV: kiểm chứng dày gánh phần lớn, bỏ phiếu thu hẹp vùng cần kiểm. |
| Độ lệch chuẩn vòng của (hướng − Phi1) nhỏ (dưới 10°) | Phi1 cộng hằng số lắp camera (cột trung bình) dùng được làm hướng biết trước: chạy lại với hướng đã biết. |
| Spearman giữa sai số và AGL·tan(độ nghiêng) dương, $p$ nhỏ | Nhãn lat/lon là điểm dưới máy bay, không phải tâm ảnh (hoặc ngược lại): cần hiệu chỉnh bằng tư thế trước khi đọc ngưỡng 5 và 10 m. |
| Chuyến 05, 06 (đồi núi) kém hơn | Địa hình: AGL đổi trong khung nhìn và phối cảnh; bản đồ trực giao còn ảnh drone thì không. |

**Giới hạn.** Một checkpoint ViT-B (học trên DenseUAV); lưới token $14\times14$ trên cả khung nhìn; một vị trí ước lượng (một seed) mỗi ảnh; DEM 30 m và lệch datum giữa độ cao GNSS và DEM được hấp thụ một phần bởi `K_CAM` của từng chuyến; giả sử ảnh drone chụp thẳng đứng (méo phối cảnh, méo ống kính bỏ qua); kiểm chứng dày đọc một ô vệ tinh cho mỗi tư thế; `K_CAM` chọn trên 60 ảnh mỗi chuyến.
'''),
]


def pick(cells, needle):
    """The one cell (type, source) of `cells` whose source contains needle."""
    hit = [c for c in cells if needle in c[1]]
    assert len(hit) == 1, (needle, len(hit))
    return hit[0]


def sub(s, old, new):
    """s with old replaced by new, old occurring exactly once."""
    assert s.count(old) == 1, old
    return s.replace(old, new)


# ------------------------------------------------------------------ UAV-VisLoc with the heading known from the IMU (Phi1)
VISLOC_KNOWN = [
('markdown', r'''
# $W$ và $W^+$ trên UAV-VisLoc khi biết hướng bay từ IMU (Phi1) (Kaggle GPU T4 ×2)

**Lần chạy trước** (`wplus_visloc.ipynb`, bản chạy `Downloads\test3432.ipynb`, 28/11/2026) coi hướng bay là chưa biết. Trong 25 m: bài báo có dò hướng $25{,}3\%$, $W^+$ vote + dense $27{,}9\%$ (+653 / −476, $p=1{,}5\cdot10^{-7}$; thắng 8/10 chuyến, sign test $p=0{,}109$); sai số trung vị khoảng 47 m, so với 64,7 m nếu chỉ báo vị trí ước lượng. Bảng `heading` của lần đó cho thấy hướng $W^+$ tìm được trừ Phi1 có trung bình vòng trong 4° ở 8/10 chuyến: đỉnh ảnh chỉ đúng hướng Phi1, không có độ lệch lắp camera. Vậy Phi1 dùng được làm hướng biết trước, đúng giả thiết của bài báo (hướng bay đã biết). Trên AIRS, biết hướng nâng $W^+$ từ $93{,}8$ lên $99{,}1\%$.

**Notebook này** giữ nguyên mọi thứ của `wplus_visloc.ipynb` (cùng ảnh, cùng vị trí ước lượng có seed, cùng bản đồ, cùng ViT-B, cùng lưới `K_CAM` chọn không nhãn, cùng ngưỡng chính 25 m) và chỉ đổi phần hướng:
- $W$ của ảnh drone lấy trên các quạt **quay theo Phi1** (`turned_kernels`), nên quạt của ảnh trùng quạt của bản đồ; so khớp không dịch quạt.
- Phiếu chỉ theo vị trí. Kiểm chứng dày giữ hướng Phi1 và chỉ tinh chỉnh $\pm\tfrac12$ quạt ($\pm11{,}25^\circ$) cho sai số của IMU; `dense` = mọi vị trí trên lưới 1 token × hướng Phi1, rồi tinh chỉnh như `vote + dense`.
- Phi1 được chọn trước (README: Phi1 tin cậy hơn Phi2). Không đổi sang Phi2 cho chuyến 01 dù lần trước Phi2 khớp hơn ở đó: chọn theo kết quả là chọn trên tập test.

**Các dòng:** `F1 paper: one centre, heading Phi1` (bài báo đúng như thiết kế), `F1 W+: vote / vote + dense / dense, heading Phi1`, và `prior only` (chỉ báo vị trí ước lượng). Nếu gắn output của `wplus_visloc.ipynb` (thư mục `visloc/`), ô cuối so cặp từng ảnh với lần chạy chưa biết hướng: McNemar chính xác ở 25 m và sign test qua các chuyến.

**Settings:** như `wplus_visloc.ipynb` (Accelerator `GPU T4 x2`, Internet `On`, dataset `hailong1610/uav-visloc-dataset`, model `mutilationnqk/vitb-global`) và nên thêm output của lần chạy `wplus_visloc.ipynb` làm input. Thời gian chưa đo; ngắn hơn lần trước (3,8 giờ) vì `dense` thử 1 hướng thay vì 32 và phiếu không dịch quạt.

**Output** `/kaggle/working/visloc_known/`: như lần trước, thêm `paired_unknown_heading.csv`.
'''),
('code', SETUP.replace('@OUT@', 'visloc_known')),
('markdown', r'''
## 1. Các khối của $W^+$, quạt quay theo hướng đã biết, tự kiểm

Ô đầu chép nguyên từ `wplus_denseuav.ipynb` (`vote_pose`, `dense_scores`, tự kiểm `selfcheck_wplus`).

- `turned_kernels(R, turn)`: như `disc_kernels` ($f=1$) nhưng mọi quạt quay một góc `turn`. Một token cách tâm ảnh $o$ nhìn thấy điểm mặt đất $C+\mathrm{Rot}_\psi o$, tức góc trên mặt đất = góc trong ảnh $+\,\psi$; nên với `turn` $=\psi$, ô $(k,j)$ của ảnh drone phủ đúng vành $k$, quạt $j$ của bản đồ.
- `localize_known(psi0, ...)`: `localize_visloc` của `wplus_visloc.ipynb` khi biết hướng $\psi_0$ = Phi1. `single`: tâm gần tâm ảnh nhất lấy một tâm vệ tinh giống nhất, $C=P_j-\mathrm{Rot}_{\psi_0}o_0$ (bài báo). `vote`: mỗi tâm bỏ phiếu $C=P_j-\mathrm{Rot}_{\psi_0}o_i$, cụm theo vị trí. `vote_dense`, `dense`: như trước, hướng cố định $\psi_0$, tinh chỉnh $\pm\tfrac12$ quạt.

**Tự kiểm.** `turned_kernels(R, 0)` phải trùng `disc_kernels`. Trên thế giới tổng hợp với hướng đúng: `vote`, `vote_dense`, `dense` trong 5 m ở ít nhất 90 % ảnh. Với hướng đổi dấu ($-\psi$): `vote` và `vote_dense` phải hỏng ở hơn một nửa số ảnh, tức hướng thực sự đi vào $W$ và vào độ lệch của phiếu (bắt sai dấu của phép quay quạt). `single` không bị kiểm ở đây: tâm của nó chỉ cách tâm ảnh khoảng nửa token nên hướng sai gần như không dời vị trí của nó.
'''),
('code', WPLUS_CORE),
('code', r'''
def turned_kernels(R, turn, n_r=N_R, n_t=N_T, ss=16):
    """disc_kernels (f = 1) on lattice(R) with every sector turned by `turn` radians, on the GPU. A drone offset o lies at
    ground angle angle(o) + turn when image-up has bearing turn, so cell kj covers ring k, sector j of the map frame.
    Returns (kernels (m, n_r * n_t, G*G), centres (m, 2))."""
    lq = lattice(R)
    t = (torch.arange(G * ss, device=DEV, dtype=torch.float64) + 0.5) / ss
    y, x = (u.flatten() for u in torch.meshgrid(t, t, indexing='ij'))
    i = torch.arange(G * ss, device=DEV) // ss
    pix = (i[:, None] * G + i[None, :]).flatten()
    c = lq.double()
    dx, dy = x[None] - c[:, :1], y[None] - c[:, 1:]
    r = torch.sqrt(dx ** 2 + dy ** 2) / R
    ring = (r * n_r).long().clamp(max=n_r - 1)
    sec = (((torch.atan2(dy, dx) + turn + math.pi / n_t) % (2 * math.pi)) / (2 * math.pi) * n_t).long().clamp(max=n_t - 1)
    A = torch.zeros(len(lq), n_r * n_t * G * G, device=DEV, dtype=torch.float64)
    A.scatter_add_(1, (ring * n_t + sec) * G * G + pix, (r < 1).double())
    A = A.view(len(lq), n_r * n_t, G * G)
    return (A / A.sum(2, keepdim=True).clamp_min(1e-12)).float(), lq


@torch.no_grad()
def localize_known(psi0, tq, maps, ppos, sp_q, sp_g, kq, lq, prior, search, dense=True):
    """localize_visloc with the heading known: image-up has bearing psi0 (radians; the IMU yaw Phi1). Drone W on sectors
    turned by psi0 (the map frame), matched without sector shifts; votes on position only; dense poses keep psi0 and the
    refinement turns at most half a sector. kq, lq (the unturned kernels of the caller) are not used."""
    kt, lq = turned_kernels(round(R_TOK * sp_g / sp_q / 0.05) * 0.05, psi0)
    dr = describe(maps, KR).flatten(0, 1)
    P = (ppos[:, None] + (LR - G / 2) * sp_g).flatten(0, 1)
    dq, oq = describe(tq[None], kt)[0], rot((lq - G / 2) * sp_q, torch.tensor(psi0, device=DEV))  # oq: ground offsets
    sim, s = rot_match(dq, dr, 1)
    hyps = vote_pose(oq, P, 1 - sim, s, rho=VOTE_RHO * sp_g)  # s = 0: every vote keeps the heading psi0
    out = dict(single=P[int(sim[0].argmax())] - oq[0], vote=hyps[0][0], psi_vote=psi0, support=hyps[0][2], m=len(lq))
    if not dense:
        return out
    D, od = F.normalize(tq[INNER].float(), dim=1), (CT[INNER] - G / 2) * sp_q
    tiles = F.normalize(maps.float(), dim=2).transpose(1, 2).reshape(len(maps), -1, G, G)

    def refine(C):
        """Best of the positions C (h, 2) moved by STEP satellite tokens, heading psi0 turned by DPSI: position, heading, score."""
        Cp = (C[:, None, None] + STEP[None, :, None] * sp_g).expand(-1, -1, len(DPSI), -1).reshape(-1, 2)
        pp = (psi0 + DPSI).repeat(len(C) * len(STEP))
        sc = dense_scores(D, od, tiles, ppos, Cp, pp, sp_g)
        k = int(sc.argmax())
        return Cp[k], float(pp[k]), float(sc[k])

    out['vote_dense'], out['psi_vote_dense'], out['score_vote_dense'] = refine(torch.stack([h[0] for h in hyps]))
    r = torch.arange(-search, search + 1e-6, sp_g, device=DEV)
    g = torch.cartesian_prod(r, r)
    g = prior + g[g.norm(dim=1) <= search]
    top = dense_scores(D, od, tiles, ppos, g, torch.full((len(g),), psi0, device=DEV), sp_g).topk(min(N_TOP, len(g))).indices
    out['dense'], out['psi_dense'], out['score_dense'] = refine(g[top])
    return out


def selfcheck_known(n=24):
    for R in (2.0, 3.0, 4.5):
        d = float((turned_kernels(R, 0.0)[0] - query_kernels(R)[0]).abs().max())
        assert d < 1e-4, f'turned_kernels(R, 0) differs from disc_kernels by {d}'
    ppos, maps, view, sp_g = synthetic_world()
    sp_q = 80 / G  # H80, K_CAM = 1
    for sign in (1, -1):
        rng, err = np.random.default_rng(1), {k: [] for k in ('single', 'vote', 'vote_dense', 'dense')}
        for i, psi, _ in synthetic_queries(ppos, n):
            a = rng.uniform(0, 2 * np.pi)
            prior = ppos[i] + 10 * torch.tensor([math.cos(a), math.sin(a)], device=DEV)
            c = torch.nonzero((ppos - prior).norm(dim=1) <= 40)[:, 0]
            r = localize_known(sign * psi, view(ppos[i], psi, sp_q), maps[c], ppos[c], sp_q, sp_g, None, None, prior, 40.0)
            for k in err:
                err[k].append(float((r[k] - ppos[i]).norm()))
        ok = {k: float(np.mean(np.array(v) <= 5)) for k, v in err.items()}
        print(f'selfcheck_known, heading {"right" if sign == 1 else "sign flipped"}: share within 5 m {ok}')
        if sign == 1:
            assert min(ok['vote'], ok['vote_dense'], ok['dense']) >= 0.9, ok
        else:
            # single is left out: its centre is about half a token from the image centre, so the heading barely moves it
            assert max(ok['vote'], ok['vote_dense']) < 0.5, 'a flipped heading still localises: check the sector turn'


selfcheck_known()
'''),
pick(VISLOC, '## 2. Dữ liệu'),
pick(VISLOC, 'def flight(fl)'),
pick(VISLOC, 'elevation-tiles-prod'),
pick(VISLOC, 'NU = []'),
pick(VISLOC, '## 3. ViT-B'),
('code', VIT),
('markdown', r'''
## 4. Chọn `K_CAM` từng chuyến rồi định vị mọi ảnh

Cùng mã với Mục 4 của `wplus_visloc.ipynb`, chỉ đổi hàm định vị thành `localize_known` với hướng $\psi_0$ = Phi1 của từng ảnh. `K_CAM` được chọn lại, không dùng nhãn, theo số phiếu của cụm thắng (giờ phiếu chỉ theo vị trí), trên cùng 60 ảnh mỗi chuyến; `by_k_cam.csv` ghi sai số theo từng `K_CAM` để xem độ nhạy.
'''),
('code', sub(sub(pick(VISLOC, 'def localize_all')[1],
                 "METHODS = ('single_north', 'single', 'vote', 'vote_dense', 'dense')", "METHODS = ('single', 'vote', 'vote_dense', 'dense')"),
             'out.append(localize_visloc(Tq[i].to(DEV),', 'out.append(localize_known(math.radians(q.Phi1[i]), Tq[i].to(DEV),')),
('markdown', r'''
## 5. Kết quả

- `summary`, `by_flight`, `by_k_cam`, độ nghiêng, `examples.png`: như `wplus_visloc.ipynb`, với bốn dòng khi biết hướng. McNemar ở 25 m so với `F1 paper: one centre, heading Phi1` (cột `vs single`) và `F1 W+: vote + dense, heading Phi1` (cột `vs vote_dense`).
- `heading`: giờ là độ lệch giữa hướng sau tinh chỉnh và Phi1 (tối đa $\pm11{,}25^\circ$); trung bình khác 0 rõ ở một chuyến là dấu hiệu Phi1 lệch ở chuyến đó.
- `prior only`: sai số nếu chỉ báo vị trí ước lượng ($0{,}2V$ mỗi chuyến).
- `paired_unknown_heading` (cần output của `wplus_visloc.ipynb`): từng cặp (dòng khi biết hướng, dòng khi dò hướng) trên cùng ảnh: tỉ lệ ≤ 25 m của hai bên, mất / được, $p$ McNemar chính xác, số chuyến tăng / giảm và sign test qua chuyến (phép thử trung thực vì các ảnh liên tiếp chồng nhau), sai số trung vị hai bên.
'''),
('code', sub(sub(pick(VISLOC, "NAMES = {'single_north'")[1],
                 """NAMES = {'single_north': 'F1 paper: one centre, north assumed', 'single': 'F1 paper: one centre, heading searched',
         'vote': 'F1 W+: vote', 'vote_dense': 'F1 W+: vote + dense', 'dense': 'F1 W+: dense'}""",
                 """NAMES = {'single': 'F1 paper: one centre, heading Phi1', 'vote': 'F1 W+: vote, heading Phi1',
         'vote_dense': 'F1 W+: vote + dense, heading Phi1', 'dense': 'F1 W+: dense, heading Phi1'}"""),
             'the paper (heading searched)', 'the paper (heading Phi1)')),
('code', r'''
R['err prior'] = R.flight.map(NU['drift (m)'])  # the GPS-denied estimate itself: the truth moved DRIFT x V
print(f"prior only: within {PRIMARY} m {100 * (R['err prior'] <= PRIMARY).mean():.2f} %, within 50 m "
      f"{100 * (R['err prior'] <= 50).mean():.2f} %, median {R['err prior'].median():.1f} m")

RUN1 = sorted(glob.glob(f'{INPUT}/**/visloc/per_query.csv', recursive=True))  # output of wplus_visloc.ipynb
if not RUN1:
    print('output of wplus_visloc.ipynb not attached: no pairing with the unknown-heading run')
else:
    U = pd.read_csv(RUN1[0], dtype={'flight': str}).set_index(['flight', 'frame'])
    J = R.set_index(['flight', 'frame']).join(U.add_suffix(' | unknown'), how='inner')
    print(f'{RUN1[0]}: {len(J)} of {len(R)} frames paired; K_CAM per flight (known, unknown heading):',
          {fl: tuple(v) for fl, v in J.groupby(level=0)[['K_CAM', 'K_CAM | unknown']].first().iterrows()})
    PAIRED = {}
    for a, b, name in (('single', 'single', 'paper: heading Phi1 vs heading searched'),
                       ('vote', 'vote', 'W+ vote: heading Phi1 vs heading searched'),
                       ('vote_dense', 'vote_dense', 'W+ vote + dense: heading Phi1 vs heading searched'),
                       ('dense', 'dense', 'W+ dense: heading Phi1 vs heading searched'),
                       ('single', 'vote_dense', 'paper heading Phi1 vs W+ vote + dense heading searched')):
        new, ref = J[f'err {a}'].to_numpy() <= PRIMARY, J[f'err {b} | unknown'].to_numpy() <= PRIMARY
        lost, gained, p = mcnemar(new, ref)
        by = J.assign(new=new, ref=ref).groupby(level=0)[['new', 'ref']].mean()
        up, down = int((by.new > by.ref).sum()), int((by.new < by.ref).sum())
        PAIRED[name] = {f'new <= {PRIMARY} m': 100 * new.mean(), f'ref <= {PRIMARY} m': 100 * ref.mean(), 'lost': lost,
                        'gained': gained, 'p': p, 'flights up': up, 'flights down': down,
                        'sign p': binomtest(up, up + down).pvalue if up + down else 1.0,
                        'median err new (m)': J[f'err {a}'].median(), 'median err ref (m)': J[f'err {b} | unknown'].median()}
    PAIRED = pd.DataFrame.from_dict(PAIRED, orient='index')
    PAIRED.to_csv(f'{OUT}/paired_unknown_heading.csv')
    display(PAIRED.round(4))
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Đọc kết quả (viết trước khi chạy, chưa có số)

| Kết quả | Kết luận |
|---|---|
| `paper: heading Phi1 vs heading searched` tăng rõ ($p<0{,}05$, đa số chuyến) | Điều bài báo cần là biết hướng; IMU của UAV cho đủ. Dò hướng bằng dịch quạt là nguồn lớn của khớp sai. |
| `W+ vote + dense: heading Phi1 vs heading searched` tăng rõ | Như AIRS ($93{,}8 \to 99{,}1$): dò 16 phép dịch quạt nhân số tâm vệ tinh có thể khớp nhầm lên 16 lần. |
| Khi biết hướng, $W^+$ vẫn hơn bài báo (cột `vs single` của `summary`) | Bỏ phiếu vẫn có ích khi đã biết hướng, như AIRS ($74{,}2 \to 98{,}8$). |
| Khi biết hướng, $W^+$ ngang bài báo | Trên mật độ token, một $W$ ở tâm đã gom đủ thông tin; nút thắt còn lại là đặc trưng. |
| Vẫn kém vị trí ước lượng ở 05, 08, 10 | Hướng không phải vấn đề ở đó: nước, rừng, đầm lầy không có gì để khớp. Cần cổng tin cậy (lùi về vị trí ước lượng) hoặc mật độ khác. |
| Chuyến 01 kém hơn lần dò hướng | Phi1 lệch khoảng $-10{,}6^\circ$ ở chuyến 01 (lần trước); tinh chỉnh chỉ $\pm11{,}25^\circ$. |
| `K_CAM` chọn được khác lần trước | Phiếu chỉ theo vị trí sắc hơn; xem `by_k_cam` để biết lựa chọn nào gần tốt nhất. |

**Giới hạn.** Như `wplus_visloc.ipynb`; thêm: hướng tin hoàn toàn vào Phi1 với tinh chỉnh $\pm\tfrac12$ quạt, và McNemar gộp lạc quan vì các ảnh liên tiếp chồng nhau.
'''),
]


# ------------------------------------------------------------------ UAV-VisLoc: a label-free gate, W+ or the prior
GATE_CORE = r'''
def sim_dist(s):
    """RMS distance between unit token vectors with mean cosine s: sqrt(2 - 2 s), a metric on a fixed token set."""
    return math.sqrt(max(0.0, 2.0 - 2.0 * float(s)))


def map_tokens(od, tiles, ppos, C, psi, sp_g):
    """The unit satellite tokens that drone tokens at ground offsets od (m, 2) would see from pose (C (2,), psi), read
    bilinearly in the tile nearest C as in dense_scores, and the mask of those inside that tile: ((m, d), (m,))."""
    t = int(torch.cdist(C[None], ppos).argmin())
    uv = (C + rot(od, torch.tensor(psi, device=C.device)) - ppos[t]) / sp_g + G / 2
    ok = ((uv > 0.5) & (uv < G - 0.5)).all(-1)
    f = F.grid_sample(tiles[t][None], (uv * 2 / G - 1)[None, :, None], align_corners=False)[0, :, :, 0].T
    return F.normalize(f, dim=1), ok


PSI_EPS = 128  # headings tried at the true position for eps (2.8 degree steps)


def search_grid(prior, search, sp_g):
    """Poses of `dense`: positions on the 1-token lattice within search metres of the prior x PSI_DENSE headings."""
    r = torch.arange(-search, search + 1e-6, sp_g, device=prior.device)
    g = torch.cartesian_prod(r, r)
    g = prior + g[g.norm(dim=1) <= search]
    psis = torch.arange(PSI_DENSE, device=prior.device) * 2 * math.pi / PSI_DENSE
    return g.repeat_interleave(PSI_DENSE, 0), psis.repeat(len(g))


@torch.no_grad()
def localize_gate(tq, maps, ppos, sp_q, sp_g, kq, lq, prior, search, d_fars, truth=None, dense=True):
    """W+ vote and vote + dense for one drone image on a continuous map (as localize_visloc of wplus_visloc.ipynb) and
    the signals a gate can read in flight, without labels: support n1, n2 of the two best vote clusters, the dense
    similarity of the answer, s1 = its distance, and for every radius d0 in d_fars: delta_hat_d0 = the smallest distance
    between the map seen from the answer and the map seen from any pose more than d0 metres away (the grid of `dense`,
    every heading, its 5 best poses refined like vote + dense so that it approaches the minimum over all poses),
    margin_d0 = delta_hat_d0 - s1.
    Distances are RMS distances between unit token vectors, sqrt(2 - 2 cos). truth (2,) metres, analysis only: eps = the
    distance at the true position, best of PSI_EPS headings."""
    dr = describe(maps, KR).flatten(0, 1)
    P = (ppos[:, None] + (LR - G / 2) * sp_g).flatten(0, 1)
    dq, oq = describe(tq[None], kq)[0], (lq - G / 2) * sp_q
    sim, s = rot_match(dq, dr)
    hyps = vote_pose(oq, P, 1 - sim, s, rho=VOTE_RHO * sp_g)
    out = dict(vote=hyps[0][0], psi_vote=hyps[0][1], support=hyps[0][2], support2=hyps[1][2] if len(hyps) > 1 else 0.0,
               m=len(lq), hyps=[[round(float(v), 3) for v in (*C, psi, n)] for C, psi, n in hyps])
    if not dense:
        return out
    D, od = F.normalize(tq[INNER].float(), dim=1), (CT[INNER] - G / 2) * sp_q
    tiles = F.normalize(maps.float(), dim=2).transpose(1, 2).reshape(len(maps), -1, G, G)
    Ch = torch.stack([h[0] for h in hyps])
    Cp = (Ch[:, None, None] + STEP[None, :, None] * sp_g).expand(-1, -1, len(DPSI), -1).reshape(-1, 2)
    pp = (torch.tensor([h[1] for h in hyps], device=P.device)[:, None, None] + DPSI).expand(-1, len(STEP), -1).reshape(-1)
    sc = dense_scores(D, od, tiles, ppos, Cp, pp, sp_g)
    k = int(sc.argmax())
    C1, psi1 = Cp[k], float(pp[k])
    out.update(vote_dense=C1, psi_vote_dense=psi1, score_vote_dense=float(sc[k]), s1=sim_dist(sc[k]))
    Cg, pg = search_grid(prior, search, sp_g)
    Dm, ok = map_tokens(od, tiles, ppos, C1, psi1, sp_g)
    usable = bool(ok.float().mean() >= 0.5)  # else the answer's view is mostly off its tile: no certificate
    if usable:
        Dk, ok_od = Dm[ok], od[ok]
        sg, dist = dense_scores(Dk, ok_od, tiles, ppos, Cg, pg, sp_g), (Cg - C1).norm(dim=1)
    for d0 in d_fars:
        dh = 0.0
        if usable and (dist > d0).any():
            far = dist > d0
            sf, Cf, pf = sg[far], Cg[far], pg[far]
            top = sf.topk(min(N_TOP, len(sf))).indices
            Cr = (Cf[top][:, None, None] + STEP[None, :, None] * sp_g).expand(-1, -1, len(DPSI), -1).reshape(-1, 2)
            pr = (pf[top][:, None, None] + DPSI).expand(-1, len(STEP), -1).reshape(-1)
            keep = (Cr - C1).norm(dim=1) > d0
            sr = dense_scores(Dk, ok_od, tiles, ppos, Cr[keep], pr[keep], sp_g) if keep.any() else sf[:0]
            dh = sim_dist(torch.cat([sf, sr]).max())
        out[f'delta_hat_{d0:g}'], out[f'margin_{d0:g}'] = dh, dh - out['s1']
    if truth is not None:  # label: analysis and calibration on other flights only, never read by a gate on this flight
        psis = torch.arange(PSI_EPS, device=P.device) * 2 * math.pi / PSI_EPS
        out['eps'] = sim_dist(dense_scores(D, od, tiles, ppos, truth.expand(PSI_EPS, 2), psis, sp_g).max())
    return out


def gate_world(seed=0, flat_x=200.0):
    """synthetic_world with every point west of flat_x metres featureless (one token vector plus 2 % of the texture),
    like water or a bare field: there the map looks the same from every pose."""
    g = torch.Generator().manual_seed(seed)
    tex = F.avg_pool2d(torch.randn(1, 32, 400, 400, generator=g), 15, 1, 7)
    const = tex.std() * torch.randn(1, 32, 1, 1, generator=g)
    world = torch.where((torch.arange(400.0) < flat_x).view(1, 1, 1, -1), const + 0.02 * tex, tex).to(DEV)
    grid = torch.arange(140.0, 261.0, 20.0)
    ppos = torch.cartesian_prod(grid, grid).to(DEV)

    def view(C, psi, sp):
        u = (C + rot((CT - G / 2) * sp, torch.tensor(psi, device=DEV))) / world.shape[-1] * 2 - 1
        return F.grid_sample(world, u[None, :, None], align_corners=False)[0, :, :, 0].T

    sp_g = 82.5 / G
    return ppos, torch.stack([view(p, 0.0, sp_g) for p in ppos]), view, sp_g


def selfcheck_gate(n=16, d_far=10.0):
    """Textured places (east) and featureless ones (west). The answer must be right on texture; the certificate with
    eps_max = the 90 % quantile of eps on texture must open there and stay shut on the featureless places; and no
    frame may break the proposition: margin > eps (its own eps) but the answer more than d_far away."""
    ppos, maps, view, sp_g = gate_world()
    sp_q = 80 / G
    kq, lq = query_kernels(R_TOK * sp_g / sp_q)
    rng, rows = np.random.default_rng(2), []
    for kind, xs in (('texture', (220.0, 240.0)), ('flat', (160.0,))):
        places = [i for i, p in enumerate(ppos.tolist()) if p[0] in xs and 160 <= p[1] <= 240]
        for _ in range(n):
            i, psi, a = int(rng.choice(places)), float(rng.uniform(0, 2 * np.pi)), rng.uniform(0, 2 * np.pi)
            prior = ppos[i] + 10 * torch.tensor([math.cos(a), math.sin(a)], device=DEV)
            c = torch.nonzero((ppos - prior).norm(dim=1) <= 40)[:, 0]
            r = localize_gate(view(ppos[i], psi, sp_q), maps[c], ppos[c], sp_q, sp_g, kq, lq, prior, 40.0, (d_far,), ppos[i])
            rows.append(dict(kind=kind, err=float((r['vote_dense'] - ppos[i]).norm()), delta_hat=r[f'delta_hat_{d_far:g}'],
                             margin=r[f'margin_{d_far:g}'], **{k: r[k] for k in ('support', 'support2', 's1', 'eps')}))
    S = pd.DataFrame(rows)
    eps_max = S[S.kind == 'texture'].eps.quantile(0.9)
    S['open'] = S.margin > eps_max
    viol = int(((S.margin > S.eps) & (S.err > d_far)).sum())
    print('selfcheck_gate (means by kind):')
    print(S.groupby('kind')[['err', 'support', 's1', 'delta_hat', 'margin', 'eps', 'open']].mean().round(3).to_string())
    print(f'eps_max {eps_max:.3f}; frames with margin > their own eps but wrong: {viol}')
    t, f = S[S.kind == 'texture'], S[S.kind == 'flat']
    assert (t.err <= 5).mean() >= 0.9, 'W+ should localise on texture'
    assert t.open.mean() >= 0.7 and f.open.mean() <= 0.2, (t.open.mean(), f.open.mean())
    assert viol == 0, 'the computable certificate certified a wrong answer: check delta_hat and s1'


selfcheck_gate()
'''

VISLOC_GATE = [
('markdown', r'''
# Khi nào tin $W^+$, khi nào giữ vị trí thô: kiểm thử cổng tin cậy trên UAV-VisLoc (Kaggle GPU T4 ×2)

**Câu hỏi.** Lúc bay không có nhãn mặt đất, nên hệ thống không biết trước ảnh đang ở đô thị hay ở ruộng, rừng, mặt nước. Nó phải tự quyết định: báo vị trí $W^+$ tìm được, hay giữ vị trí thô (vị trí ước lượng khi mất GPS). Hệ quả chứng chỉ của báo cáo ($\Delta>2\varepsilon$) cần tư thế thật $G^*$ nên không dùng được lúc bay.

**Lần chạy trước** (`wplus_visloc.ipynb`, bản chạy `Downloads\test3432.ipynb`, 28/11/2026): $W^+$ vote + dense đúng trong 25 m ở 27,9 % ảnh, sai số trung vị 47,5 m, so với 64,7 m nếu chỉ báo vị trí thô. Ở ba chuyến 05, 08, 10, sai số trung vị của $W^+$ lại lớn hơn vị trí thô. Ba chuyến này cũng có số phiếu trung bình của cụm thắng thấp nhất (52,8; 56,5; 58,7). Đó là quan sát theo chuyến, nhìn bảng rồi mới thấy; notebook này kiểm tra nó theo từng ảnh, với ngưỡng chọn trung thực.

**Chứng chỉ tính được lúc bay.** Gọi $\hat t$ là tư thế $W^+$ trả về, $P$ là token của ảnh drone, $G_t$ là bản đồ nhìn từ tư thế $t$, và $d(\cdot,\cdot)$ là một khoảng cách thoả bất đẳng thức tam giác. Đặt
$$s_1=d(P,G_{\hat t}),\qquad \hat\Delta(d_0)=\min_{t:\ \|C_t-\hat C\|>d_0} d(G_{\hat t},G_t).$$
Cả hai không cần nhãn; $\hat\Delta$ chỉ dùng bản đồ. **Mệnh đề:** nếu tư thế thật $t^*$ nằm trong tập tư thế xét và $\varepsilon=d(P,G_{t^*})<\hat\Delta(d_0)-s_1$ thì $\|C^*-\hat C\|\le d_0$. Chứng minh: nếu không thì $\hat\Delta\le d(G_{\hat t},G_{t^*})\le s_1+\varepsilon$, mâu thuẫn. Vì vậy cổng "tin $W^+$ khi $\hat\Delta-s_1>\varepsilon_{\max}$" đúng mỗi khi lỗi thật $\varepsilon\le\varepsilon_{\max}$. Trên mặt nước, rừng, ruộng đồng nhất, bản đồ trông như nhau ở mọi tư thế nên $\hat\Delta\approx0$ và cổng đóng: không cần nhãn địa hình.

Ở đây $d$ là khoảng cách RMS giữa các token đơn vị, $\sqrt{2-2\cos}$, với $\cos$ là cosine trung bình mà `dense_scores` đã tính. $d_0$ = 25 m (ngưỡng chính; cổng chứng chỉ ở 25 m là kết quả chính) và 50 m (phụ: bảo đảm yếu hơn nhưng vẫn tốt hơn vị trí thô khi $0{,}2V>50$ m). $\hat\Delta$ lấy trên lưới 1 token × 32 hướng của `dense`, rồi tinh chỉnh 5 tư thế tốt nhất như `vote + dense`, để gần với cực tiểu trên mọi tư thế. Lưới chỉ làm $\hat\Delta$ lớn hơn cực tiểu thật, tức làm chứng chỉ lạc quan hơn: phép kiểm mệnh đề dưới đây đo đúng phần đó.

**Các tín hiệu cổng** (đều đọc được lúc bay): $n_1$ = số phiếu cụm thắng; $n_1-n_2$ (cụm nhì); độ giống dày của câu trả lời; biên chứng chỉ $\hat\Delta-s_1$; số phiếu trung bình của chuyến trên 60 ảnh chọn `K_CAM` (đã có trước khi định vị, không nhãn).

**Giao thức** (chốt trước khi chạy):
- Cùng ảnh, cùng vị trí thô có seed, cùng bản đồ, cùng ViT-B, cùng cách chọn `K_CAM` như `wplus_visloc.ipynb`; câu trả lời được gác cổng là `vote + dense`. Khi cổng đóng (hoặc $W^+$ không trả lời) thì báo vị trí thô.
- Nhãn cho từng ảnh: $W^+$ "tốt hơn" nếu sai số của nó nhỏ hơn sai số của vị trí thô ($0{,}2V$). Cổng "chọn đúng" nếu mở đúng khi $W^+$ tốt hơn và đóng đúng khi không.
- Ngưỡng mỗi tín hiệu chọn theo kiểu **bỏ một chuyến** (leave-one-flight-out): chọn trên 9 chuyến để tối đa số ảnh chọn đúng, áp lên chuyến còn lại. Cổng chứng chỉ không chỉnh ngưỡng: $\varepsilon_{\max}$ = phân vị 90 % của $\varepsilon$ (cần nhãn) trên 9 chuyến kia.
- **Kết quả chính:** cổng chứng chỉ so với "luôn tin $W^+$": McNemar chính xác trên "chọn đúng" và sign test qua các chuyến trên sai số trung vị. Các ảnh liên tiếp chồng nhau nên $p$ gộp là lạc quan; sign test theo chuyến là phép thử trung thực.
- Báo thêm: AUC của từng tín hiệu (khả năng tách ảnh $W^+$ tốt hơn), đường độ phủ, cổng "biết nhãn" (cận trên), và ngưỡng chọn trên chính tập thử (ghi rõ là chọn trên tập thử).
- **Kiểm mệnh đề:** đếm ảnh có $\hat\Delta-s_1>\varepsilon$ (với $\varepsilon$ thật của ảnh) mà vẫn sai quá $d_0$. Mệnh đề dự đoán 0, trừ hai phần gần đúng: $\hat\Delta$ tính trên lưới đã tinh chỉnh chứ không trên mọi tư thế, và `dense_scores` bỏ token ra ngoài ô vệ tinh (tập token đổi theo tư thế nên bất đẳng thức tam giác chỉ gần đúng).

**Không làm ở đây:** `dense` (vét hết) và các dòng bài báo của `wplus_visloc.ipynb`; $\Delta$ theo tư thế thật (Hệ quả của báo cáo) vì tốn thêm một lượt dày mỗi ảnh; lọc theo lộ trình, IMU.

**Settings:** Accelerator `GPU T4 x2`, Internet `On` (clone repo DenseUAV, ô DEM), Input: dataset `hailong1610/uav-visloc-dataset` và model `mutilationnqk/vitb-global`. *Save & Run All*. Không train. Thời gian chưa đo; lượt $\hat\Delta$ thay cho lượt `dense` của lần trước (3,8 giờ cho cả hai). Đặt `FRAME_STEP = 2` ở Mục 4 để chạy nửa số ảnh.

**Output** `/kaggle/working/visloc_gate/`: `nuances.csv`, `by_k_cam.csv`, `per_frame.csv`, `signals.csv`, `gates.csv`, `gates_by_flight.csv`, `certificate.csv`, `risk_coverage.png`.
'''),
('code', SETUP.replace('@OUT@', 'visloc_gate')),
('markdown', r'''
## 1. Các khối của $W^+$, tín hiệu cổng, tự kiểm

Ô đầu chép nguyên từ `wplus_denseuav.ipynb` (`vote_pose`, `dense_scores`, tự kiểm `selfcheck_wplus`).
''' + COMMON_MD + r'''
Ô thứ hai:
- `localize_gate`: `vote` và `vote + dense` như `localize_visloc` của `wplus_visloc.ipynb`, cộng các tín hiệu cổng: $n_1$, $n_2$, $s_1$, $\hat\Delta$, biên $\hat\Delta-s_1$. Khi có vị trí thật (chỉ để phân tích): $\varepsilon$ = khoảng cách tại đúng vị trí thật, hướng tốt nhất trong 128 hướng ($2{,}8^\circ$ mỗi bước).
- `map_tokens`: token vệ tinh mà ảnh drone sẽ thấy nếu đứng ở tư thế $\hat t$; $\hat\Delta$ so chúng với bản đồ ở mọi tư thế lưới cách $\hat C$ hơn $d_0$, bằng chính `dense_scores`.

**Tự kiểm** trên một thế giới tổng hợp có nửa phía Tây không đặc trưng (một vector token cộng 2 % kết cấu, như mặt nước): ở phía Đông $W^+$ phải đúng trong 5 m ở ít nhất 90 % ảnh; cổng chứng chỉ ($\varepsilon_{\max}$ = phân vị 90 % của $\varepsilon$ phía Đông) phải mở ở ít nhất 70 % ảnh phía Đông và đóng ở ít nhất 80 % ảnh phía Tây; và không ảnh nào có biên lớn hơn $\varepsilon$ của chính nó mà vẫn sai.
'''),
('code', WPLUS_CORE),
('code', GATE_CORE),
pick(VISLOC, '## 2. Dữ liệu'),
pick(VISLOC, 'def flight(fl)'),
pick(VISLOC, 'elevation-tiles-prod'),
pick(VISLOC, 'NU = []'),
pick(VISLOC, '## 3. ViT-B'),
('code', VIT),
('markdown', r'''
## 4. Chọn `K_CAM` từng chuyến rồi định vị mọi ảnh, ghi tín hiệu cổng

Như Mục 4 của `wplus_visloc.ipynb`: `K_CAM` chọn không nhãn theo số phiếu trung bình của cụm thắng trên 60 ảnh mỗi chuyến; rồi `localize_gate` cho mọi ảnh (hoặc một ảnh trên `FRAME_STEP`). Vị trí thật chỉ đi vào $\varepsilon$ (phân tích) và vào sai số.
'''),
('code', r'''
K_CAMS = tuple(np.round(np.geomspace(0.45, 1.2, 8), 2))  # ground short side / AGL: chosen per flight without labels
N_CAL = 60                                                # frames per flight that choose K_CAM
PRIMARY = 25                                              # metres: success threshold (fixed)
D_FARS = (25, 50)                                         # metres: radii d_0 of the certificate, 25 = primary (fixed)
FRAME_STEP = 1                                            # 2 = every other frame (consecutive frames overlap): half the time


@functools.lru_cache(maxsize=None)
def qk(r):
    """Drone kernels and centres for a disc of r drone tokens (callers round r to 0.05)."""
    return query_kernels(r)


def localize_all(q, Tq, M, geo, idx, K, dense):
    """localize_gate for frames idx of the flight table q at camera constant K (as localize_all of wplus_visloc.ipynb).
    One dict per frame (None: no tile in its search disc)."""
    agl_med = float(q.agl.median())
    side, radius = K * agl_med, SEARCH * geo.view
    pri, tru = q[['pe', 'ps']].to_numpy(), q[['e', 's']].to_numpy()
    cpos, TM = tile_set(M, geo, pri[idx], radius, side)
    tree, out = cKDTree(cpos), []
    for i in idx:
        c = np.array(tree.query_ball_point(pri[i], radius), dtype=np.int64)
        if len(c) == 0:
            out.append(None)
            continue
        ratio = agl_med / q.agl[i]
        kq, lq = qk(round(R_TOK * ratio / 0.05) * 0.05)  # simplification: disc radius rounded to 0.05 tokens (<= 2.5 %) to reuse kernels
        out.append(localize_gate(Tq[i].to(DEV), TM[torch.from_numpy(c)].to(DEV), torch.from_numpy(cpos[c]).float().to(DEV),
                                 side / ratio / G, side / G, kq, lq, torch.from_numpy(pri[i]).float().to(DEV), radius,
                                 D_FARS, torch.from_numpy(tru[i]).float().to(DEV) if dense else None, dense))
    return out


err_of = lambda r, t, k: np.inf if r is None else float(np.hypot(*(r[k].cpu().numpy() - t)))
SIGS = ('support', 'support2', 'score_vote_dense', 's1', 'eps') + tuple(f'{k}_{d0}' for d0 in D_FARS for k in ('delta_hat', 'margin'))
ROWS, CAL, t0 = [], [], time.time()
for fl in FLIGHTS:
    d, geo = flight(fl)
    M = load_map(fl, geo)
    cx, cy = to_px(geo, d.e.to_numpy(), d.s.to_numpy())
    r = d.agl / d.agl.median()
    q = d[(cx >= 0) & (cy >= 0) & (cx < M.shape[1]) & (cy < M.shape[0]) & (r >= AGL_BAND[0]) & (r <= AGL_BAND[1])]
    q = q.reset_index(drop=True)
    X = load_all(q.path, load)
    Tq, truth = run2(tokens, X, 64), q[['e', 's']].to_numpy()
    cal = np.unique(np.linspace(0, len(q) - 1, N_CAL).round().astype(int))
    for K in K_CAMS:
        for i, r in zip(cal, localize_all(q, Tq, M, geo, cal, K, False)):
            CAL.append(dict(flight=fl, K_CAM=K, frame=q.filename[i], support=np.nan if r is None else r['support'],
                            **{'err vote': err_of(r, truth[i], 'vote')}))
    sup = pd.DataFrame(CAL).query('flight == @fl').groupby('K_CAM').support.mean()
    K = float(sup.idxmax())
    idx = np.arange(0, len(q), FRAME_STEP)
    for i, r in zip(idx, localize_all(q, Tq, M, geo, idx, K, True)):
        ROWS.append(dict(flight=fl, frame=q.filename[i], K_CAM=K, flight_support=float(sup.max()), agl=q.agl[i],
                         answered=r is not None, **{k: np.nan if r is None else r[k] for k in SIGS},
                         # not used here: positions (metres east, south), heading and attitude for a sequence filter or a
                         # boresight fit on the csv; hyps = the top vote clusters [e, s, psi, support]
                         **q.loc[i, ['e', 's', 'pe', 'ps', 'Phi1', 'Omega', 'Kappa']].to_dict(),
                         **({} if r is None else dict(zip(('e_dense', 's_dense'), r['vote_dense'].tolist()),
                                                      psi_dense=r['psi_vote_dense'], hyps=str(r['hyps']))),
                         **{f'err {k}': err_of(r, truth[i], k) for k in ('vote', 'vote_dense')}))
    print(f'{fl}: {len(idx)}/{len(d)} frames, K_CAM {K} (mean support {sup.round(1).to_dict()}), {time.time() - t0:.0f} s',
          flush=True)
    del M, X, Tq

CF = pd.DataFrame(CAL)
BYK = CF.groupby(['flight', 'K_CAM']).agg(support=('support', 'mean'), vote_25=('err vote', lambda e: 100 * (e <= PRIMARY).mean()))
BYK.to_csv(f'{OUT}/by_k_cam.csv')
'''),
('markdown', r'''
## 5. Kết quả

- `signals`: AUC của từng tín hiệu cho câu hỏi "$W^+$ có tốt hơn vị trí thô không" (0,5 = vô dụng, 1 = tách hoàn hảo; nhãn chỉ dùng để chấm tín hiệu) và Spearman với sai số của $W^+$.
- `gates`: mỗi quy tắc (luôn tin $W^+$, luôn giữ vị trí thô, từng tín hiệu với ngưỡng bỏ một chuyến, cổng chứng chỉ, cổng biết nhãn, ngưỡng chọn trên tập thử): độ phủ (tỉ lệ ảnh báo $W^+$), tỉ lệ trong 25 và 50 m, sai số trung vị và phân vị 90 %, tỉ lệ chọn đúng; McNemar trên "chọn đúng" so với luôn tin $W^+$ và với luôn giữ vị trí thô; số chuyến có sai số trung vị nhỏ hơn / lớn hơn luôn tin $W^+$ và sign test.
- `gates_by_flight`: từng chuyến, với cổng chứng chỉ và cổng $n_1$.
- `certificate`: kiểm mệnh đề trên dữ liệu thật.
- `risk_coverage.png`: khi mở cổng cho phần trăm ảnh có tín hiệu cao nhất, sai số trung vị của câu trả lời và tỉ lệ ảnh mở mà $W^+$ tốt hơn.
'''),
('code', r'''
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt

R = pd.DataFrame(ROWS)
R['err prior'] = R.flight.map(NU['drift (m)']).astype(float)  # the GPS-denied estimate: the truth moved DRIFT x V
R['better'] = R['err vote_dense'] < R['err prior']           # label: W+ is the better answer for this frame
R['gap'] = R.support - R.support2
R.to_csv(f'{OUT}/per_frame.csv', index=False)
FL, ans, better = R.flight.to_numpy(), R.answered.to_numpy(), R.better.to_numpy()
ew, ep = R['err vote_dense'].to_numpy(), R['err prior'].to_numpy()
print(f'{len(R)} frames of {R.flight.nunique()} flights, answered {100 * ans.mean():.2f} %; W+ vote + dense within '
      f'{PRIMARY} m {100 * (ew <= PRIMARY).mean():.2f} %, median {np.median(ew):.1f} m; prior median {np.median(ep):.1f} m; '
      f'W+ better than the prior on {100 * better.mean():.2f} % of frames')
print('first run (wplus_visloc.ipynb, every frame, 28/11/2026): vote + dense within 25 m 27.9 %, median 47.5 m; prior 64.7 m')


def mcnemar(new, ref):
    """Exact McNemar: (lost, gained, two-sided p) of per-frame hits new against ref."""
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    return b, c, binomtest(c, b + c).pvalue if b + c else 1.0


SIGNALS = {'n1 (winning cluster support)': 'support', 'n1 - n2': 'gap', 'dense similarity of the answer': 'score_vote_dense',
           **{f'certificate margin Delta_hat - s1 (d_0 {d0} m)': f'margin_{d0}' for d0 in D_FARS},
           'flight mean support (calibration)': 'flight_support'}
X = {name: np.where(ans, R[col].to_numpy(float), -np.inf) for name, col in SIGNALS.items()}

SIG = {}
for name, x in X.items():
    a, b = x[ans & better], x[ans & ~better]
    rho, p = spearmanr(x[ans], ew[ans])
    SIG[name] = {'AUC (W+ better than prior)': mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) and len(b) else np.nan,
                 'Spearman with W+ error': rho, 'p': p}
SIG = pd.DataFrame.from_dict(SIG, orient='index')
SIG.to_csv(f'{OUT}/signals.csv')
display(SIG.round(4))


def best_tau(x, lab):
    """Threshold tau (open the gate if x >= tau) that maximises the frames where the gate picks the better answer."""
    ok = np.isfinite(x)  # unanswered frames carry -inf and are never opened
    cand = np.r_[-np.inf, np.unique(np.quantile(x[ok], np.linspace(0, 1, 201))), np.inf]
    return cand[int(np.argmax([((ok & (x >= t)) == lab).sum() for t in cand]))]


def lofo(fn):
    """fn(train mask, test mask) -> gate on the test frames, for every flight left out in turn."""
    o = np.zeros(len(R), bool)
    for fl in np.unique(FL):
        te = FL == fl
        o[te] = fn(~te, te)
    return o


OPEN = {'always W+': ans.copy(), 'always prior': np.zeros(len(R), bool)}
for name, x in X.items():
    OPEN[f'{name}: LOFO threshold'] = lofo(lambda tr, te: ans[te] & (x[te] >= best_tau(x[tr], better[tr])))
eps = R.eps.to_numpy()
EPS_MAX = {fl: float(np.nanquantile(eps[(FL != fl) & ans], 0.9)) for fl in np.unique(FL)}
eps_max = np.array([EPS_MAX[f] for f in FL])
cert = lambda d0: f'certificate d_0 {d0} m: margin > eps_max (q90 of eps on the other flights)'
for d0 in D_FARS:
    OPEN[cert(d0)] = ans & (R[f'margin_{d0}'].to_numpy() > eps_max)
CERT_GATE = cert(D_FARS[0])  # primary outcome, fixed in advance
OPEN['oracle (labels; upper bound)'] = ans & better
for name, x in X.items():
    OPEN[f'{name}: threshold chosen on the test flights'] = ans & (x >= best_tau(x, better))

right_w, right_p = OPEN['always W+'] == better, ~better


def gate_row(o):
    e = np.where(o, ew, ep)
    right = o == better
    by = pd.DataFrame({'fl': FL, 'g': e, 'w': np.where(ans, ew, ep)}).groupby('fl').median()
    up, down = int((by.g < by.w).sum()), int((by.g > by.w).sum())
    return {'coverage %': 100 * o.mean(), f'<= {PRIMARY} m %': 100 * (e <= PRIMARY).mean(), '<= 50 m %': 100 * (e <= 50).mean(),
            'median err (m)': np.median(e), 'p90 err (m)': np.quantile(e, 0.9), 'right choice %': 100 * right.mean(),
            **dict(zip(('lost vs always W+', 'gained vs always W+', 'p vs always W+'), mcnemar(right, right_w))),
            **dict(zip(('lost vs always prior', 'gained vs always prior', 'p vs always prior'), mcnemar(right, right_p))),
            'flights better than always W+': up, 'flights worse': down,
            'sign p': binomtest(up, up + down).pvalue if up + down else 1.0}


GATES = pd.DataFrame.from_dict({k: gate_row(o) for k, o in OPEN.items()}, orient='index')
GATES.to_csv(f'{OUT}/gates.csv')
display(GATES.round(4))

SUP_GATE = 'n1 (winning cluster support): LOFO threshold'
BYF = pd.DataFrame.from_dict({fl: {'frames': int(te.sum()), 'flight support': R.flight_support[te].iloc[0],
                                   'W+ <= 25 m %': 100 * (ew[te] <= PRIMARY).mean(), 'W+ median (m)': np.median(ew[te]),
                                   'prior err (m)': ep[te][0], 'W+ better %': 100 * better[te].mean(), 'eps_max': EPS_MAX[fl],
                                   'certificate coverage %': 100 * OPEN[CERT_GATE][te].mean(),
                                   'certificate median (m)': np.median(np.where(OPEN[CERT_GATE], ew, ep)[te]),
                                   'n1 gate coverage %': 100 * OPEN[SUP_GATE][te].mean(),
                                   'n1 gate median (m)': np.median(np.where(OPEN[SUP_GATE], ew, ep)[te])}
                              for fl in np.unique(FL) for te in [FL == fl]}, orient='index')
BYF.to_csv(f'{OUT}/gates_by_flight.csv')
display(BYF.round(2))

# the proposition on real frames: margin > eps (each frame's own eps) should never come with an error > d_0
CERT = {}
for d0 in D_FARS:
    own, with_max = ans & (R[f'margin_{d0}'].to_numpy() > eps), OPEN[cert(d0)]
    in_bound = with_max & (eps <= eps_max)
    CERT[f'd_0 {d0} m'] = {'answered frames': int(ans.sum()),
                           'margin > own eps': int(own.sum()),
                           'of which wrong by more than d_0 (proposition says 0)': int((own & (ew > d0)).sum()),
                           'certificate gate open (eps_max)': int(with_max.sum()),
                           'of which eps <= eps_max': int(in_bound.sum()),
                           'of those wrong by more than d_0 (proposition says 0)': int((in_bound & (ew > d0)).sum()),
                           'gate open but eps > eps_max (no guarantee)': int((with_max & ~in_bound).sum())}
CERT = pd.DataFrame(CERT)
CERT.to_csv(f'{OUT}/certificate.csv')
display(CERT)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cov = np.linspace(0.02, 1, 50)
for name, x in X.items():
    if name.startswith('flight'):
        continue
    order = np.argsort(-x, kind='stable')
    med, prec = [], []
    for c in cov:
        o = np.zeros(len(R), bool)
        o[order[:max(1, round(c * len(R)))]] = True
        o &= ans
        med.append(np.median(np.where(o, ew, ep)))
        prec.append(100 * better[o].mean() if o.any() else np.nan)
    ax[0].plot(100 * cov, med, label=name)
    ax[1].plot(100 * cov, prec, label=name)
ax[0].axhline(np.median(ep), color='k', ls=':', label='always prior')
ax[0].set(xlabel='frames reported as W+ (%)', ylabel='median error of the answer (m)')
ax[1].set(xlabel='frames reported as W+ (%)', ylabel='opened frames where W+ beats the prior (%)')
ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'{OUT}/risk_coverage.png', dpi=90)
plt.show()
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Đọc kết quả (viết trước khi chạy, chưa có số)

| Kết quả | Kết luận |
|---|---|
| Cổng chứng chỉ thắng "luôn tin $W^+$" ($p<0{,}05$ trên "chọn đúng") và giảm sai số trung vị ở đa số chuyến (sign test) | Biên $\hat\Delta-s_1$ đọc được lúc bay, không cần nhãn địa hình, đủ để quyết định khi nào lùi về vị trí thô. |
| Cổng chứng chỉ đóng gần hết ở 05, 08, 10 và mở phần lớn ở 03, 06 | Đúng như dự đoán: mặt nước, rừng, đầm lầy cho $\hat\Delta\approx0$. Quan sát theo chuyến của lần trước được xác nhận theo từng ảnh. |
| Kiểm mệnh đề: có ảnh "biên > $\varepsilon$ của chính nó" mà vẫn sai | Mệnh đề chỉ đúng trên một tập token cố định; `dense_scores` bỏ token ra ngoài ô vệ tinh. Cần đọc mọi ô quanh tư thế (ghép bản đồ) trước khi coi đây là chứng chỉ. |
| Cổng chứng chỉ an toàn (không cấp cho câu sai) nhưng độ phủ rất thấp | $\varepsilon$ trên token lớn so với $\hat\Delta$: chứng chỉ quá thận trọng. Dùng nó như chặn trên, dùng $n_1$ hoặc độ giống dày cho phần còn lại. |
| $n_1$ có AUC cao hơn biên chứng chỉ | Số phiếu là tín hiệu thực dụng tốt hơn; chứng chỉ giữ vai trò bảo đảm. |
| Mọi AUC gần 0,5 | Không tín hiệu nào tách được: với token ViT-B hiện tại, câu hỏi "khi nào tin" chưa có lời đáp; cần mật độ khác (DINOv2 hoặc học trên VisLoc). |
| Ngưỡng chọn trên tập thử tốt hơn hẳn ngưỡng bỏ một chuyến | Ngưỡng không chuyển giữa các vùng: phải hiệu chỉnh theo từng loại địa hình hoặc từng chuyến. |
| Cổng biết nhãn (cận trên) chỉ hơn "luôn tin $W^+$" chút ít | Phần lớn ảnh $W^+$ đã tốt hơn vị trí thô; lợi ích của bất kỳ cổng nào là nhỏ. |

**Giới hạn.** Như `wplus_visloc.ipynb`; thêm: $\varepsilon_{\max}$ lấy từ nhãn của các chuyến khác (giả thiết lỗi phân bố giống nhau giữa các vùng); $\hat\Delta$ lấy trên lưới tư thế đã tinh chỉnh, không trên mọi tư thế; $\hat\Delta$ đọc một ô vệ tinh cho mỗi tư thế; một vị trí thô mỗi ảnh (một seed).
'''),
]


# ------------------------------------------------------------------ UAV-VisLoc: DINOv2 tokens against ViT-B tokens
_gate_loop = pick(VISLOC_GATE, 'def localize_all')[1]
DINO_LOOP = sub(sub(_gate_loop[:_gate_loop.index('\nROWS, CAL, t0')],
                    "K_CAMS = tuple(np.round(np.geomspace(0.45, 1.2, 8), 2))  # ground short side / AGL: chosen per flight without labels\n"
                    "N_CAL = 60                                                # frames per flight that choose K_CAM\n",
                    "# K_CAM per flight as picked without labels (ViT-B vote support) by wplus_visloc / gate_visloc: a camera constant,\n"
                    "# fixed here for both densities so that only the tokens differ\n"
                    "K_RUN = {'01': 0.79, '02': 0.69, '03': 0.69, '04': 0.6, '05': 0.79, '06': 0.69, '08': 0.69, '09': 0.69, '10': 0.79, '11': 0.79}\n"),
                "FRAME_STEP = 1                                            # 2 = every other frame (consecutive frames overlap): half the time",
                "FRAME_STEP = 5                                            # every 5th frame of every flight: 1349 frames") + r'''
ROWS, t0 = [], time.time()
for fl in FLIGHTS:
    d, geo = flight(fl)
    M = load_map(fl, geo)
    cx, cy = to_px(geo, d.e.to_numpy(), d.s.to_numpy())
    r = d.agl / d.agl.median()
    q = d[(cx >= 0) & (cy >= 0) & (cx < M.shape[1]) & (cy < M.shape[0]) & (r >= AGL_BAND[0]) & (r <= AGL_BAND[1])]
    q = q.reset_index(drop=True)
    idx = np.arange(0, len(q), FRAME_STEP)
    X, truth = load_all(q.path[idx], load), q[['e', 's']].to_numpy()
    for name, fn in TOKENS.items():
        tokens = fn  # tile_set computes the satellite tokens with the global `tokens`
        Tq = dict(zip(idx, run2(fn, X, 64)))  # localize_all reads Tq[i] for frame i of q
        for i, r in zip(idx, localize_all(q, Tq, M, geo, idx, K_RUN[fl], True)):
            ROWS.append(dict(density=name, flight=fl, frame=q.filename[i], K_CAM=K_RUN[fl], agl=q.agl[i], answered=r is not None,
                             **{k: np.nan if r is None else r[k] for k in SIGS},
                             **{f'err {k}': err_of(r, truth[i], k) for k in ('vote', 'vote_dense')}))
        print(f'{fl} {name}: {len(idx)}/{len(d)} frames, K_CAM {K_RUN[fl]}, {time.time() - t0:.0f} s', flush=True)
    del M, X, Tq
'''

VISLOC_DINO = [
('markdown', r'''
# Mật độ token khác cho $W^+$ trên UAV-VisLoc: DINOv2 so với ViT-B của DenseUAV (Kaggle GPU T4 ×2)

**Vì sao.** Ba lần chạy trên UAV-VisLoc đều chỉ về cùng một nút thắt: mật độ token, không phải $W^+$.
- `wplus_visloc.ipynb` (28/11/2026): vote, vote + dense, dense không khác nhau có ý nghĩa thống kê (27,9 % trong 25 m).
- `gate_visloc.ipynb` (10/12/2026) đo được mức chênh. Với token ViT-B, ảnh drone ở đúng vị trí thật vẫn cách bản đồ $\varepsilon\approx0{,}98$ (trung vị; cosine 0,52). Bản đồ dời 25 m chỉ cách chính nó $\hat\Delta\approx0{,}45$. Chứng chỉ tính được không mở ở ảnh nào.

ViT-B học trên DenseUAV (80 đến 100 m). UAV-VisLoc bay 290 đến 780 m trên mặt đất.

**Notebook này** chỉ đổi mật độ token, giữ nguyên mọi thứ khác: cùng `localize_gate` (vote, vote + dense và các tín hiệu cổng), cùng ảnh, vị trí thô có seed, bản đồ.
- **ViT-B DenseUAV**: token như mọi lần chạy trước (224 px, 14 × 14).
- **DINOv2-B/14 có register** (`vit_base_patch14_reg4_dinov2.lvd142m` của timm): đặc trưng tổng quát, **không train**. Ảnh thu về 196 px để ra đúng lưới 14 × 14 trên cùng mảnh đất.

Chỉ một biến thể DINOv2, chọn trước khi chạy, nên không có bước chọn trên tập thử.

**Giữ cố định để chỉ mật độ khác nhau:**
- `K_CAM` từng chuyến lấy đúng giá trị mà ViT-B đã chọn không nhãn ở các lần trước (01: 0,79; 02, 03, 06, 08, 09: 0,69; 04: 0,6; 05, 10, 11: 0,79). `K_CAM` là hằng số của camera, không phải của mật độ.
- Một ảnh trên năm của mỗi chuyến (`FRAME_STEP = 5`): 1349 ảnh.

**Mốc:** trên đúng các ảnh này, lần chạy cổng ngày 10/12 cho ViT-B 27,65 % trong 25 m, sai số trung vị 47,7 m, $\varepsilon$ trung vị 0,984, $\hat\Delta(25)$ trung vị 0,451 (tính từ `per_frame.csv` của lần đó). Dòng ViT-B ở đây phải ra gần như vậy. Có thể lệch rất nhỏ vì ô vệ tinh được tính theo lô khác.

**Giao thức** (chốt trước khi chạy):
- **Kết quả chính:** vote + dense trong 25 m, DINOv2 so với ViT-B trên cùng ảnh: McNemar chính xác, và sign test qua 10 chuyến trên tỉ lệ trong 25 m. Các ảnh liên tiếp chồng nhau nên $p$ của McNemar là lạc quan; sign test theo chuyến là phép thử trung thực.
- **Phụ:** trong 5, 10, 50 m; sai số trung vị, trung bình, p90; $\varepsilon$, cosine tại vị trí thật, $\hat\Delta(25)$, tỉ số $\varepsilon/\hat\Delta$ (chứng chỉ cần $\varepsilon<\hat\Delta/2$); số ảnh có biên $\hat\Delta-s_1>\varepsilon$; AUC của số phiếu $n_1$ cho câu hỏi "$W^+$ có tốt hơn vị trí thô".
- **Quyết định viết trước:** xem bảng ở Mục 6.

**Settings:** Accelerator `GPU T4 x2`, Internet `On` (clone repo DenseUAV, ô DEM, trọng số DINOv2 từ Hugging Face qua timm), Input: dataset `hailong1610/uav-visloc-dataset` và model `mutilationnqk/vitb-global`. *Save & Run All*. Không train. Thời gian chưa đo; notebook không hiệu chỉnh `K_CAM` và định vị 2 × 1349 ảnh (lần chạy cổng: 6724 ảnh cùng phần hiệu chỉnh, 3,6 giờ).

**Output** `/kaggle/working/visloc_dino/`: `nuances.csv`, `per_frame.csv`, `summary.csv`, `paired.csv`, `by_flight.csv`.
'''),
('code', SETUP.replace('@OUT@', 'visloc_dino')),
pick(VISLOC_GATE, '## 1. Các khối'),
('code', WPLUS_CORE),
('code', GATE_CORE),
pick(VISLOC, '## 2. Dữ liệu'),
pick(VISLOC, 'def flight(fl)'),
pick(VISLOC, 'elevation-tiles-prod'),
pick(VISLOC, 'NU = []'),
pick(VISLOC, '## 3. ViT-B'),
('code', VIT),
('markdown', r'''
## 3b. DINOv2

DINOv2 (Oquab và cộng sự, 2023), ViT-B/14 có 4 token register (Darcet và cộng sự, 2024), bản `vit_base_patch14_reg4_dinov2.lvd142m` của timm, không train lại.
- Ảnh 224 px (đúng ảnh đưa vào ViT-B, cả ảnh drone lẫn ô vệ tinh) được thu nhỏ còn 196 px = 14 × 14 patch 14 px. Vì vậy lưới token và diện tích mặt đất của mỗi token giống hệt ViT-B, và mọi khối của $W^+$ (`G = 14`, đĩa 3 token, 2 × 16 ô) giữ nguyên.
- Bảng position embedding 37 × 37 của mô hình được timm nội suy về 14 × 14 khi nạp.
- Chuẩn hoá ImageNet như ViT-B. Lấy patch token sau LayerNorm cuối (`forward_features`), bỏ token lớp và 4 register.
- `TOKENS`: hai mật độ theo thứ tự ViT-B rồi DINOv2. `tile_set` đọc hàm `tokens` toàn cục, nên vòng lặp gán lại `tokens` trước mỗi lượt.
'''),
('code', r'''
import timm

DINO = 'vit_base_patch14_reg4_dinov2.lvd142m'  # DINOv2 ViT-B/14 with 4 registers (LVD-142M), no training: fixed in advance
DINO_PX = 14 * G                                # 196 px: the 14 x 14 grid of ViT-B at 224 px over the same ground
_dino = timm.create_model(DINO, pretrained=True, img_size=DINO_PX).eval()  # position embeddings resampled 37 x 37 -> 14 x 14
assert tuple(_dino.patch_embed.grid_size) == (G, G), _dino.patch_embed.grid_size
DINOS = {d: copy.deepcopy(_dino).to(d) for d in DEVS}


def tokens_dino(x):
    """(bs, 3, 224, 224) uint8 -> DINOv2 patch tokens on the same 14 x 14 grid (class token and registers dropped), fp16."""
    d = x.device
    x = F.interpolate((x.float() / 255 - IN_MEAN.to(d)) / IN_STD.to(d), size=(DINO_PX, DINO_PX), mode='bilinear',
                      antialias=True, align_corners=False)
    with torch.autocast('cuda', torch.float16):
        return DINOS[d].forward_features(x)[:, DINOS[d].num_prefix_tokens:].half()


TOKENS = {'ViT-B DenseUAV': tokens, 'DINOv2-B/14 reg': tokens_dino}
print({k: tuple(run(f, torch.zeros(2, 3, 224, 224, dtype=torch.uint8), 2).shape) for k, f in TOKENS.items()})
'''),
('markdown', r'''
## 4. Định vị các ảnh với cả hai mật độ

`localize_all` chép nguyên từ `gate_visloc.ipynb` (gọi `localize_gate`), với `K_CAM` cố định theo `K_RUN` và một ảnh trên năm. Với mỗi chuyến: nạp bản đồ và ảnh drone một lần, rồi chạy từng mật độ (token ảnh drone, token ô vệ tinh, định vị). Vị trí thật chỉ đi vào $\varepsilon$ (phân tích) và vào sai số.
'''),
('code', DINO_LOOP),
('markdown', r'''
## 5. Kết quả

- `summary`: mỗi mật độ: tỉ lệ trong 5, 10, 25, 50 m và sai số của vote + dense; vote trong 25 m; tỉ lệ ảnh $W^+$ tốt hơn vị trí thô và AUC của $n_1$; trung vị của cosine tại vị trí thật, $\varepsilon$, $s_1$, $\hat\Delta(25)$, $\varepsilon/\hat\Delta(25)$; số ảnh có biên lớn hơn $\varepsilon$ của chính nó.
- `paired`: DINOv2 so với ViT-B trên cùng ảnh, McNemar chính xác ở từng ngưỡng (25 m là kết quả chính).
- `by_flight`: từng chuyến, và sign test qua các chuyến trên tỉ lệ trong 25 m.
'''),
('code', r'''
from scipy.stats import mannwhitneyu

THR = (5, 10, 25, 50)
R = pd.DataFrame(ROWS)
R['err prior'] = R.flight.map(NU['drift (m)']).astype(float)  # the GPS-denied estimate: the truth moved DRIFT x V
R['better'] = R['err vote_dense'] < R['err prior']
R['cos at truth'] = 1 - R.eps ** 2 / 2                        # eps = sqrt(2 - 2 cos)
R['eps / Delta_hat 25'] = R.eps / R.delta_hat_25
R.to_csv(f'{OUT}/per_frame.csv', index=False)
BASE, NEW = TOKENS


def summary(g):
    e, ok = g['err vote_dense'].to_numpy(), g.answered.to_numpy()
    a, b = g.support[ok & g.better], g.support[ok & ~g.better]
    return pd.Series({'frames': len(g), 'answered %': 100 * ok.mean(), **{f'<= {t} m %': 100 * (e <= t).mean() for t in THR},
                      'median err (m)': np.median(e), 'mean err (m)': e.mean(), 'p90 err (m)': np.quantile(e, 0.9),
                      f'vote <= {PRIMARY} m %': 100 * (g['err vote'] <= PRIMARY).mean(),
                      'W+ better than prior %': 100 * g.better.mean(),
                      'AUC of n1 (W+ better)': mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) and len(b) else np.nan,
                      'median cos at truth': g['cos at truth'].median(), 'median eps': g.eps.median(),
                      'median s1': g.s1.median(), 'median Delta_hat 25 m': g.delta_hat_25.median(),
                      'median eps / Delta_hat 25 m': g['eps / Delta_hat 25'].median(),
                      'frames margin 25 m > own eps': int((g.margin_25 > g.eps).sum()),
                      'frames margin 50 m > own eps': int((g.margin_50 > g.eps).sum())})


SUM = pd.DataFrame({k: summary(R[R.density == k]) for k in TOKENS})
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(3))
A = SUM[BASE]
print(f"anchor {BASE}: {A['frames']:.0f} frames, within 25 m {A['<= 25 m %']:.2f} %, median {A['median err (m)']:.1f} m, "
      f"eps {A['median eps']:.3f}, Delta_hat {A['median Delta_hat 25 m']:.3f}; gate_visloc run (10/12/2026) on the same "
      'frames: 1349, 27.65 %, 47.7 m, 0.984, 0.451')


def mcnemar(new, ref):
    """Exact McNemar: (lost, gained, two-sided p) of per-frame hits new against ref."""
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    return b, c, binomtest(c, b + c).pvalue if b + c else 1.0


E = R.set_index(['flight', 'frame', 'density'])['err vote_dense'].unstack('density')
assert len(E) * 2 == len(R) and E.notna().all().all(), 'both densities must cover the same frames'
PAIR = pd.DataFrame({f'<= {t} m': dict(zip(('lost', 'gained', 'p'), mcnemar(E[NEW].to_numpy() <= t, E[BASE].to_numpy() <= t)))
                     for t in THR}).T
PAIR.to_csv(f'{OUT}/paired.csv')
display(PAIR)

BYF = (R.assign(hit=100.0 * (R['err vote_dense'] <= PRIMARY))
       .groupby(['flight', 'density'])
       .agg(frames=('hit', 'size'), within_25=('hit', 'mean'), median_err=('err vote_dense', 'median'),
            cos_truth=('cos at truth', 'median'), eps_over_delta=('eps / Delta_hat 25', 'median'))
       .unstack('density'))
BYF.to_csv(f'{OUT}/by_flight.csv')
display(BYF.round(3))
up, down = int((BYF.within_25[NEW] > BYF.within_25[BASE]).sum()), int((BYF.within_25[NEW] < BYF.within_25[BASE]).sum())
sp = binomtest(up, up + down).pvalue if up + down else 1.0
l, g_, p = PAIR.loc[f'<= {PRIMARY} m']
print(f'PRIMARY: {NEW} vs {BASE}, vote + dense within {PRIMARY} m: {SUM.loc[f"<= {PRIMARY} m %", NEW]:.2f} vs '
      f'{SUM.loc[f"<= {PRIMARY} m %", BASE]:.2f} %, lost {l:.0f} / gained {g_:.0f}, p = {p:.3g}; flights better {up}, '
      f'worse {down}, sign p = {sp:.3g}')
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Đọc kết quả (viết trước khi chạy, chưa có số)

| Kết quả | Kết luận và bước tiếp |
|---|---|
| Dòng ViT-B lệch xa mốc (27,65 %, 47,7 m, $\varepsilon$ 0,984, $\hat\Delta$ 0,451) | Có gì đó khác lần chạy cổng (dữ liệu, thư viện): chưa so được, kiểm tra trước. |
| DINOv2 hơn ở ít nhất 9 trên 10 chuyến (sign p < 0,05) và McNemar p < 0,05 ở 25 m | Mật độ là nút thắt và DINOv2 nới được nó. Chạy đủ $W^+$ và cổng với DINOv2: mọi ảnh, `K_CAM` chọn không nhãn theo số phiếu của chính DINOv2. |
| DINOv2 hơn nhưng chỉ ở 6 đến 8 chuyến | Có dấu hiệu, chưa đủ: một ảnh trên năm chỉ là 29 đến 215 ảnh mỗi chuyến. Chạy đủ mọi ảnh rồi mới kết luận. |
| Không khác, hoặc DINOv2 kém hơn | Đặc trưng tổng quát không bắc được khoảng cách drone ở 300 đến 780 m với ảnh vệ tinh. Bước tiếp: học mật độ trên chính UAV-VisLoc, chia train/test theo chuyến. |
| Cosine tại vị trí thật tăng rõ nhưng tỉ lệ trong 25 m không tăng | Ảnh drone giống bản đồ hơn, nhưng bản đồ cũng giống chính nó hơn ($\hat\Delta$ giảm theo). Thước đo đúng là tỉ số $\varepsilon/\hat\Delta$, không phải riêng $\varepsilon$. |
| Có ảnh với biên $\hat\Delta-s_1$ lớn hơn $\varepsilon$ của chính nó | Lần đầu chứng chỉ tính được có thể mở trên dữ liệu thật. Đếm các ảnh đó và kiểm xem chúng có đúng trong $d_0$ không. |

**Giới hạn.** Một biến thể DINOv2, chọn trước (B/14 có register). Lưới 14 × 14 như ViT-B: DINOv2 có thể tốt hơn ở lưới mịn hơn, nhưng mọi khối $W^+$ đang dùng `G = 14`. `K_CAM` lấy từ lựa chọn của ViT-B. Một ảnh trên năm. Các ảnh liên tiếp chồng nhau. Một vị trí thô mỗi ảnh (một seed).
'''),
]


# ------------------------------------------------------------------ UAV-VisLoc: the gate notebook on DINOv2 tokens, every frame
DINO_ONLY = sub(sub(pick(VISLOC_DINO, 'timm.create_model(DINO')[1], "import timm\n", r'''try:
    import timm
except ImportError:  # --no-deps: keep Kaggle's torch
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'timm'], check=True)
    __import__('importlib').invalidate_caches()
    import timm
IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet normalisation, as DINOv2 was trained
IN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
'''), "TOKENS = {'ViT-B DenseUAV': tokens, 'DINOv2-B/14 reg': tokens_dino}\n"
      "print({k: tuple(run(f, torch.zeros(2, 3, 224, 224, dtype=torch.uint8), 2).shape) for k, f in TOKENS.items()})\n",
      "tokens = tokens_dino  # every token here (drone images and satellite tiles) is DINOv2: tile_set and the loop read `tokens`\n"
      "print(DINO, tuple(run(tokens, torch.zeros(2, 3, 224, 224, dtype=torch.uint8), 2).shape))\n")

VISLOC_GATE_DINO = [
('markdown', r'''
# $W^+$ và cổng tin cậy trên UAV-VisLoc với token DINOv2, mọi ảnh (Kaggle GPU T4 ×2)

**Vì sao.** Lần thử `dino_visloc.ipynb` (10/12/2026: một ảnh trên năm = 1349 ảnh, `K_CAM` cố định) đạt tiêu chí đã chốt trước. Vote + dense trong 25 m tăng từ 27,65 % (ViT-B) lên 39,73 % (DINOv2): mất 109 / được 272, tốt hơn ở 9/10 chuyến (sign p = 0,0215). Bảng quyết định viết trước khi chạy nói bước tiếp là chạy đủ.

Lần thử còn cho hai quan sát chưa được kiểm:
- Với DINOv2, chỉ vote (44,26 %) cao hơn vote + dense (39,73 %).
- AUC của $n_1$ tăng từ 0,867 lên 0,922.

**Notebook này** là `gate_visloc.ipynb`, với mọi token (ảnh drone và ô vệ tinh) là DINOv2-B/14 có register như `dino_visloc.ipynb`. Chạy mọi ảnh. `K_CAM` từng chuyến chọn không nhãn theo số phiếu của chính DINOv2, trên 60 ảnh với 8 giá trị từ 0,45 đến 1,2. Không cần checkpoint ViT-B.

**Ảnh ngoài lần thử: không phải tập xác nhận độc lập.** 1349 ảnh của lần thử (ảnh thứ 0, 5, 10, ... của mỗi chuyến) đã được dùng để quyết định chạy DINOv2, và chính chúng cho thấy vote hơn vote + dense. Các phép thử chính tính trên **các ảnh còn lại** (khoảng 5375 ảnh) để không đếm những ảnh đó hai lần. Bảng cũng báo kết quả trên mọi ảnh.

Nhưng các ảnh còn lại **không độc lập** với lần thử:
- Hai ảnh liên tiếp cách nhau 60 đến 130 m, trong khi mỗi ảnh phủ 200 đến 550 m, nên mỗi ảnh ngoài lần thử chồng lên ảnh của lần thử nằm ngay cạnh nó.
- Chúng thuộc đúng 10 chuyến đó. Đơn vị độc lập là chuyến bay, và cả 10 chuyến đều đã có trong lần thử.

Vì vậy lần chạy này là **phép đo đầy đủ trên cùng các chuyến**, không phải một lần lặp lại độc lập. Bằng chứng cho DINOv2 vẫn là 9/10 chuyến của lần thử; notebook này kiểm xem kết quả đó có giữ được trên mọi ảnh không. Xác nhận độc lập cần chuyến bay hoặc bộ dữ liệu khác.

**Giao thức** (chốt trước khi chạy):
- **Kết quả chính 1 (mật độ):** DINOv2 so với ViT-B, vote + dense trong 25 m, trên các ảnh ngoài lần thử: McNemar chính xác và sign test qua 10 chuyến.
  - ViT-B là lần chạy `gate_visloc.ipynb` ngày 10/12. Thêm output của lần chạy đó làm input (*Add Input* → notebook đó; cần thư mục `visloc_gate/`) thì notebook tự ghép theo (chuyến, ảnh).
  - Không thêm thì kết quả chính 1 được tính sau, từ hai file `per_frame.csv`.
- **Kết quả chính 2 (cổng):** cổng $n_1$ với ngưỡng bỏ một chuyến so với luôn tin $W^+$, trên sai số trung bình của từng chuyến (sign test qua 10 chuyến). Với ViT-B, kết quả này (10/10 chuyến) chỉ được tính sau khi chạy; ở đây nó được chốt trước.
- **Phụ:**
  - vote so với vote + dense (trên các ảnh ngoài lần thử);
  - cổng $n_1$ đặt trên câu trả lời vote;
  - p90 của từng chuyến;
  - mọi bảng của `gate_visloc.ipynb` (AUC các tín hiệu, cổng chứng chỉ, kiểm mệnh đề).

**Settings:** Accelerator `GPU T4 x2`, Internet `On` (ô DEM, trọng số DINOv2 từ Hugging Face qua timm). Input: dataset `hailong1610/uav-visloc-dataset`; tuỳ chọn: output của lần chạy `gate_visloc.ipynb` (ViT-B). *Save & Run All*. Không train. Thời gian chưa đo; lần chạy cổng với ViT-B mất 3,6 giờ.

**Output** `/kaggle/working/visloc_gate_dino/`: như `gate_visloc.ipynb` (`nuances.csv`, `by_k_cam.csv`, `per_frame.csv`, `signals.csv`, `gates.csv`, `gates_by_flight.csv`, `certificate.csv`, `risk_coverage.png`), thêm `tests.csv` và `errors.csv`.
'''),
('code', SETUP.replace('@OUT@', 'visloc_gate_dino')),
pick(VISLOC_GATE, '## 1. Các khối'),
('code', WPLUS_CORE),
('code', GATE_CORE),
pick(VISLOC, '## 2. Dữ liệu'),
pick(VISLOC, 'def flight(fl)'),
pick(VISLOC, 'elevation-tiles-prod'),
pick(VISLOC, 'NU = []'),
('markdown', r'''
## 3. DINOv2 (mọi token của notebook)

Như Mục 3b của `dino_visloc.ipynb`: `vit_base_patch14_reg4_dinov2.lvd142m` của timm, không train. Ảnh 224 px thu về 196 px, ra lưới 14 × 14 token như ViT-B. Patch token sau LayerNorm cuối, bỏ token lớp và 4 register. Gán `tokens = tokens_dino`, nên mọi ô phía sau (token ảnh drone, `tile_set`) dùng DINOv2.
'''),
('code', DINO_ONLY),
pick(VISLOC_GATE, '## 4. Chọn `K_CAM`'),
pick(VISLOC_GATE, 'def localize_all'),
pick(VISLOC_GATE, '## 5. Kết quả'),
pick(VISLOC_GATE, 'GATES = pd.DataFrame.from_dict'),
('markdown', r'''
## 5b. Các phép thử chốt trước

- `tests.csv`: mỗi dòng một phép thử. `new` và `ref` là tỉ lệ (%) với các phép thử trong 25 hoặc 50 m, và là sai số (m) với các phép thử về sai số. `lost` / `gained` là McNemar chính xác; `flights better` / `flights worse` là số chuyến `new` tốt hơn / kém hơn `ref`, kèm sign test.
- `errors.csv`: sai số của câu trả lời cuối cùng, cho luôn tin vote + dense, cổng $n_1$ trên vote + dense, luôn tin vote, cổng $n_1$ trên vote, luôn giữ vị trí thô.
'''),
('code', r'''
VIT_RUN = sorted(glob.glob(f'{INPUT}/**/visloc_gate/per_frame.csv', recursive=True))  # the ViT-B gate run, if attached
R['qi'] = R.groupby('flight').cumcount() * FRAME_STEP  # frame index in its flight table (rows are in flight order)
conf = (R.qi % 5 != 0).to_numpy()                     # outside the dino_visloc pilot (every 5th frame); same flights: not independent
every = np.ones(len(R), bool)
ev = R['err vote'].to_numpy()


def by_flight(a, b, mask, agg='mean', lower=False):
    """Flights where the per-flight agg of a beats that of b (larger, or smaller if lower), flights where it loses, and
    the two-sided sign test p."""
    d = pd.DataFrame({'fl': FL[mask], 'a': a[mask], 'b': b[mask]}).groupby('fl').agg(agg)
    up, down = int((d.a > d.b).sum()), int((d.a < d.b).sum())
    up, down = (down, up) if lower else (up, down)
    return {'flights better': up, 'flights worse': down, 'sign p': binomtest(up, up + down).pvalue if up + down else 1.0}


def hits_test(name, new, ref, mask):
    l, g, p = mcnemar(new[mask], ref[mask])
    return {'test': name, 'frames': int(mask.sum()), 'new': 100 * new[mask].mean(), 'ref': 100 * ref[mask].mean(),
            'lost': l, 'gained': g, 'p': p, **by_flight(new.astype(float), ref.astype(float), mask)}


TESTS = []
if VIT_RUN:
    V = pd.read_csv(VIT_RUN[0], dtype={'flight': str}).set_index(['flight', 'frame'])['err vote_dense']
    ev_vit = V.reindex(pd.MultiIndex.from_frame(R[['flight', 'frame']])).to_numpy()
    assert len(V) == len(R) and not np.isnan(ev_vit).any(), 'the ViT-B gate run must cover the same frames'
    TESTS += [hits_test(f'PRIMARY 1: DINOv2 vs ViT-B, vote + dense <= {PRIMARY} m, outside the pilot', ew <= PRIMARY,
                        ev_vit <= PRIMARY, conf),
              hits_test(f'DINOv2 vs ViT-B, vote + dense <= {PRIMARY} m, every frame', ew <= PRIMARY, ev_vit <= PRIMARY, every),
              hits_test('DINOv2 vs ViT-B, vote + dense <= 50 m, every frame', ew <= 50, ev_vit <= 50, every)]
else:
    print('the ViT-B gate run (visloc_gate/per_frame.csv) is not attached: PRIMARY 1 is computed afterwards from both files')
eg = np.where(OPEN[SUP_GATE], ew, ep)
TESTS += [{'test': 'PRIMARY 2: n1 gate (LOFO) vs always W+, mean error by flight (m)', 'frames': len(R), 'new': eg.mean(),
           'ref': ew.mean(), **by_flight(eg, ew, every, lower=True)},
          {'test': 'n1 gate (LOFO) vs always W+, p90 error by flight (m)', 'frames': len(R), 'new': np.quantile(eg, 0.9),
           'ref': np.quantile(ew, 0.9), **by_flight(eg, ew, every, lambda s: s.quantile(0.9), True)},
          hits_test(f'vote vs vote + dense, <= {PRIMARY} m, outside the pilot', ev <= PRIMARY, ew <= PRIMARY, conf),
          hits_test(f'vote vs vote + dense, <= {PRIMARY} m, every frame', ev <= PRIMARY, ew <= PRIMARY, every)]
TESTS = pd.DataFrame(TESTS).set_index('test')
TESTS.to_csv(f'{OUT}/tests.csv')
display(TESTS.round(4))

xv, better_v = np.where(ans, R.support.to_numpy(float), -np.inf), ev < ep  # the same n1 gate, on the vote answer
open_v = lofo(lambda tr, te: ans[te] & (xv[te] >= best_tau(xv[tr], better_v[tr])))
ERRS = {}
for k, (o, a) in {'always vote + dense': (ans, ew), 'n1 gate on vote + dense (LOFO)': (OPEN[SUP_GATE], ew),
                  'always vote': (ans, ev), 'n1 gate on vote (LOFO)': (open_v, ev),
                  'always prior': (np.zeros(len(R), bool), ew)}.items():
    e = np.where(o, a, ep)
    ERRS[k] = {'coverage %': 100 * o.mean(), f'<= {PRIMARY} m %': 100 * (e <= PRIMARY).mean(), '<= 50 m %': 100 * (e <= 50).mean(),
               'median (m)': np.median(e), 'mean (m)': e.mean(), 'p90 (m)': np.quantile(e, 0.9), '> 200 m %': 100 * (e > 200).mean()}
ERRS = pd.DataFrame(ERRS).T
ERRS.to_csv(f'{OUT}/errors.csv')
display(ERRS.round(2))
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Đọc kết quả (viết trước khi chạy, chưa có số)

| Kết quả | Kết luận |
|---|---|
| Kết quả chính 1 đạt: McNemar p < 0,05 và ít nhất 9/10 chuyến (sign p < 0,05), trên các ảnh ngoài lần thử | Kết quả của lần thử giữ được trên mọi ảnh của cùng 10 chuyến. Dùng DINOv2 cho các lần chạy UAV-VisLoc sau; số báo cáo là số trên mọi ảnh của notebook này, kèm ghi chú rằng DINOv2 được chọn sau một lần thử trên chính các chuyến này. Chưa có xác nhận độc lập (cần chuyến bay hoặc bộ dữ liệu khác). |
| Kết quả chính 1 không đạt | Lợi thế của lần thử không giữ được trên các ảnh còn lại, dù chúng chồng lên ảnh của lần thử: tập một trên năm đã lạc quan. Giữ kết luận "chưa rõ" và chưa thay mật độ. |
| Kết quả chính 2 đạt (ít nhất 9/10 chuyến có sai số trung bình thấp hơn) | Cổng $n_1$ giảm sai số trung bình trên mật độ thứ hai, lần này được chốt trước. |
| Vote hơn vote + dense trên các ảnh ngoài lần thử (McNemar p < 0,05, đa số chuyến) | Với DINOv2, bước kiểm dày (cosine trung bình) chọn sai cụm nhiều hơn là sửa đúng. Câu trả lời nên là vote, có cổng trên vote (dòng `n1 gate on vote` của `errors.csv`). Muốn báo như kết quả chính thì cần một lần chạy chốt trước, trên chuyến bay hoặc bộ dữ liệu khác. |
| Cổng chứng chỉ vẫn đóng mọi ảnh | Như dự đoán từ lần thử: $\varepsilon/\hat\Delta$ = 1,83, trong khi chứng chỉ cần dưới 0,5. |

**Giới hạn.** Như `gate_visloc.ipynb`. Thêm:
- Ảnh ngoài lần thử thuộc cùng 10 chuyến và chồng lên ảnh của lần thử, nên không độc lập với lần thử (xem đầu notebook).
- Một biến thể DINOv2, ở lưới 14 × 14.
- ViT-B và DINOv2 có thể chọn `K_CAM` khác nhau cho cùng một chuyến, nên phép so 1 là so cả hai quy trình chứ không riêng mật độ.
- Giao thức mô phỏng: vị trí thô luôn lệch đúng $0{,}2V$, và vùng tìm bán kính $V$ luôn chứa vị trí thật. Cổng được so với một vị trí thô có sai số cố định mà giao thức tự đặt, nên lợi ích của cổng phụ thuộc giả định này; ngoài thực tế độ trôi không biết trước và có thể vượt vùng tìm.
- Bộ lọc "ảnh ngoài bản đồ" dùng vị trí thật. Nhưng 6 ảnh nó loại (chuyến 06: 344 ảnh, dùng 338) cũng nằm ngoài dải AGL, một bộ lọc không dùng nhãn, nên không ảnh nào bị loại chỉ vì nhãn.
'''),
]


# ------------------------------------------------------------------ Hierarchical Spatial Discrimination (Li et al. 2026) on DenseUAV
HSD = [
('markdown', r'''
# Hierarchical Spatial Discrimination (Li và cs., 2026) trên DenseUAV (Kaggle GPU T4 ×2)

**Bài báo.** Q. Li, H. Liu, J. Zhang, B. Li, J. Liu, *Hierarchical Spatial Discrimination for UAV Geo-Localization Under Continuous-Coverage Partial Matching*, Remote Sens. 2026, 18, 3368. Mỗi tầng của pipeline có một phần:
- **Đặc trưng:** ViT-B, token sau khối "9" thay vì khối cuối, gộp bằng trung bình (GAP); không thêm tham số.
- **Huấn luyện, DCM (đóng góp chính):** đầu mỗi epoch, ái lực giữa các ảnh vệ tinh $a(i,j;e)=(1-\alpha_e)\cos(f_i,f_j)\,d_{\rm norm}(i,j)+\alpha_e\cos(f_i,f_j)$ với $\alpha_e=\mathrm{clamp}\big(\tfrac{e-E_{\rm start}}{E_{\rm end}-E_{\rm start}},0,1\big)$; chia tham lam thành các nhóm $B$ ảnh có ái lực lớn (Algorithm 1) rồi xếp các cặp của cùng nhóm vào cùng batch. Đầu quá trình là "giống nhau nhưng ở xa", cuối là "giống nhau", thường là ô kề.
- **Suy luận, SOEM (0,08 M tham số):** token khối 9 gộp về lưới $16\times16$; $S=\hat Z_d\hat Z_s^\top/\tau$; Dual-Softmax $M=\mathrm{softmax}_{\rm hàng}(S)\odot\mathrm{softmax}_{\rm cột}(S)$; độ tin cậy từng vùng $c_i=\mathrm{softmax}(\beta M_{i,:})^\top M_{i,:}$; CNN nhỏ rồi MLP cho $\hat y_{\rm IoU}$. Xếp lại top-$K$: $s_{\rm final}=(1-\gamma)s_{\rm global}+\gamma\hat y_{\rm IoU}$, $\gamma=0{,}95$, $K=10$.
- **Hai giai đoạn:** (1) đóng băng backbone, chỉ học SOEM, batch ngẫu nhiên; (2) học cả hai với batch của DCM, mất mát $\mathcal L_{\rm W\text{-}InfoNCE}+\lambda\mathcal L_{\rm SOEM}$ (W-InfoNCE của Game4Loc: cặp chồng một phần là dương mềm).
- DenseUAV không có IoU, nên dùng proxy $\tilde y=\max(0,1-d/80\,\mathrm m)$ và tối đa 5 địa điểm lân cận làm cặp bán dương.
- Bảng 2 của bài báo: R@1 $94{,}55$ (không xếp lại), $96{,}22$ (+SOEM); SDM@1 $95{,}96 / 97{,}31$; SDM@3 $90{,}05 / 93{,}57$.

**So với dự án.** Trên cùng 2331 query và giao thức DenseUAV gốc (gallery 3033 địa điểm × 6 ảnh): tầng 1 ViT-B D4 + DBA $90{,}26$, hybrid của densev4 $94{,}17$, $W^+$ vote + dense $95{,}50$ (`wplus_denseuav.ipynb`, 25/11/2026). Bài báo báo $96{,}22$, cao hơn mọi số của dự án. Notebook này chạy lại công thức của họ để so cặp từng query.

**Mã của tác giả** (`anonymous.4open.science/r/Hierarchical-Spatial-Discrimination-GL-B7D4`, ảnh chụp 19/07/2026). Đã đọc README, `train_two_stage_dualsoft.py`, `train_denseuav.py`, `scripts/generate_denseuav_json.py` và `game4loc/` (`models/model.py`, `loss.py`, `trainer/trainer.py`, `sampler/ogc_sampler.py`, `dataset/denseuav_gta.py`, `dataset/gta.py`, `evaluate/university.py`). Notebook viết lại đúng phần mà lệnh DenseUAV trong README dùng, không clone repo. Mã và văn bản lệch nhau nhiều chỗ. Số $96{,}22$ do mã tạo ra, nên notebook theo mã, trừ hai chỗ in đậm:

| Mục | Bài báo (văn bản) | Mã + lệnh README | Notebook |
|---|---|---|---|
| Backbone | ViT-Base, ImageNet-1K, timm | `vit_base_patch16_rope_reg1_gap_256.sbb_in1k` (RoPE, 1 register token), ảnh 384 | như mã |
| "Lớp 9" | khối thứ 9 | chỉ số 9 đếm từ 0, tức khối thứ 10 (Mục 4.7: "ten transformer blocks") | như mã; bỏ 2 khối sau, chính xác vì chúng chạy sau khối 9 |
| Giai đoạn 1 | 5 epoch, lr $10^{-4}$, batch 128, MSE | 5 epoch, batch 48, lr của SOEM $10^{-3}$, $\lambda=0{,}5$, smooth-L1 trọng số $0{,}25+0{,}75y$ | như mã |
| Checkpoint giai đoạn 1 | | chọn theo R@1 trên test (không đổi, vì backbone đông băng) | epoch cuối |
| Giai đoạn 2 | 10 epoch, lr $5\cdot10^{-5}$, batch 48, $\lambda=1$ | 10 epoch, lr backbone $10^{-4}$ (README không truyền `--stage2_lr`), lr SOEM $5\cdot10^{-4}$, $\lambda=0{,}1$ (mặc định) | như mã |
| Nhãn SOEM trên DenseUAV | proxy khoảng cách $\tilde y$ | ma trận đơn vị: cặp của chính batch là 1, 3 cặp ngẫu nhiên khác là 0 (không có `--use_soft_label`) | như mã |
| Cặp bán dương | $D=80$ m, tối đa 5 địa điểm | docstring của script gọi `--tile_diameter 100`, mặc định tối đa 30; README không ghi lệnh tạo json | **theo bài báo**: 80 m, 5 (mặc định); đặt `D_PROXY, N_NEIGH` = 100, 30 ở ô cấu hình (hoặc biến môi trường `HSD_D`, `HSD_NEIGH`) để chạy như script, khoảng gấp 4 số cặp mỗi epoch |
| $d_{\rm norm}$ của DCM | khoảng cách giữa tâm các ô | bảng GPS chỉ có tên `H*.tif`, nên mọi ảnh `H*_old.tif` nhận toạ độ (0, 0) | **theo bài báo**: mọi ảnh của một địa điểm lấy GPS của địa điểm đó |
| Điểm xếp lại | $(1-\gamma)s_{\rm global}+\gamma\hat y$ | trong top-$K$: chuẩn hoá min-max từng loại điểm rồi trộn với $\alpha=1-\gamma=0{,}05$, cộng $\max s_{\rm global}$ | như mã |
| Gallery khi đánh giá | nhãn của benchmark | 2256 địa điểm không có query (ảnh vệ tinh của tập train) mang nhãn −1 và bị bỏ khỏi xếp hạng | báo cả hai |
| Tăng cường ảnh | | `ImageCompression` trước `Resize`, trên ảnh gốc | sau `Resize`: ảnh được thu về $384\times384$ một lần, vì giải mã ảnh gốc ở mỗi lần lấy mẫu là quá chậm với 4 vCPU |
| Lưới SOEM | "từ $16\times16$ về $G\times G$" | $24\times24$ token về $16\times16$ | như mã |
| GPU | 1 RTX 4090 | | 2 T4, `DataParallel`; mất mát vẫn tính trên cả batch 48 |

**Giao thức đánh giá.** `DenseUAVDatasetEval` của tác giả gắn nhãn −1 cho mọi ảnh gallery mà địa điểm không có query, và `compute_mAP` bỏ chúng khỏi xếp hạng: gallery chỉ còn 777 địa điểm (4662 ảnh) thay vì 3033 (18198). `test.py` của DenseUAV và mọi số của dự án xếp hạng trên cả 3033 địa điểm. Notebook tính cả hai trên cùng một ma trận điểm: **giao thức gốc** (để so với dự án) và **giao thức của tác giả** (để so với Bảng 2). Như trong mã, top-$K$ để xếp lại lấy trên toàn gallery.

**Chốt trước khi chạy.** Mọi thông số như bảng; trọng số sau epoch cuối (README đánh giá `weights_e10`), không đánh giá trên test trong lúc học; $\gamma=0{,}95$, $K=10$ lấy từ bài báo; seed 1 như `train_denseuav.py` (dãy ngẫu nhiên của họ không tái tạo được). **Kết quả chính:** R@1 sau SOEM theo giao thức gốc. So cặp bằng McNemar chính xác với chính mô hình trước khi xếp lại, và với mọi dòng `...: place` trong `per_query.csv` của các notebook DenseUAV trước nếu được gắn (tầng 1, hybrid, $W^+$). Bảng quét $\gamma$ ở $K=10$ là chọn trên tập test, chỉ để tham khảo.

**Settings:** Accelerator `GPU T4 x2`, Internet `On` (pip và trọng số timm), Input: dataset `netvoych1k/denseuav`; nên gắn thêm output của `wplus_denseuav.ipynb` (bản chạy 25/11) để có `per_query.csv` so cặp. *Save & Run All*.

**Thời gian (chưa đo trên T4).** Mỗi epoch khoảng 108 nghìn cặp: 2256 địa điểm × 3 độ cao × (6 ảnh vệ tinh của chính nó + 2 ảnh × 5 lân cận), tức khoảng 216 nghìn ảnh 384 px. Ngoại suy từ RTX 4060 (44,6 ảnh/s khi học, 143 ảnh/s khi suy luận; trọng số ngẫu nhiên): giai đoạn 1 khoảng 2 giờ, giai đoạn 2 khoảng 1,3 giờ mỗi epoch, tổng 14 đến 18 giờ, hơn một phiên 12 giờ của Kaggle. Notebook lưu `ckpt.pt` sau mỗi epoch và tự dừng, không báo lỗi, khi epoch kế tiếp có thể vượt 11,3 giờ. Khi đó: gắn output của phiên vừa xong làm Input rồi *Save & Run All* lại; notebook học tiếp từ epoch đã lưu (ảnh được giải mã lại, khoảng 10 phút). Gắn một output có `weights_final.pt` thì notebook chỉ đánh giá.

**Output** `/kaggle/working/hsd/`: `train_log.csv`, `summary.csv`, `paired.csv`, `by_height.csv`, `gamma_sweep.csv`, `per_query.csv`, `top10.npz` (top-10, điểm global, điểm SOEM), `weights_final.pt`; `ckpt.pt` khi chưa học xong.
'''),
('code', SETUP.replace('@OUT@', 'hsd')),
('code', r'''
T0 = time.time()  # the time guard counts from here: Kaggle ends a session at 12 h
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
if 'DENSEUAV_ROOT' not in os.environ:  # Kaggle. timm as in the paper; albumentations 1.4 takes the authors' arguments
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm==1.0.24', 'albumentations==1.4.24'], check=True)
import random, shutil, warnings
from collections import deque
import cv2
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy.stats import mannwhitneyu
from torch import nn
warnings.filterwarnings('ignore', module='albumentations')
print('timm', timm.__version__, '| albumentations', A.__version__)

MODEL = 'vit_base_patch16_rope_reg1_gap_256.sbb_in1k'  # README of the authors' code; the text says only "ViT-Base, IN-1K"
PRETRAINED = os.environ.get('HSD_PRETRAINED', '1') == '1'  # the local dry run sets 0: no weights downloaded on the laptop
IMG, LAYER, GRID = 384, 9, 16  # input side; tokens after block index 9 (0-based: the 10th block); SOEM regions GRID x GRID
MEAN = STD = (0.5, 0.5, 0.5)   # timm data config of MODEL
BATCH = int(os.environ.get('HSD_BATCH', 48))
EPOCHS = tuple(int(e) for e in os.environ.get('HSD_EPOCHS', '5,10').split(','))  # stage 1 (SOEM warm-up), stage 2 (joint, DCM)
LR, LR_HEAD = 1e-4, (1e-3, 5e-4)  # --lr 1e-4 in both stages (no --stage2_lr); SOEM head: 10 x lr, then half of that
LAMBDA = (0.5, 0.1)            # SOEM loss weight per stage: the orchestrator's defaults, the README passes neither (text: 1.0)
WD, WARMUP, CLIP = 0.01, 0.1, 100.0  # AdamW weight decay, warm-up epochs of the cosine schedule, gradient value clip
K_SOFT = 1.0                   # W-InfoNCE sharpness k on DenseUAV
# overlap proxy max(0, 1 - d / D) and neighbour places per drone image: paper text 80 m / 5 (default);
# the json script's documented call 100 m / 30 (HSD_D=100 HSD_NEIGH=30, ~4x the pairs per epoch)
D_PROXY, N_NEIGH = float(os.environ.get('HSD_D', 80)), int(os.environ.get('HSD_NEIGH', 5))
TAU, BETA = 0.1, 50.0          # Dual-Softmax temperature, soft-argmax sharpness
GAMMA, TOP_K = 0.95, 10        # re-ranking weight (README: --alpha_sweep 0.05 = 1 - gamma) and re-ranked candidates
SEED = 1                       # Configuration.seed of train_denseuav.py
WORKERS = int(os.environ.get('HSD_WORKERS', min(4, os.cpu_count())))
LIMIT_S = 3600 * float(os.environ.get('HSD_HOURS', 11.3))
random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True  # as setup_system of the authors' code
'''),
('markdown', r'''
## 1. Các thành phần và tự kiểm (không cần dữ liệu)

- `DualSoftmaxIoUHead`: chép nguyên từ `game4loc/models/model.py` (CNN $1\to16\to8\to1$ với hai kernel $3\times3$ và một $1\times1$, MLP $256\to256\to64\to1$, sigmoid; 83 610 tham số).
- `HSD`: backbone dùng chung cho hai view, cắt sau khối 9; descriptor = `fc_norm`(trung bình patch token), đầu vào SOEM = cùng các token gộp trung bình từ $24\times24$ về $16\times16$.
- `winfonce`: `WeightedInfoNCE` của tác giả. Hàng $i$ là entropy chéo tới cặp của chính nó với trọng số $1-\varepsilon_i$ cộng entropy chéo tới phân phối đều với trọng số $\varepsilon_i$, $\varepsilon_i=1-\sigma(k\,w_i)$; lấy trung bình hai chiều drone→vệ tinh và ngược lại.
- `soem_pairs`: mỗi drone với ảnh vệ tinh của chính cặp nó (nhãn 1) và 3 ảnh vệ tinh khác trong batch (nhãn 0).
- `mes`: xáo trộn loại trừ của `DenseUAVGTADatasetTrain.shuffle`. Một cặp vào batch đang mở nếu drone và ảnh vệ tinh của nó chưa bị chặn; khi vào, nó chặn mọi ảnh vệ tinh ghép với drone của nó và mọi drone ghép với ảnh vệ tinh của nó. Chỉ giữ các batch đủ $B$ cặp.
- `cliques`, `clique_order`: Algorithm 1 (`greedy_weighted_sampling`, `_cliques_to_pair_order` với `hard_ratio` 1). Ma trận bị che được cập nhật tại chỗ thay vì chép lại cho mỗi nhóm, nên cho đúng các lựa chọn của mã gốc, kể cả khi bằng nhau.
- `rerank`: `dualsoft_rerank` của `evaluate/university.py`.

Ô tự kiểm so `winfonce`, `cliques`, `rerank` với vòng lặp chép nguyên từ mã của tác giả; kiểm tính chất loại trừ của `mes`; và kiểm rằng cắt backbone sau khối 9 cho đúng token mà mã gốc lấy ở khối 9 của mô hình đủ 12 khối (trọng số ngẫu nhiên, không tải gì).
'''),
('code', r'''
class DualSoftmaxIoUHead(nn.Module):
    """SOEM head, copied from game4loc/models/model.py of the authors' code."""

    def __init__(self, n_regions=GRID * GRID, temperature=TAU, sharpness=BETA):
        super().__init__()
        self.temperature, self.sharpness, self.grid_size = temperature, sharpness, int(round(n_regions ** 0.5))
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False), nn.ReLU(),
            nn.Conv2d(16, 8, kernel_size=3, padding=1, bias=False), nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1, bias=True))
        nn.init.constant_(self.spatial_encoder[0].weight, 1.0 / 9.0)
        self.calibrate = nn.Sequential(nn.Linear(n_regions, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(),
                                       nn.Linear(64, 1), nn.Sigmoid())
        for i in (0, 2, 4):
            nn.init.xavier_uniform_(self.calibrate[i].weight)
        nn.init.constant_(self.calibrate[4].bias, -1.5)

    def forward(self, d_pooled, s_pooled):
        bsz, n_regions, _ = d_pooled.shape
        g = self.grid_size
        sim = torch.bmm(F.normalize(d_pooled, p=2, dim=-1), F.normalize(s_pooled, p=2, dim=-1).transpose(1, 2)) / self.temperature
        mutual = F.softmax(sim, dim=2) * F.softmax(sim, dim=1)
        confident_sim = (F.softmax(mutual * self.sharpness, dim=2) * mutual).sum(dim=2)
        encoded = self.spatial_encoder(confident_sim.view(bsz, 1, g, g))
        return self.calibrate(encoded.view(bsz, n_regions)).squeeze(-1)


class HSD(nn.Module):
    """DesModel of the authors' code as the DenseUAV run uses it: one backbone for both views, cut after block LAYER (the
    later blocks only run after it, so the cut is exact); global descriptor = fc_norm(mean of the patch tokens); SOEM
    input = the same tokens average-pooled from 24 x 24 to GRID x GRID; logit scale of the contrastive loss; SOEM head."""

    def __init__(self, pretrained=PRETRAINED):
        super().__init__()
        self.backbone = timm.create_model(MODEL, pretrained=pretrained, num_classes=0, img_size=IMG)
        assert isinstance(self.backbone.norm, nn.Identity) and self.backbone.num_prefix_tokens == 1  # GAP model, 1 register
        self.backbone.blocks = self.backbone.blocks[:LAYER + 1]
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.head = DualSoftmaxIoUHead()

    def forward(self, x, pooled=True):
        t = self.backbone.forward_features(x)[:, self.backbone.num_prefix_tokens:]  # (B, 576, 768)
        f = self.backbone.fc_norm(t.mean(1))
        if not pooled:
            return f
        g = int(round(t.shape[1] ** 0.5))
        return f, F.adaptive_avg_pool2d(t.transpose(1, 2).reshape(len(t), -1, g, g), GRID).flatten(2).transpose(1, 2)


def winfonce(f1, f2, scale, w, k=K_SOFT):
    """WeightedInfoNCE of the authors' loss.py, vectorised."""
    S = scale * F.normalize(f1, dim=-1) @ F.normalize(f2, dim=-1).T
    eps = 1 - torch.sigmoid(k * w)
    one = lambda S: ((1 - eps) * (torch.logsumexp(S, 1) - S.diagonal()) + eps * (torch.logsumexp(S, 1) - S.mean(1))).mean()
    return (one(S) + one(S.T)) / 2


def soem_pairs(n, dev, n_neg=3):
    """sample_dualsoft_pairs of the trainer with the identity IoU matrix (DenseUAV run, no --use_soft_label): every drone
    with its own satellite image (target 1) and n_neg other satellite images of the batch drawn at random (target 0)."""
    i = torch.arange(n, device=dev)
    other = torch.rand(n, n, device=dev).fill_diagonal_(2).argsort(1)[:, :n_neg]  # the diagonal sorts last: never drawn
    return (torch.cat([i, i.repeat_interleave(n_neg)]), torch.cat([i, other.reshape(-1)]),
            torch.cat([torch.ones(n, device=dev), torch.zeros(n * n_neg, device=dev)]))


def mes(order, d2s, s2d, B=BATCH):
    """DenseUAVGTADatasetTrain.shuffle: pairs (drone, satellite, weight) taken in order; a blocked pair goes to the back of
    the queue, 16384 misses in a row end the epoch, an unfinished last batch is dropped."""
    pool, seen, out, cur, sb, db, miss = deque(order), set(), [], [], set(), set(), 0
    while pool:
        p = pool.popleft()
        d, s = p[0], p[1]
        if d not in db and s not in sb and (d, s) not in seen:
            cur.append(p)
            seen.add((d, s))
            sb |= d2s[d]
            db |= s2d[s]
            miss = 0
        else:
            if (d, s) not in seen:
                pool.append(p)
            miss += 1
            if miss >= 16384:
                break
        if len(cur) >= B:
            out += cur
            cur, sb, db = [], set(), set()
    return out


def cliques(W, B=BATCH):
    """greedy_weighted_sampling of the authors' ogc_sampler.py (Algorithm 1) with the masked matrix kept up to date in
    place instead of rebuilt for every clique."""
    n = len(W)
    Wm, free, out = W.copy(), np.ones(n, bool), []
    np.fill_diagonal(Wm, -np.inf)

    def take(k):
        free[k] = False
        Wm[k] = -np.inf
        Wm[:, k] = -np.inf

    while free.sum() >= B:
        i, j = divmod(int(np.argmax(Wm)), n)
        if Wm[i, j] == -np.inf:
            break
        c, mask = [i, j], np.zeros(n, bool)
        mask[[i, j]] = True
        take(i), take(j)
        while len(c) < B and free.any():
            s = W[:, mask].sum(axis=1)  # the same expression as the original, so the same rounding
            s[~free] = -np.inf
            s[mask] = -np.inf
            k = int(np.argmax(s))
            if s[k] == -np.inf:
                break
            c.append(k)
            mask[k] = True
            take(k)
        out.append(c)
    return out


def clique_order(cl, pairs):
    """_cliques_to_pair_order with hard_ratio 1: pairs grouped by the clique of their satellite image and shuffled inside
    it, clique after clique; pairs whose satellite image is in no clique (fewer than B were left) shuffled at the end."""
    of = {s: c for c, members in enumerate(cl) for s in members}
    groups, rest = [[] for _ in cl], []
    for p in pairs:
        (groups[of[p[1]]] if p[1] in of else rest).append(p)
    for g in groups:
        random.shuffle(g)
    random.shuffle(rest)
    return [p for g in groups for p in g] + rest


def rerank(S, top, r, alpha=1 - GAMMA):
    """dualsoft_rerank of the authors' evaluate/university.py: inside each query's top-K, min-max normalise the global and
    the SOEM scores, blend them alpha : 1 - alpha, and lift the list above the rest of the gallery (max global + blend)."""
    g = np.take_along_axis(S, top, 1)
    nrm = lambda a: (a - a.min(1, keepdims=True)) / (a.max(1, keepdims=True) - a.min(1, keepdims=True) + 1e-8)
    out = S.copy()
    np.put_along_axis(out, top, g.max(1, keepdims=True) + alpha * nrm(g) + (1 - alpha) * nrm(r), 1)
    return out


def hav(a, b, R=6371000.0):
    """Haversine distance (m) between (lon, lat) degree arrays, broadcast over the leading axes."""
    a, b = np.radians(a), np.radians(b)
    h = np.sin((b[..., 1] - a[..., 1]) / 2) ** 2 + np.cos(a[..., 1]) * np.cos(b[..., 1]) * np.sin((b[..., 0] - a[..., 0]) / 2) ** 2
    return 2 * R * np.arctan2(np.sqrt(h), np.sqrt(1 - h))


def mcnemar(new, ref):
    """Exact McNemar: (lost, gained, two-sided p) of per-query top-1 hits new against ref."""
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    return b, c, binomtest(c, b + c).pvalue if b + c else 1.0


def selfcheck_hsd():
    g, rng = torch.Generator().manual_seed(0), np.random.default_rng(0)
    # 1. W-InfoNCE against WeightedInfoNCE.loss of the authors' loss.py (loop copied)
    f1, f2, w = torch.randn(6, 8, generator=g), torch.randn(6, 8, generator=g), torch.rand(6, generator=g)
    S = 14.3 * F.normalize(f1, dim=-1) @ F.normalize(f2, dim=-1).T
    eps = 1. - 1. / (1 + torch.exp(-K_SOFT * w))

    def loss_ref(similarity_matrix, eps_all):
        n, total_loss = similarity_matrix.shape[0], 0.0
        for i in range(n):
            total_loss += (1 - eps_all[i]) * (-1. * similarity_matrix[i, i] + torch.logsumexp(similarity_matrix[i, :], dim=0))
            total_loss += eps_all[i] * (-1. / n * similarity_matrix[i, :].sum() + torch.logsumexp(similarity_matrix[i, :], dim=0))
        return total_loss / n

    assert torch.allclose(winfonce(f1, f2, torch.tensor(14.3), w), (loss_ref(S, eps) + loss_ref(S.T, eps)) / 2, atol=1e-5)

    # 2. cliques against greedy_weighted_sampling of the authors' ogc_sampler.py (copied)
    def gws_ref(W, clique_size):
        n = W.shape[0]
        available = np.ones(n, dtype=bool)
        out = []
        while available.sum() >= clique_size:
            W_masked = W.copy()
            W_masked[~available] = -np.inf
            W_masked[:, ~available] = -np.inf
            np.fill_diagonal(W_masked, -np.inf)
            seed_i, seed_j = divmod(np.argmax(W_masked), n)
            if W_masked[seed_i, seed_j] == -np.inf:
                break
            clique = [seed_i, seed_j]
            available[seed_i] = available[seed_j] = False
            while len(clique) < clique_size and available.any():
                clique_mask = np.zeros(n, dtype=bool)
                clique_mask[clique] = True
                scores = W[:, clique_mask].sum(axis=1)
                scores[~available] = -np.inf
                scores[clique_mask] = -np.inf
                best_c = np.argmax(scores)
                if scores[best_c] == -np.inf:
                    break
                clique.append(best_c)
                available[best_c] = False
            out.append([int(c) for c in clique])
        return out

    W = rng.random((101, 101)).astype(np.float32)
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    assert cliques(W, 8) == gws_ref(W, 8)

    # 3. MES: inside a batch no later pair touches what an earlier pair blocked
    d2s = {d: set(rng.choice(60, 8, replace=False).tolist()) for d in range(30)}
    s2d = {}
    for d, ss in d2s.items():
        for s in ss:
            s2d.setdefault(s, set()).add(d)
    out = mes([(d, s, 1.0) for d in d2s for s in d2s[d]], d2s, s2d, 5)
    assert out and len(out) % 5 == 0 and len({(d, s) for d, s, _ in out}) == len(out)
    for b in range(0, len(out), 5):
        bt = out[b:b + 5]
        assert all(bt[y][0] not in s2d[bt[x][1]] and bt[y][1] not in d2s[bt[x][0]] for x in range(5) for y in range(x + 1, 5))

    # 4. re-ranking against dualsoft_rerank of the authors' evaluate/university.py (loop copied)
    S = rng.random((4, 30)).astype(np.float32)
    top, r = np.argsort(S, 1)[:, ::-1][:, :10].copy(), rng.random((4, 10)).astype(np.float32)
    new = S.copy()
    for qi in range(4):
        g_scores, r_scores = S[qi, top[qi]].copy(), r[qi]
        g_min, g_max, r_min, r_max = g_scores.min(), g_scores.max(), r_scores.min(), r_scores.max()
        blended = 0.05 * (g_scores - g_min) / (g_max - g_min + 1e-8) + 0.95 * (r_scores - r_min) / (r_max - r_min + 1e-8)
        for lj, gj in enumerate(top[qi]):
            new[qi, int(gj)] = g_max + blended[lj]
    assert np.allclose(rerank(S, top, r, 0.05), new)

    # 5. SOEM head size, sampled pairs
    assert sum(p.numel() for p in DualSoftmaxIoUHead().parameters()) == 83610
    pi, pj, y = soem_pairs(6, 'cpu')
    assert ((pi == pj) == (y == 1)).all() and len(y) == 24 and len(set(zip(pi.tolist(), pj.tolist()))) == 24

    # 6. the cut backbone gives the tokens DesModel._get_features takes at block LAYER of the full model (random weights)
    full = timm.create_model(MODEL, pretrained=False, num_classes=0, img_size=IMG).eval()
    cut = HSD(pretrained=False).eval()
    cut.backbone.load_state_dict(full.state_dict(), strict=False)
    got = {}
    full.blocks[LAYER].register_forward_hook(lambda m, i, o: got.setdefault('x', o))
    x = torch.randn(1, 3, IMG, IMG, generator=g)
    with torch.no_grad():
        full.forward_features(x)
        f, p = cut(x)
    t = full.norm(got['x'])[:, full.num_prefix_tokens:]
    assert t.shape == (1, 576, 768)
    assert torch.allclose(f, full.fc_norm(t.mean(1)), atol=1e-5)
    assert torch.allclose(p, F.adaptive_avg_pool2d(t.reshape(1, 24, 24, 768).permute(0, 3, 1, 2), GRID).flatten(2).permute(0, 2, 1), atol=1e-5)
    print(f'self-check OK: W-InfoNCE, Algorithm 1, re-ranking = the authors\' loops; MES exclusive '
          f'({len(out)} of 240 pairs kept); backbone cut after block {LAYER} exact; SOEM head 83 610 parameters')


selfcheck_hsd()
'''),
('markdown', r'''
## 2. Dữ liệu và cặp huấn luyện

- **Test** như `test.py` của DenseUAV và các notebook trước: 2331 ảnh drone của 777 địa điểm; gallery 3033 địa điểm × 6 ảnh (H80/H90/H100 × hai năm). Chỉ số địa điểm (`true place`) giống hệt `wplus_denseuav.ipynb`, để so cặp.
- **Huấn luyện** như `scripts/generate_denseuav_json.py` ở chế độ `pos_semipos`: ảnh drone của địa điểm $p$ ở độ cao $h$ ghép với 6 ảnh vệ tinh của $p$ (trọng số 1) và với `H{h}.tif`, `H{h}_old.tif` của 5 địa điểm gần nhất trong 80 m, trọng số $\tilde y=1-d/80$ (haversine, $R=6\,371$ km).
- **DCM** dùng $d_{\rm norm}$ = khoảng cách haversine giữa các địa điểm chia cho khoảng cách lớn nhất; sáu ảnh của một địa điểm chung một toạ độ.
- Mọi ảnh được đọc bằng `cv2.imread` (BGR → RGB, như mã gốc) và thu về $384\times384$ bằng `INTER_LINEAR_EXACT` (đúng `A.Resize` của tác giả) **một lần**, lưu vào một mảng trên đĩa: khoảng 18 GB ở `/tmp`, không nằm trong output.
'''),
('code', r'''
_gps = sorted(glob.glob(f'{INPUT}/**/Dense_GPS_ALL.txt', recursive=True))
assert os.environ.get('DENSEUAV_ROOT') or _gps, \
    f'DenseUAV not found under {INPUT}: attach the dataset netvoych1k/denseuav (Add Input). Attached: {os.listdir(INPUT)}'
ROOT = os.environ.get('DENSEUAV_ROOT') or os.path.dirname(_gps[0])
EARTH_R = 6378137.0  # same radius as evaluateDistance.latlog2meter


def load_gps(root):
    """class folder name -> (lon, lat), parsed the same way as evaluateDistance.py."""
    gps = {}
    for line in open(f'{root}/Dense_GPS_ALL.txt'):
        p = line.split(' ')
        gps[p[0].split('/')[-2]] = (float(p[1].split('E')[-1]), float(p[2].split('N')[-1]))
    return gps


def index(view):
    """Sorted image paths of a split/view and their class folder names (sorted = grouped by class)."""
    paths = sorted(glob.glob(f'{ROOT}/{view}/*/*'))
    return paths, [os.path.basename(os.path.dirname(p)) for p in paths]


# test: the same indices as the earlier DenseUAV notebooks
q_paths, q_cls = index('test/query_drone')
g_paths, g_cls = index('test/gallery_satellite')
names = sorted(set(g_cls))
place = {n: i for i, n in enumerate(names)}
q_lab, g_lab = np.array([place[c] for c in q_cls]), np.array([place[c] for c in g_cls])
Q = len(q_lab)
gps = load_gps(ROOT)
lon0, lat0 = np.mean(list(gps.values()), 0)
ll = np.array([gps[n] for n in names])  # (lon, lat)
xy = np.radians(ll - [lon0, lat0]) * [np.cos(np.radians(lat0)), 1] * EARTH_R
pos = np.c_[xy[:, 0], -xy[:, 1]]  # metres (east, south)
q_h = np.array([int(re.search(r'H(\d+)', os.path.basename(p)).group(1)) for p in q_paths])
JUNK = ~np.isin(g_lab, q_lab)  # the authors' evaluation: gallery images of places without a query get label -1

# training pairs: scripts/generate_denseuav_json.py with D = D_PROXY m and N_NEIGH neighbour places
d_paths, d_cls = index('train/drone')
s_paths, s_cls = index('train/satellite')
tr = sorted(set(d_cls) & set(s_cls) & set(gps))  # valid_locs
d_id = {(c, os.path.basename(p)): i for i, (p, c) in enumerate(zip(d_paths, d_cls))}
s_id = {(c, os.path.basename(p)): i for i, (p, c) in enumerate(zip(s_paths, s_cls))}
ND, NS = len(d_paths), len(s_paths)
DIST = hav(np.array([gps[c] for c in tr])[:, None], np.array([gps[c] for c in tr])[None])  # (place, place) metres
IOU = np.maximum(0, 1 - DIST / D_PROXY)
np.fill_diagonal(IOU, 1.0)
PAIRS, D2S, S2D, n_nb = [], {}, {}, []
for a, c in enumerate(tr):
    own = [s_id[(c, f'{h}{x}')] for h in ('H80', 'H90', 'H100') for x in ('.tif', '_old.tif') if (c, f'{h}{x}') in s_id]
    nb = np.where((IOU[a] > 0) & (IOU[a] < 1))[0]
    nb = nb[np.argsort(-IOU[a, nb])][:N_NEIGH]
    n_nb.append(len(nb))
    for h in ('H80', 'H90', 'H100'):
        if (c, f'{h}.JPG') not in d_id:
            continue
        d = d_id[(c, f'{h}.JPG')]
        semi = [(s, 1.0) for s in own] + [(s_id[(tr[b], f'{h}{x}')], float(IOU[a, b]))
                                          for b in nb for x in ('.tif', '_old.tif') if (tr[b], f'{h}{x}') in s_id]
        PAIRS += [(d, s, w) for s, w in semi]
        D2S[d] = {s for s, _ in semi}
        for s, _ in semi:
            S2D.setdefault(s, set()).add(d)
random.shuffle(PAIRS)  # DenseUAVGTADatasetTrain.__init__
s_place = np.array([{c: i for i, c in enumerate(tr)}[c] for c in s_cls])  # training place of every satellite image
DNORM = (DIST / DIST.max()).astype(np.float32)[np.ix_(s_place, s_place)]  # d_norm(i, j) of DCM, satellite image level
if 'DENSEUAV_ROOT' not in os.environ:  # counts from the repo README
    assert (len(q_paths), len(g_paths), len(names), len(tr), ND, NS) == (2331, 18198, 3033, 2256, 6768, 13536)
w_semi = np.array([w for _, _, w in PAIRS if w < 1])
print(f'{len(tr)} training places, {ND} drone and {NS} satellite images; nearest place {np.sort(DIST, 1)[:, 1].mean():.1f} m '
      f'on average; {np.mean(n_nb):.2f} neighbour places per place (D {D_PROXY:g} m, at most {N_NEIGH}); {len(PAIRS)} pairs ({len(w_semi)} semi-positive, '
      f'weight {w_semi.min():.2f} to {w_semi.max():.2f}, mean {w_semi.mean():.2f}). Test: {Q} queries, {len(g_paths)} '
      f'gallery images of {len(names)} places, {JUNK.sum()} of them in places without a query')

# every image once at IMG x IMG: rows = training drones, training satellites, queries, gallery
CACHE = os.environ.get('HSD_CACHE', '/tmp/hsd_cache.npy')
ALL = d_paths + s_paths + q_paths + g_paths
OFF = np.cumsum([0, ND, NS, Q])
if not os.path.exists(CACHE + '.ok'):
    need, free = len(ALL) * IMG * IMG * 3, shutil.disk_usage(os.path.dirname(CACHE)).free
    assert free > 1.05 * need, f'{free / 2**30:.0f} GB free at {os.path.dirname(CACHE)}, the cache needs {need / 2**30:.0f} GB'
    t = time.time()
    mm = np.lib.format.open_memmap(CACHE, 'w+', np.uint8, (len(ALL), IMG, IMG, 3))

    def put(i):
        im = cv2.cvtColor(cv2.imread(ALL[i]), cv2.COLOR_BGR2RGB)
        mm[i] = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_LINEAR_EXACT)

    with ThreadPool(os.cpu_count()) as pool:  # cv2 releases the GIL
        pool.map(put, range(len(ALL)))
    mm.flush()
    del mm
    open(CACHE + '.ok', 'w').close()
    print(f'{len(ALL)} images decoded and resized in {time.time() - t:.0f} s')
IMGS = np.load(CACHE, mmap_mode='r')
assert IMGS.shape == (len(ALL), IMG, IMG, 3)
'''),
('markdown', r'''
## 3. Mô hình và huấn luyện hai giai đoạn

- **Tăng cường** (`get_transforms` của `game4loc/dataset/gta.py`, `sat_rot=True`, `extra_color_aug=True`; drone và vệ tinh giống nhau): lật ngang cả hai ảnh của cặp với xác suất 0,5, rồi nén JPEG 90 đến 100, ColorJitter, một phép màu, làm mờ hoặc làm nét, GridDropout hoặc CoarseDropout, xoay bội 90°, chuẩn hoá.
- **Một bước học:** hai view qua cùng backbone (hai T4 chia đôi batch), $\mathcal L=\mathcal L_{\rm W\text{-}InfoNCE}+\lambda\,\mathcal L_{\rm SOEM}$, AMP, cắt gradient theo giá trị 100, AdamW (weight decay 0,01), lịch cosine khởi động 0,1 epoch. Số bước của lịch = số cặp / $B$ (như `len(train_dataloader)` trước lần xáo đầu).
- **Giai đoạn 1** (5 epoch): backbone đông băng; chỉ SOEM (lr $10^{-3}$) và `logit_scale` (lr $10^{-4}$) học; batch do `mes` dựng từ thứ tự ngẫu nhiên.
- **Giai đoạn 2** (10 epoch): học cả mô hình (backbone $10^{-4}$, SOEM $5\cdot10^{-4}$). Đầu epoch $e$: descriptor của 13 536 ảnh vệ tinh với trọng số hiện tại, ái lực với $\alpha_e=(e-1)/9$ (`geo_dist,visual,1,10`), Algorithm 1 chia thành các nhóm 48 ảnh, xếp cặp theo nhóm rồi `mes`.
- Lưu `ckpt.pt` sau mỗi epoch; dừng êm trước giới hạn 12 giờ (xem phần đầu). In tiến độ mỗi 500 bước.
'''),
('code', r'''
model = HSD().to(DEV)
net = nn.DataParallel(model)  # splits every batch over the GPUs; on one GPU it only adds the scatter
AUG = A.Compose([
    A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, always_apply=False, p=0.5),
    A.OneOf([A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=1.0),
             A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
             A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
             A.RandomGamma(gamma_limit=(80, 120), p=1.0),
             A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0)], p=0.4),
    A.OneOf([A.AdvancedBlur(p=1.0), A.Sharpen(p=1.0)], p=0.3),
    A.OneOf([A.GridDropout(ratio=0.4, p=1.0),
             A.CoarseDropout(max_holes=25, max_height=int(0.2 * IMG), max_width=int(0.2 * IMG), min_holes=10,
                             min_height=int(0.1 * IMG), min_width=int(0.1 * IMG), p=1.0)], p=0.3),
    A.RandomRotate90(p=1.0),
    A.Normalize(MEAN, STD),
    ToTensorV2()])


class Pairs(torch.utils.data.Dataset):
    """DenseUAVGTADatasetTrain.__getitem__ on the cache: both views flipped together with p 0.5, then AUG."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        d, s, w = self.samples[i]
        q, g = IMGS[OFF[0] + d], IMGS[OFF[1] + s]
        if np.random.random() < 0.5:
            q, g = q[:, ::-1], g[:, ::-1]
        return AUG(image=np.ascontiguousarray(q))['image'], AUG(image=np.ascontiguousarray(g))['image'], np.float32(w)


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s), random.seed(s)


@torch.no_grad()
def features(rows, pooled=False, bs=256):
    """L2-normalised global descriptors (fp32) of cache rows, and the pooled SOEM tokens if asked; the val transform is
    the cached resize plus normalisation."""
    was, fs, ps = net.training, [], []
    net.eval()
    for i in range(0, len(rows), bs):
        x = torch.from_numpy(np.stack([IMGS[r] for r in rows[i:i + bs]])).to(DEV).permute(0, 3, 1, 2).float()
        with torch.autocast('cuda', dtype=torch.float16):
            out = net((x / 255 - MEAN[0]) / STD[0], pooled)
        f, p = out if pooled else (out, None)
        fs.append(F.normalize(f.float(), dim=-1))
        ps.append(p)
    net.train(was)
    return (torch.cat(fs), torch.cat(ps)) if pooled else torch.cat(fs)


def train_epoch(samples, opt, sched, scaler, lam):
    net.train()
    dl = torch.utils.data.DataLoader(Pairs(samples), batch_size=BATCH, num_workers=WORKERS, pin_memory=True,
                                     worker_init_fn=seed_worker)
    t, acc, preds, ys = time.time(), np.zeros(2), [], []
    for step, (q, g, w) in enumerate(dl, 1):
        b = len(q)
        with torch.autocast('cuda', dtype=torch.float16):
            f, p = net(torch.cat([q, g]).to(DEV, non_blocking=True))
            l_nce = winfonce(f[:b].float(), f[b:].float(), model.logit_scale.exp(), w.to(DEV))
            pi, pj, y = soem_pairs(b, DEV)
            pred = model.head(p[:b][pi], p[b:][pj]).float()
            wt = 0.25 + 0.75 * y
            l_soem = (wt * F.smooth_l1_loss(pred, y, reduction='none')).sum() / wt.sum()
            loss = l_nce + lam * l_soem
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_value_(model.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        acc += (l_nce.item(), l_soem.item())
        preds.append(pred.detach().cpu())
        ys.append(y.cpu())
        if step % 500 == 0:
            print(f'  step {step}/{len(dl)}: {(time.time() - t) / step:.2f} s/step, loss {acc[0] / step:.3f} + {acc[1] / step:.4f}',
                  flush=True)
    n = max(1, len(samples) // BATCH)
    r = np.corrcoef(torch.cat(preds).numpy(), torch.cat(ys).numpy())[0, 1] if preds else np.nan
    return dict(pairs=len(samples), steps=len(samples) // BATCH, loss_nce=acc[0] / n, loss_soem=acc[1] / n, soem_r=r,
                lr=sched.get_last_lr()[0], seconds=time.time() - t)


def schedule(opt, epochs):
    """get_cosine_schedule_with_warmup (transformers) over len(PAIRS) / BATCH steps per epoch, warm-up 0.1 epoch."""
    per = math.ceil(len(PAIRS) / BATCH)
    total, warm = per * epochs, per * WARMUP
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda t: t / max(1, warm) if t < warm else
                                             max(0.0, 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm)))))


def dcm(e):
    """Batches of stage-2 epoch e: DCM affinity (1 - alpha) cos d_norm + alpha cos (diagonal 0), Algorithm 1, pairs
    ordered by clique, then MES."""
    a = float(np.clip((e - 1) / (EPOCHS[1] - 1), 0, 1)) if EPOCHS[1] > 1 else 1.0
    f = features(OFF[1] + np.arange(NS))
    C = (f @ f.T).cpu().numpy()
    np.fill_diagonal(C, 0)
    C *= (1 - a) * DNORM + a
    t = time.time()
    order = clique_order(cliques(C), PAIRS)
    print(f'  DCM alpha {a:.2f}: cliques and order in {time.time() - t:.0f} s', flush=True)
    return mes(order, D2S, S2D), a


def save(stage, epoch, opt, sched, scaler):
    torch.save({'stage': stage, 'epoch': epoch, 'pairs': (D_PROXY, N_NEIGH), 'model': model.state_dict(), 'opt': opt.state_dict(),
                'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'log': LOG,
                'rng': (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())},
               f'{OUT}/ckpt.tmp')
    os.replace(f'{OUT}/ckpt.tmp', f'{OUT}/ckpt.pt')


# resume: weights of a finished run (evaluation only) or the checkpoint of an earlier session, attached as Input
WF = sorted(glob.glob(f'{INPUT}/**/hsd/weights_final.pt', recursive=True))
CK = sorted(glob.glob(f'{INPUT}/**/hsd/ckpt.pt', recursive=True))
ST, LOG, DONE, STOP, t_ep = None, [], False, False, 0.0
if WF:
    model.load_state_dict(torch.load(WF[0], map_location='cpu'))
    DONE = True
    print(f'trained weights attached ({WF[0]}): evaluation only')
elif CK:
    ST = max((torch.load(c, map_location='cpu', weights_only=False) for c in CK), key=lambda s: (s['stage'], s['epoch']))
    assert tuple(ST.get('pairs', (80.0, 5))) == (D_PROXY, N_NEIGH), f"checkpoint trained with D, neighbours = {ST.get('pairs', (80.0, 5))}"
    model.load_state_dict(ST['model'])
    LOG = ST['log']
    random.setstate(ST['rng'][0]), np.random.set_state(ST['rng'][1]), torch.set_rng_state(ST['rng'][2])
    torch.cuda.set_rng_state_all(ST['rng'][3])
    print(f"resuming after stage {ST['stage']} epoch {ST['epoch']}")

for stage in (1, 2):
    if DONE or STOP or (ST and stage < ST['stage']):
        continue
    for p in model.backbone.parameters():
        p.requires_grad = stage == 2
    head = list(model.head.parameters())
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('head.')]  # stage 1: logit_scale
    opt = torch.optim.AdamW([{'params': rest, 'lr': LR, 'weight_decay': WD},
                             {'params': head, 'lr': LR_HEAD[stage - 1], 'weight_decay': WD}])
    sched = schedule(opt, EPOCHS[stage - 1])
    scaler = torch.amp.GradScaler('cuda', init_scale=2.0 ** 10)
    e0 = 0
    if ST and stage == ST['stage']:
        opt.load_state_dict(ST['opt']), sched.load_state_dict(ST['sched']), scaler.load_state_dict(ST['scaler'])
        e0 = ST['epoch']
    for e in range(e0 + 1, EPOCHS[stage - 1] + 1):
        # at least one epoch per session; the next one must end before LIMIT_S (first stage-2 epoch: 3 x a stage-1 one)
        est = max([r['epoch seconds'] for r in LOG if r['stage'] == stage], default=3 * t_ep)
        if t_ep and time.time() - T0 + 1.15 * est > LIMIT_S:
            STOP = True
            break
        t = time.time()
        samples, a = (mes(random.sample(PAIRS, len(PAIRS)), D2S, S2D), None) if stage == 1 else dcm(e)
        LOG.append({'stage': stage, 'epoch': e, 'alpha': a, **train_epoch(samples, opt, sched, scaler, LAMBDA[stage - 1])})
        t_ep = LOG[-1]['epoch seconds'] = time.time() - t
        print({k: float(round(v, 4)) if isinstance(v, float) else v for k, v in LOG[-1].items()}, flush=True)
        save(stage, e, opt, sched, scaler)
if not DONE:
    DONE = not STOP
    if DONE:
        torch.save(model.state_dict(), f'{OUT}/weights_final.pt')
        if os.path.exists(f'{OUT}/ckpt.pt'):
            os.remove(f'{OUT}/ckpt.pt')  # 0.9 GB; the weights are enough to evaluate again
if LOG:  # an evaluation-only run has none
    pd.DataFrame(LOG).to_csv(f'{OUT}/train_log.csv', index=False)
if not DONE:
    print(f'STOPPED by the time guard after {(time.time() - T0) / 3600:.1f} h, at stage {LOG[-1]["stage"]} epoch '
          f'{LOG[-1]["epoch"]}: add this version\'s output as an Input and Save & Run All again to continue')
'''),
('markdown', r'''
## 4. Đánh giá: hai giao thức, xếp lại SOEM, so cặp

- Descriptor của 2331 query và 18 198 ảnh gallery; điểm cosine. Top-10 theo điểm global trên toàn gallery; SOEM chấm 10 cặp của mỗi query; trộn như `dualsoft_rerank` với $\gamma=0{,}95$.
- **Giao thức gốc**: xếp hạng trên cả 18 198 ảnh; R@K và AP như `evaluate_gpu.py` / `compute_mAP`; SDM@K của DenseUAV ($e^{-5000\,d}$, $d$ tính bằng độ); MA@20 là tỉ lệ query có địa điểm top-1 cách địa điểm đúng không quá 20 m.
- **Giao thức của tác giả**: như trên nhưng bỏ 14 172 ảnh của 2256 địa điểm không có query khỏi mọi xếp hạng; SDM@K theo `compute_distance_metrics` của họ ($e^{-0{,}05\,d}$, $d$ haversine tính bằng mét).
- So cặp R@1 theo giao thức gốc (McNemar chính xác): xếp lại so với không xếp lại; và mỗi dòng `...: place` của mọi `per_query.csv` được gắn mà có đúng 2331 query và cột `true place` trùng với notebook này.
- `SOEM` trong bảng chẩn đoán: điểm $\hat y$ trung bình của ứng viên đúng và sai trong top-10, và AUC phân biệt hai nhóm.
'''),
('code', r'''
if not DONE:
    print('training not finished: nothing to evaluate in this session')
else:
    t = time.time()
    rq, rg = OFF[2] + np.arange(Q), OFF[3] + np.arange(len(g_paths))
    S = (features(rq) @ features(rg).T).cpu().numpy()  # (query, gallery image) cosine
    TOP = np.argsort(S, 1)[:, ::-1][:, :TOP_K].copy()   # np.argsort(score)[::-1][:K], as the authors
    R = np.zeros((Q, TOP_K), np.float32)                # SOEM scores of the top-K
    for i in range(0, Q, 64):
        qi = slice(i, min(i + 64, Q))
        u, inv = np.unique(TOP[qi], return_inverse=True)
        pq, pg = features(rq[qi], True)[1], features(rg[u], True)[1]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            R[qi] = model.head(pq.repeat_interleave(TOP_K, 0), pg[torch.from_numpy(inv.reshape(-1)).to(DEV)]).float().view(-1, TOP_K).cpu().numpy()
    print(f'features and SOEM scores in {time.time() - t:.0f} s')

    def protocol(S, junk=None):
        """R@1/5/10 and AP as evaluate/university.py (junk images dropped from every ranking), SDM@1/3, MA@20; also the
        top-1 gallery image of each query. junk None: DenseUAV's own SDM; junk given: the authors' SDM."""
        cmc, ap, top3 = np.zeros(S.shape[1]), 0.0, np.zeros((len(S), 3), int)
        for i in range(len(S)):
            index = np.argsort(S[i])[::-1]
            if junk is not None:
                index = index[~junk[index]]
            good = np.flatnonzero(g_lab[index] == q_lab[i])
            cmc[good[0]:] += 1
            ap += np.mean([((j / r) if r else 1.0) / 2 + (j + 1) / (r + 1) / 2 for j, r in enumerate(good)])
            top3[i] = index[:3]
        P, T = g_lab[top3], q_lab[:, None]
        m = np.exp(-5e3 * np.linalg.norm(ll[P] - ll[T], axis=-1)) if junk is None else np.exp(-0.05 * hav(ll[T], ll[P], EARTH_R))
        sdm = lambda K: 100 * (m[:, :K] @ (1 - np.arange(K) / K)).mean() / (1 - np.arange(K) / K).sum()
        out = {'R@1': 100 * cmc[0] / len(S), 'R@5': 100 * cmc[4] / len(S), 'R@10': 100 * cmc[9] / len(S),
               'AP': 100 * ap / len(S), 'SDM@1': sdm(1), 'SDM@3': sdm(3)}
        if junk is None:
            out['MA@20'] = 100 * (np.linalg.norm(pos[P[:, 0]] - pos[q_lab], axis=1) <= 20).mean()
        return out, top3[:, 0]

    G0, G1 = 'global (block-9 GAP)', f'+ SOEM re-ranking (gamma {GAMMA}, K {TOP_K})'
    SUM, PRED = {}, {}
    for k, s in {G0: S, G1: rerank(S, TOP, R)}.items():
        (mo, to), (ma, ta) = protocol(s), protocol(s, JUNK)
        SUM[k] = {**{f'official {m}': v for m, v in mo.items()}, **{f'authors {m}': v for m, v in ma.items()}}
        PRED[k], PRED[f'{k}, authors gallery'] = g_lab[to], g_lab[ta]
    SUM['paper Table 2: w/o re-rank'] = {'authors R@1': 94.55, 'authors R@5': 99.53, 'authors SDM@1': 95.96, 'authors SDM@3': 90.05}
    SUM['paper Table 2: + SOEM'] = {'authors R@1': 96.22, 'authors R@5': 99.61, 'authors SDM@1': 97.31, 'authors SDM@3': 93.57}
    SUM = pd.DataFrame(SUM).T
    SUM.to_csv(f'{OUT}/summary.csv')
    pd.set_option('display.width', 250)
    display(SUM.round(2))

    hit = {k: v == q_lab for k, v in PRED.items()}
    PAIR = [{'new': G1, 'ref': G0, 'R@1 ref': 100 * hit[G0].mean(), **dict(zip(('lost', 'gained', 'p'), mcnemar(hit[G1], hit[G0])))}]
    rel = [os.path.relpath(p, ROOT) for p in q_paths]
    for f in sorted(glob.glob(f'{INPUT}/**/per_query.csv', recursive=True)):
        P = pd.read_csv(f)
        if '/hsd/' in f.replace('\\', '/') or 'true place' not in P or len(P) != Q:
            continue
        P = P.set_index('query').reindex(rel)
        if P['true place'].isna().any() or (P['true place'].to_numpy() != q_lab).any():
            print(f'{f}: other queries or place indices, not paired')
            continue
        for c in [c for c in P if c.endswith(': place')]:
            ref = P[c].to_numpy() == q_lab
            for k in (G0, G1):
                PAIR.append({'new': k, 'ref': f'{c[:-7]} ({os.path.relpath(f, INPUT)})', 'R@1 ref': 100 * ref.mean(),
                             **dict(zip(('lost', 'gained', 'p'), mcnemar(hit[k], ref)))})
    PAIR = pd.DataFrame(PAIR)
    PAIR.insert(2, 'R@1 new', [100 * hit[k].mean() for k in PAIR.new])
    PAIR.to_csv(f'{OUT}/paired.csv', index=False)
    display(PAIR.round(4))

    BYH = pd.DataFrame({k: 100 * pd.Series(v).groupby(q_h).mean() for k, v in hit.items()}).T.add_prefix('R@1 H')
    BYH.to_csv(f'{OUT}/by_height.csv')
    display(BYH.round(2))

    GS = {}  # test-chosen: shown only to see how flat the choice is
    for gam in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
        s = rerank(S, TOP, R, 1 - gam)
        GS[gam] = {'official R@1': 100 * (g_lab[s.argmax(1)] == q_lab).mean(),
                   'authors R@1': 100 * (g_lab[np.where(JUNK, -np.inf, s).argmax(1)] == q_lab).mean()}
    GS = pd.DataFrame(GS).T.rename_axis('gamma')
    GS.to_csv(f'{OUT}/gamma_sweep.csv')
    display(GS.round(2))

    ok = g_lab[TOP] == q_lab[:, None]
    if ok.any() and (~ok).any():
        print(f'SOEM on the top-{TOP_K}: mean score {R[ok].mean():.3f} at the true place, {R[~ok].mean():.3f} elsewhere; '
              f'AUC {mannwhitneyu(R[ok], R[~ok]).statistic / ok.sum() / (~ok).sum():.3f}; true place in the top-{TOP_K} '
              f'for {100 * ok.any(1).mean():.2f} % of queries')
    np.savez(f'{OUT}/top{TOP_K}.npz', top=TOP, s_global=np.take_along_axis(S, TOP, 1), s_soem=R)
    PQ = pd.DataFrame({'query': rel, 'height': q_h, 'true place': q_lab,
                       **{f'HSD {k}: place': v for k, v in PRED.items()},
                       **{f'HSD {k}: err (m)': np.linalg.norm(pos[v] - pos[q_lab], axis=1) for k, v in PRED.items()}})
    PQ.to_csv(f'{OUT}/per_query.csv', index=False)
print(f'{(time.time() - T0) / 3600:.2f} h in this session;', sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 5. Đọc kết quả (viết trước khi chạy, chưa có số)

| Kết quả | Kết luận |
|---|---|
| Giao thức của tác giả: R@1 sau SOEM cách $96{,}22$ không quá 2 điểm, trước SOEM cách $94{,}55$ không quá 2 điểm | Tái lập được Bảng 2 với một seed (hai seed của dự án trên DenseUAV lệch nhau khoảng 1 điểm). |
| Giao thức của tác giả thấp hơn thế | Chưa tái lập. Nghi trước tiên hai chỗ notebook theo văn bản thay vì mã ($D$, số lân cận; toạ độ `_old.tif` trong DCM), rồi tăng cường sau `Resize`. |
| R@1 theo giao thức của tác giả cao hơn theo giao thức gốc nhiều điểm | Một phần của $96{,}22$ đến từ việc bỏ 2256 địa điểm nhiễu khỏi gallery. Bảng 2 của bài báo đặt số này cạnh các phương pháp (CEUSP $89{,}45$, DenseUAV $83{,}01$) đánh giá theo giao thức gốc, tức không cùng thước đo. |
| Giao thức gốc: sau SOEM hơn $W^+$ vote + dense ($95{,}50$) với $p<0{,}05$ (cần `per_query.csv` của `wplus_denseuav.ipynb`) | Công thức của bài báo vượt hướng Feature 1 của dự án trên cùng query và cùng gallery. |
| Giao thức gốc: không khác $W^+$ ($p\ge0{,}05$) | Hai hướng ngang nhau trên DenseUAV; $W^+$ không cần học lại backbone (chỉ dùng checkpoint ViT-B có sẵn), còn công thức này cần 14 đến 18 giờ T4. |
| Giao thức gốc: thấp hơn $W^+$ với $p<0{,}05$ | $W^+$ của dự án tốt hơn công thức của bài báo khi đo đúng giao thức DenseUAV. |
| SOEM hơn global với $p<0{,}05$ | Xếp lại bằng chồng lấp có tác dụng trên DenseUAV, như bài báo báo (+1,67). |
| SOEM không hơn global | Với nhãn ma trận đơn vị (mã gốc), SOEM học "cùng cặp hay không" chứ không học mức chồng lấp; xem AUC ở dòng chẩn đoán. |
| Quét $\gamma$: giá trị tốt nhất xa $0{,}95$ | Chỉ để tham khảo: chọn trên tập test. Số báo cáo vẫn là $\gamma=0{,}95$. |

**Giới hạn.** Một seed; một lần học. Hai chỗ theo văn bản thay vì mã và tăng cường sau `Resize` (bảng ở đầu). Hai T4 với `DataParallel` thay cho một RTX 4090; mất mát vẫn tính trên cả batch. Không chạy GTA-UAV (không có trên Kaggle) nên không kiểm được các bảng ablation (lớp, DCM, pooling). DenseUAV không có IoU thật nên SOEM chỉ học theo proxy (ở đây: ma trận đơn vị, như mã gốc).
'''),
]


# ------------------------------------------------------------------ stage 1 chosen on a validation split of the training places
TANG1 = [
('markdown', r'''
# Chọn tầng 1 trên tập kiểm định tách từ tập train (Kaggle GPU T4 ×2)

**Vì sao.** Tầng 1 của đồ án (`vitb_global`, ViT-B Global, seed 666, D4 + DBA năm: $90{,}26\%$ R@1) được chọn trong 34 lần huấn luyện của đợt 2 bằng R@1 trên chính tập test, vì DenseUAV không có tập kiểm định. Notebook này làm lại đúng phép chọn đó mà không nhìn test:

1. **Tách tập kiểm định từ train**, luật viết trước: "campus" là thành phần liên thông của đồ thị nối các vị trí train cách nhau không quá 200 m (định nghĩa của báo cáo). Lấy nguyên campus theo thứ tự ngẫu nhiên `default_rng(0)` cho đến khi có 15 đến 25 % số vị trí train. Nếu một campus quá lớn nên không đạt, dùng ô lưới 1 km thay cho campus, và bỏ khỏi tập huấn luyện mọi vị trí cách vị trí kiểm định không quá 200 m. Tập kiểm định vì vậy là một vùng mới, như tập test.
2. **Huấn luyện lại bốn cấu hình baseline của đợt D** (Bảng `tab:basecmp`) trên phần còn lại, đúng lệnh và tham số của `baselin07` (CE + HardMining, bs 16, 120 epoch, ảnh UAV cache cạnh ngắn 512 px): `global` (ViT-S, lr 0,003), `global_lr01` (ViT-S, lr 0,01), `lpn` (ViT-S LPN 2 vòng, lr 0,01), `vitb_global` (ViT-B, lr 0,003). Các lần chạy cải tiến CT1 đến CT3 của đợt D (vòng tròn, DSS, color jitter) là thí nghiệm, không phải ứng viên tầng 1, nên không chạy lại.
3. **Chấm trên tập kiểm định**: truy vấn là 3 ảnh UAV của mỗi vị trí kiểm định, gallery là ảnh vệ tinh của mọi vị trí train (vị trí đã học đóng vai nhiễu, như 2256 vị trí train trong gallery test). Bốn giao thức lúc test: lật ảnh (repo), lật + DBA năm, D4, D4 + DBA năm.
4. **Chọn, viết trước khi chạy:** cấu hình có R@1 kiểm định cao nhất với giao thức đã cố định từ đợt A đến C (D4 + DBA năm); nếu hoà, cấu hình ViT-S (rẻ hơn) thắng, tức hoà thì bất lợi cho lựa chọn hiện tại. McNemar chính xác giữa cấu hình được chọn và hạng nhì, trên tập kiểm định.
5. **Rồi mới chấm test**, một lần: cấu hình được chọn (huấn luyện trên phần còn lại) là con số trung thực của cả quy trình. Ba cấu hình còn lại và checkpoint `vitb_global` gốc (gắn vào, huấn luyện trên toàn bộ train, mong đợi $88{,}37$ lật ảnh và $90{,}26$ D4 + DBA năm) cũng được chấm để đối chiếu, không dùng để chọn.

**Đọc kết quả (viết trước khi chạy, chưa có số):**

| Kết quả | Ghi vào báo cáo |
|---|---|
| Tập kiểm định chọn `vitb_global`, hơn hạng nhì với $p<0{,}05$ | Cấu hình của tầng 1 chọn được mà không cần test. Giữ $90{,}26\%$, sửa câu ở `sec:tang1`: "cấu hình chọn trên tập kiểm định tách từ train; chỉ checkpoint là lần chạy duy nhất của cấu hình đó". Báo thêm R@1 test của mô hình chọn trên tập kiểm định (huấn luyện trên phần còn lại). |
| Chọn `vitb_global` nhưng $p\ge0{,}05$ | Như trên, nhưng ghi lựa chọn trên tập kiểm định chưa tách được khỏi hạng nhì. |
| Chọn cấu hình khác | Tầng 1 không phải cấu hình chọn trên tập kiểm định. Con số trung thực là R@1 test của cấu hình được chọn; $90{,}26\%$ giữ ghi chú "chọn trên test". |
| Với cấu hình được chọn, giao thức tốt nhất trên tập kiểm định không phải D4 + DBA năm | Ghi lại (trên test, ViT-B lật + DBA năm $91{,}33$ hơn D4 + DBA năm $90{,}65$ ở đợt D); không đổi giao thức của tầng 1, vì giao thức đã cố định trước. |

**Settings:** Accelerator `GPU T4 x2`, Internet `On`. Input: dataset `netvoych1k/denseuav`; tuỳ chọn model `mutilationnqk/vitb-global` (`net_119.pth` + `opts.yaml`) để có dòng đối chiếu. *Save & Run All*. Ước tính (suy từ 221 phút mỗi lần chạy ViT-B của `baseline10`, chưa đo): 4 lần chạy, hai lần song song, khoảng 6 h, rồi chấm khoảng 30 phút. Huấn luyện bị dừng ở `DEADLINE_H` = 10 h; repo chỉ lưu checkpoint ở epoch 110 đến 119, nên lần chạy bị dừng phải chạy lại từ đầu: gắn output của chính notebook này vào phiên sau, lần chạy nào đã có `net_119.pth` không bị huấn luyện lại.

**Output** trong `/kaggle/working/tang1_val/`: `split.csv` (vị trí train, vai trò `fit` / `val` / `buffer`), `val.csv` (R@1 kiểm định, 4 cấu hình × 4 giao thức), `test.csv`, `hits.npz` (đúng/sai từng truy vấn, kiểm định và test). Checkpoint ở `/kaggle/working/DenseUAV/checkpoints/fit_*/`.
'''),
('code', r'''
import glob, os, queue, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.pool import ThreadPool
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import binomtest

INPUT = os.environ.get('INPUT', '/kaggle/input')
ROOT = os.environ.get('DENSEUAV_ROOT') or os.path.dirname(glob.glob(f'{INPUT}/**/Dense_GPS_ALL.txt', recursive=True)[0])
WORK = os.environ.get('WORK', '/kaggle/working')
REPO, DATA, LOGS, OUT = f'{WORK}/DenseUAV', f'{WORK}/cache', f'{WORK}/logs', f'{WORK}/tang1_val'
CK = f'{REPO}/checkpoints'
FAKE = 'DENSEUAV_ROOT' in os.environ  # dry run on a fake DenseUAV: no pip, no dataset size checks
DEVS = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]  # Kaggle T4 x2: cuda:0, cuda:1
assert DEVS, 'no GPU'
DEV = DEVS[0]
if not os.path.exists(REPO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/Dmmm1997/DenseUAV.git', REPO], check=True)
    subprocess.run(['git', '-C', REPO, 'checkout', '-q', 'b8de187'], check=True)
# only the repo's missing packages, --no-deps: `pip install -r requirments.txt` reinstalled torch on the Python 3.13
# image and broke torchvision ('operator torchvision::nms does not exist', 2026-12-17)
MISSING_PKGS = [pip for mod, pip in (('timm', 'timm'), ('einops', 'einops'), ('thop', 'thop'),
                                     ('pytorch_metric_learning', 'pytorch-metric-learning'))
                if __import__('importlib').util.find_spec(mod) is None]
if MISSING_PKGS:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', *MISSING_PKGS], check=True)
    __import__('importlib').invalidate_caches()  # make the fresh install importable in this process
import torchvision  # fails here, not deep inside the repo, if torch and torchvision do not match
print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| installed', MISSING_PKGS or 'nothing')


def patch(path, old, new):
    # Replace every `old` by `new` in a repo file; running the cell again is a no-op.
    s = open(path, encoding='utf-8').read()
    if new not in s:
        assert old in s, (path, old)
        open(path, 'w', encoding='utf-8').write(s.replace(old, new))


patch(f'{REPO}/models/Backbone/cvt.py', 'timm.models.layers', 'timm.layers')  # timm 1.x
patch(f'{REPO}/train.py', '    set_seed(666)', "    set_seed(int(__import__('os').environ.get('SEED', 666)))")  # as baselin07
for p in ('datasets', 'losses', 'optimizers', 'tool'):  # regular packages, or `datasets` resolves to HuggingFace's
    open(f'{REPO}/{p}/__init__.py', 'a').close()
sys.path.insert(0, REPO)
from models.taskflow import make_model

for d in (CK, LOGS, OUT):
    os.makedirs(d, exist_ok=True)
print(ROOT, '|', len(DEVS), 'GPU |', os.cpu_count(), 'vCPUs | torch', torch.__version__)
'''),
('markdown', r'''
## 1. Tách tập kiểm định từ các vị trí train
Luật ở đầu notebook, cố định trước khi chạy. Không dùng ảnh hay nhãn của tập test. Vị trí `buffer` (cách vị trí kiểm định không quá 200 m) không được huấn luyện và không làm truy vấn; với luật campus thì không có vị trí nào như vậy.
'''),
('code', r'''
EARTH_R = 6378137.0  # same radius as evaluateDistance.latlog2meter
NG = 6  # satellite images per place
LINK_M = 200.0  # campus = connected component of places within 200 m (the report's definition)
VAL_FRAC = (0.15, 0.25)  # share of the training places that goes to validation, fixed in advance


def load_gps(root):
    # class folder name -> (lon, lat), parsed the same way as evaluateDistance.py.
    gps = {}
    for line in open(f'{root}/Dense_GPS_ALL.txt'):
        p = line.split(' ')
        gps[p[0].split('/')[-2]] = (float(p[1].split('E')[-1]), float(p[2].split('N')[-1]))
    return gps


def pick_groups(groups, seed=0):
    # Whole groups in a seeded random order: a group is taken while the total stays <= VAL_FRAC[1];
    # stop once it reaches VAL_FRAC[0]. None if no such set is reached.
    n, take, tot = len(groups), [], 0
    for g in np.random.default_rng(seed).permutation(groups.max() + 1):
        k = int((groups == g).sum())
        if tot + k <= VAL_FRAC[1] * n:
            take.append(g)
            tot += k
        if tot >= VAL_FRAC[0] * n:
            return np.isin(groups, take)
    return None


gps = load_gps(ROOT)
train_names = sorted(os.listdir(f'{ROOT}/train/satellite'))
assert train_names == sorted(os.listdir(f'{ROOT}/train/drone'))
if not FAKE:
    assert len(train_names) == 2256
lon0, lat0 = np.mean([gps[n] for n in train_names], 0)
xy = np.radians(np.array([gps[n] for n in train_names]) - [lon0, lat0]) * [np.cos(np.radians(lat0)), 1] * EARTH_R

pairs = cKDTree(xy).query_pairs(LINK_M, output_type='ndarray')
n_camp, camp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy),) * 2),
                                    directed=False)
is_val, RULE = pick_groups(camp), f'campus ({n_camp} campuses, links <= {LINK_M:.0f} m)'
if is_val is None:  # one campus holds too many places: 1 km blocks instead
    blocks = np.unique(np.floor(xy / 1000).astype(int), axis=0, return_inverse=True)[1].ravel()
    is_val, RULE = pick_groups(blocks), '1 km blocks'
assert is_val is not None, 'no validation set within VAL_FRAC'
is_fit = ~is_val & (cKDTree(xy[is_val]).query(xy)[0] > LINK_M)  # buffer: nothing trained within 200 m of validation
role = np.where(is_val, 'val', np.where(is_fit, 'fit', 'buffer'))
pd.DataFrame({'place': train_names, 'role': role, 'campus': camp, 'east_m': xy[:, 0], 'north_m': xy[:, 1]}).to_csv(
    f'{OUT}/split.csv', index=False)
print(f'rule: {RULE}; places fit {is_fit.sum()}, val {is_val.sum()} ({100 * is_val.mean():.1f} %), '
      f'buffer {(role == "buffer").sum()}; campus sizes {sorted(np.bincount(camp).tolist(), reverse=True)}')
'''),
('markdown', r'''
## 2. Huấn luyện bốn cấu hình trên phần `fit`
Ảnh UAV của các vị trí `fit` được cache một lần ở cạnh ngắn 512 px như `baselin07`/`baseline10`; ảnh vệ tinh link nguyên trạng. Lệnh là `train.py` của repo với `BASE` của `baselin07` và đúng một thay đổi mỗi cấu hình. Mỗi GPU một lần chạy; ViT-B chạy trước vì lâu nhất. Log ở `/kaggle/working/logs/fit_<tên>.log`.
'''),
('code', r'''
def link(src, dst):
    if not os.path.lexists(dst):
        try:
            os.symlink(src, dst)
        except OSError:  # no symlink rights (Windows): copy instead
            shutil.copytree(src, dst)


def shrink(job, short=512):
    src, dst = job
    if os.path.exists(dst):
        return
    im = Image.open(src)
    im.draft('RGB', (im.width * short // min(im.size), im.height * short // min(im.size)))  # JPEG: decode at 1/2 scale
    im = im.convert('RGB')
    r = short / min(im.size)
    if r < 1:
        im = im.resize((round(im.width * r), round(im.height * r)), Image.BICUBIC)
    im.save(dst, 'JPEG', quality=95)


IMG = ('.jpg', '.jpeg', '.png', '.tif')
fit_names = [n for n, f in zip(train_names, is_fit) if f]
t, jobs = time.time(), []
for c in fit_names:
    os.makedirs(f'{DATA}/fit/drone/{c}', exist_ok=True)
    os.makedirs(f'{DATA}/fit/satellite', exist_ok=True)
    link(f'{ROOT}/train/satellite/{c}', f'{DATA}/fit/satellite/{c}')
    jobs += [(f'{ROOT}/train/drone/{c}/{f}', f'{DATA}/fit/drone/{c}/{f}') for f in os.listdir(f'{ROOT}/train/drone/{c}')
             if f.lower().endswith(IMG)]
with ThreadPool(os.cpu_count()) as pool:
    pool.map(shrink, jobs, chunksize=32)
assert sorted(os.listdir(f'{DATA}/fit/drone')) == sorted(os.listdir(f'{DATA}/fit/satellite')) == fit_names
print(f'{len(fit_names)} fit places, {len(jobs)} drone images cached in {time.time() - t:.0f} s')

BASE = dict(gpu_ids='0', num_worker=int(os.environ.get('TANG1_WORKERS', max(2, os.cpu_count() // 2))), lr=0.003,
            batchsize=16, sample_num=1, block=1, num_bottleneck=512, backbone='ViTS-224', head='SingleBranch',
            head_pool='global', cls_loss='CELoss', feature_loss='HardMiningTripletLoss', kl_loss='no', h=224, w=224,
            load_from='no', ra='satellite', re='satellite', cj='no', rr='uav')  # BASE of baselin07
RUNS = {  # the four baseline rows of round D (tab:basecmp), longest first
    'vitb_global': {'backbone': 'ViTB-224'},
    'global_lr01': {'lr': 0.01},
    'lpn': {'head': 'LPN', 'block': 2, 'lr': 0.01},
    'global': {},
}
DEADLINE_H = float(os.environ.get('TANG1_DEADLINE_H', 10.0))  # from the start of this cell; Kaggle stops at 12 h
T0 = time.time()
GPUS = queue.Queue()
for i in range(len(DEVS)):
    GPUS.put(i)


def ckpt(run):
    # net_119.pth of fit_<run>: attached from an earlier session, or trained here.
    p = sorted(glob.glob(f'{INPUT}/**/fit_{run}/net_119.pth', recursive=True)) + glob.glob(f'{CK}/fit_{run}/net_119.pth')
    return p[0] if p else None


def train(run):
    if ckpt(run):
        return f'fit_{run}: done earlier ({ckpt(run)})'
    gpu, t, log = GPUS.get(), time.time(), f'{LOGS}/fit_{run}.log'
    cmd = [sys.executable, 'train.py', '--name', f'fit_{run}', '--data_dir', f'{DATA}/fit',
           *[x for k, v in {**BASE, **RUNS[run]}.items() for x in (f'--{k}', str(v))]]
    try:
        with open(log, 'w') as f:
            subprocess.run(cmd, cwd=REPO, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'SEED': '666'},
                           stdout=f, stderr=subprocess.STDOUT, check=True, timeout=3600 * DEADLINE_H - (time.time() - T0))
        return f'fit_{run}: ok on GPU {gpu} in {(time.time() - t) / 60:.0f} min'
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        return f'fit_{run}: {type(e).__name__}, end of {log}:\n' + ''.join(open(log).readlines()[-15:])
    finally:
        GPUS.put(gpu)


with ThreadPoolExecutor(len(DEVS)) as ex:  # one run per GPU at a time
    for r in ex.map(train, RUNS):
        print(f'[{(time.time() - T0) / 3600:.2f} h] {r}', flush=True)
MISSING = [r for r in RUNS if not ckpt(r)]
assert not MISSING, f'not trained yet: {MISSING}; attach this notebook output and run again'
for r in RUNS:  # every checkpoint has the configuration it claims
    opt = yaml.safe_load(open(f'{os.path.dirname(ckpt(r))}/opts.yaml'))
    assert all(str(opt[k]) == str(v) for k, v in {**BASE, **RUNS[r]}.items() if k not in ('gpu_ids', 'num_worker')), r
'''),
('markdown', r'''
## 3. Chấm trên tập kiểm định và chọn
Đặc trưng như `test.py`/`baseline10`: cả ảnh ép về 224×224; lật = tổng đặc trưng của ảnh và ảnh lật; D4 = tổng 8 phép quay/lật cho cả truy vấn và gallery; DBA năm thay đặc trưng mỗi ảnh vệ tinh bằng trung bình (chuẩn hoá) của 2 ảnh cùng vị trí, cùng tỉ lệ, khác năm. Điểm của một vị trí là điểm cao nhất trong 6 ảnh vệ tinh của nó.
'''),
('code', r'''
IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PROTOCOLS = ['flip', 'flip + DBA years', 'D4', 'D4 + DBA years']
FINAL = 'D4 + DBA years'  # the stage-1 protocol, fixed in rounds A-C
norm = lambda f: F.normalize(F.normalize(f, dim=1).flatten(1), dim=1)  # per part as test.py, then the whole vector


@torch.no_grad()
def run(fn, X, bs, dev=None):
    # fn over X on one device in batches of exactly bs (the last one padded), results on the CPU.
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        n = len(x)
        if n < bs:
            x = torch.cat([x, x[:1].expand(bs - n, *x.shape[1:])])
        out.append(fn(x.to(dev or DEV)).cpu()[:n])
    return torch.cat(out)


def run2(fn, X, bs):
    # run() with X split over all GPUs, one thread per GPU; fn picks its model from x.device.
    parts = [i for i in np.array_split(np.arange(len(X)), len(DEVS)) if len(i)]
    with ThreadPool(len(parts)) as pool:
        return torch.cat(pool.starmap(lambda d, i: run(fn, X[i[0]:i[-1] + 1], bs, d), zip(DEVS, parts)))


def load_full(p):
    # test.py: Resize((224, 224)) of the whole image (the 4:3 drone image is squashed, not cropped).
    im = Image.open(p)
    im.draft('RGB', (224, 224))
    return np.asarray(im.convert('RGB').resize((224, 224), Image.BICUBIC))


def load_all(paths):
    with ThreadPool(os.cpu_count()) as pool:  # PIL releases the GIL while decoding
        return torch.from_numpy(np.stack(pool.map(load_full, paths))).permute(0, 3, 1, 2)


def images(view):
    # Sorted image paths of a view and their class folder names (sorted = grouped by class).
    paths = sorted(p for p in glob.glob(f'{ROOT}/{view}/*/*') if p.lower().endswith(IMG))
    return paths, [os.path.basename(os.path.dirname(p)) for p in paths]


def gallery(view):
    # Satellite paths, place names, place label per image and DBA-year group per image.
    paths, cls = images(view)
    names = sorted(set(cls))
    lab = np.searchsorted(names, cls)
    assert (np.bincount(lab) == NG).all() and (np.diff(lab) >= 0).all()
    scale = [os.path.basename(p).split('.')[0].replace('_old', '') for p in paths]  # H80_old.tif -> H80
    return paths, names, lab, np.unique([f'{l}_{s}' for l, s in zip(lab, scale)], return_inverse=True)[1].ravel()


def predict(path, XQ, XG, year):
    # Predicted place per query under the four protocols.
    opt = yaml.safe_load(open(f'{os.path.dirname(path)}/opts.yaml'))
    model = make_model(SimpleNamespace(**opt))
    model.load_state_dict(torch.load(path, map_location='cpu'))
    nets = {d: (model if d == DEV else __import__('copy').deepcopy(model)).to(d).eval() for d in DEVS}

    def feats(x):
        # (bs, 3, 224, 224) uint8 -> (bs, 2, d): summed over [identity, flip] (test.py) and over all 8 D4 views.
        d = x.device
        x = (x.float() / 255 - IN_MEAN.to(d)) / IN_STD.to(d)
        acc, out = 0, []
        for j, (k, fl) in enumerate([(k, fl) for k in range(4) for fl in (False, True)]):
            with torch.autocast('cuda', torch.float16):
                acc = acc + nets[d](torch.rot90(x.flip(3) if fl else x, k, (2, 3)), None)[0][1].float()
            if j in (1, 7):
                out.append(norm(acc))
        return torch.stack(out, 1)

    fq, fg = run2(feats, XQ, 64).numpy(), run2(feats, XG, 64).numpy()
    nets.clear()
    torch.cuda.empty_cache()
    pred = {}
    for j, tta in enumerate(('flip', 'D4')):
        dba = np.zeros((year.max() + 1, fg.shape[2]), np.float32)
        np.add.at(dba, year, fg[:, j])
        dba /= np.linalg.norm(dba, axis=1, keepdims=True)
        for name, G in ((tta, fg[:, j]), (f'{tta} + DBA years', dba[year])):
            pred[name] = (fq[:, j] @ G.T).reshape(len(fq), -1, NG).max(2).argmax(1)
    return pred


def mcnemar(new, ref):
    # Exact McNemar: (lost, gained, two-sided p) of per-query top-1 hits new against ref.
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    return b, c, binomtest(c, b + c).pvalue if b + c else 1.0


val_names = set(n for n, v in zip(train_names, is_val) if v)
vq_paths, vq_cls = images('train/drone')
keep = [i for i, c in enumerate(vq_cls) if c in val_names]
vq_paths, vq_cls = [vq_paths[i] for i in keep], [vq_cls[i] for i in keep]
vg_paths, vg_names, vg_lab, vg_year = gallery('train/satellite')
vq_lab = np.searchsorted(vg_names, vq_cls)
t = time.time()
XQ, XG = load_all(vq_paths), load_all(vg_paths)
print(f'validation: {len(vq_paths)} queries ({len(val_names)} places), gallery {len(vg_paths)} images '
      f'({len(vg_names)} places), decoded in {time.time() - t:.0f} s')

HITS = {}
for r in RUNS:
    for k, v in predict(ckpt(r), XQ, XG, vg_year).items():
        HITS[f'val/{r}/{k}'] = v == vq_lab
VAL = pd.DataFrame({r: {k: 100 * HITS[f'val/{r}/{k}'].mean() for k in PROTOCOLS} for r in RUNS}).T
VAL.to_csv(f'{OUT}/val.csv')
display(VAL.round(2))

order = sorted(RUNS, key=lambda r: (-VAL.loc[r, FINAL], r == 'vitb_global'))  # a tie goes to the cheaper ViT-S
CHOSEN, SECOND = order[0], order[1]
b, c, p = mcnemar(HITS[f'val/{CHOSEN}/{FINAL}'], HITS[f'val/{SECOND}/{FINAL}'])
VAL_TEST = dict(chosen=CHOSEN, second=SECOND, lost=b, gained=c, p=p)  # lost = only the second right, gained = only the chosen
best_proto = VAL.loc[CHOSEN].idxmax()
print(f'CHOSEN on validation ({FINAL}): {CHOSEN} {VAL.loc[CHOSEN, FINAL]:.2f} vs {SECOND} {VAL.loc[SECOND, FINAL]:.2f}; '
      f'only the chosen right {c}, only the second right {b}, exact McNemar p = {p:.3g}')
print(f'best protocol of {CHOSEN} on validation: {best_proto} ({VAL.loc[CHOSEN, best_proto]:.2f})')
del XQ, XG
'''),
('markdown', r'''
## 4. Chấm test một lần
Dòng chính là cấu hình chọn ở trên (`fit_<chosen>`, giao thức D4 + DBA năm). Các dòng khác chỉ để đối chiếu. Nếu gắn `vitb_global` gốc thì có thêm dòng `full: vitb_global` (mong đợi: lật $88{,}37$, D4 + DBA năm $90{,}26$) và phép so cặp với dòng chính.
'''),
('code', r'''
tq_paths, tq_cls = images('test/query_drone')
tg_paths, tg_names, tg_lab, tg_year = gallery('test/gallery_satellite')
tq_lab = np.searchsorted(tg_names, tq_cls)
if not FAKE:  # counts from the repo README
    assert (len(tq_paths), len(tg_paths), len(tg_names)) == (2331, 18198, 3033)
t = time.time()
XQ, XG = load_all(tq_paths), load_all(tg_paths)
print(f'test: {len(tq_paths)} queries, {len(tg_paths)} satellite images, decoded in {time.time() - t:.0f} s')

MODELS = {f'fit_{r}': ckpt(r) for r in [CHOSEN] + [r for r in RUNS if r != CHOSEN]}
for p in sorted(glob.glob(f'{INPUT}/**/net_119.pth', recursive=True)):  # attached full-train checkpoints
    opt = yaml.safe_load(open(f'{os.path.dirname(p)}/opts.yaml'))
    name = opt.get('name', os.path.basename(os.path.dirname(p)))
    if not name.startswith('fit_'):
        MODELS.setdefault(f'full: {name}', p)
for m, path in MODELS.items():
    for k, v in predict(path, XQ, XG, tg_year).items():
        HITS[f'test/{m}/{k}'] = v == tq_lab
TEST = pd.DataFrame({m: {k: 100 * HITS[f'test/{m}/{k}'].mean() for k in PROTOCOLS} for m in MODELS}).T
TEST.insert(0, 'chosen on validation', [m == f'fit_{CHOSEN}' for m in TEST.index])
TEST.to_csv(f'{OUT}/test.csv')
display(TEST.round(2))
np.savez_compressed(f'{OUT}/hits.npz', val_lab=vq_lab, test_lab=tq_lab, **HITS)

MAIN = HITS[f'test/fit_{CHOSEN}/{FINAL}']
print(f'HONEST stage 1 (chosen on validation, trained on fit places): fit_{CHOSEN}, {FINAL}: R@1 {100 * MAIN.mean():.2f}')
if 'full: vitb_global' in MODELS:
    b, c, p = mcnemar(HITS[f'test/full: vitb_global/{FINAL}'], MAIN)
    print(f'full vitb_global vs fit_{CHOSEN} on test ({FINAL}): lost {b} / gained {c}, p = {p:.3g}')
'''),
('code', r'''
# the pre-written reading of the results (table at the top)
if CHOSEN == 'vitb_global':
    print('Validation chooses vitb_global: the stage-1 configuration is chosen without the test set'
          + (' (clearly: p < 0.05 against ' if VAL_TEST['p'] < 0.05 else ' (not separated from ') + f"{SECOND}, p = {VAL_TEST['p']:.3g}).")
else:
    print(f'Validation chooses {CHOSEN}, not vitb_global: the honest stage 1 is fit_{CHOSEN} '
          f'({100 * MAIN.mean():.2f} on test); 90.26 stays marked as chosen on the test set.')
if best_proto != FINAL:
    print(f'On validation {CHOSEN} is best with {best_proto}, not {FINAL}: report it; the stage-1 protocol stays as fixed.')
shutil.rmtree(DATA, ignore_errors=True)  # the drone cache; symlinks inside are removed, not followed
print('outputs:', sorted(os.listdir(OUT)), '| checkpoints:', sorted(os.listdir(CK)))
'''),
]


# ------------------------------------------------------------------ W+ frozen, on the nine training campuses
def cut(s, a, b=None):
    """The part of s from the first a up to the next b (default: the end)."""
    i = s.index(a)
    return s[i:] if b is None else s[i:s.index(b, i)]


_T1_SETUP, _T1_SPLIT, _T1_TRAIN = (pick(TANG1, k)[1] for k in ('REPO, DATA, LOGS, OUT', 'def pick_groups', 'def shrink'))
_IDX, _DECODE = DATA[:DATA.index('\nt = time.time()\nXQ')], DATA[DATA.index('\nt = time.time()\nXQ'):]
_IDX = sub(sub(_IDX, "index('test/query_drone')", "index('train/drone')"), "index('test/gallery_satellite')", "index('train/satellite')")
_IDX = sub(_IDX, "sorted(glob.glob(f'{ROOT}/{view}/*/*'))",
           "sorted(p for p in glob.glob(f'{ROOT}/{view}/*/*') if p.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')))")
_IDX = sub(_IDX, "if 'DENSEUAV_ROOT' not in os.environ:  # counts from the repo README\n"
                 "    assert (len(q_paths), len(g_paths), len(names)) == (2331, 18198, 3033)",
           "if not FAKE:\n    assert (len(q_paths), len(g_paths), len(names)) == (6768, 13536, 2256)")

CAMPUS = [
('markdown', r'''
# $W^+$ đóng băng trên 9 campus của tập train (Kaggle GPU T4 ×2)

**Câu hỏi.** $W^+$ (`vote + dense`) đạt $95{,}50\%$ R@1 trên DenseUAV, nhưng được phát triển và chấm trên cùng 2331 truy vấn test, tức cùng 4 khu vực. Con số đó còn đúng ở khu vực khác không? Notebook này chạy lại **đúng** $W^+$ đó, không đổi mã hay tham số, trên 9 campus của tập train. $W^+$ chưa từng được chỉnh trên các campus này.

**Cách làm, chốt trước khi chạy:**

1. **Chia 4 phần theo campus nguyên.** Campus là thành phần liên thông của các vị trí train cách nhau không quá 200 m (658, 298, 6 × 200 và 100 vị trí). Phần 0 là tập kiểm định của `tang1_val_denseuav` (298 + 200), phần 1 là campus 658, hai phần còn lại là {3 × 200} và {2 × 200 + 100}.
2. **Huấn luyện 4 mô hình ViT-B Global**, mỗi mô hình bỏ hẳn một phần, đúng lệnh và tham số của `vitb_global` (lr 0,003, bs 16, 120 epoch, seed 666). Mỗi campus chỉ được chấm bằng mô hình chưa thấy nó.
3. **Chấm** 6768 truy vấn (3 ảnh UAV của mỗi vị trí), gallery là ảnh vệ tinh của cả 2256 vị trí train. Mọi thứ khác giữ nguyên như `wplus_denseuav.ipynb`: tầng 1 D4 + DBA năm, ứng viên trong 50 m, $W$ cục bộ $2\times16$ ô, $K=3$, 5 cụm. `K_CAM` = 1,0, là giá trị notebook đó đã chọn không dùng nhãn.

**Kết quả chính:** R@1 của `vote + dense` trừ R@1 của tầng 1, tính riêng từng campus, rồi kiểm định dấu trên 9 campus. McNemar gộp mọi truy vấn chỉ là kết quả phụ, vì các truy vấn trong một campus không độc lập.

**Đọc kết quả (viết trước khi chạy, chưa có số):**

| `vote + dense` hơn tầng 1 ở | Việc tiếp theo |
|---|---|
| ít nhất 8/9 campus ($p\le0{,}04$) | $W^+$ được xác nhận ngoài 4 khu test. Báo cáo ghi mức tăng theo campus cạnh $95{,}50\%$, rồi mới thử các biến thể phiếu bầu. |
| 6 đến 7 campus | Ghi "tăng nhưng không ổn định theo khu vực". Tìm nguyên nhân ở campus hỏng trước khi cải tiến. |
| không quá 5 campus | $95{,}50\%$ không tổng quát hoá. Ghi vào báo cáo và dừng tối ưu $W^+$ trên DenseUAV. |

**Kết quả phụ:** so với hybrid (tầng 1 + một $W$ ở tâm ảnh). Nếu `vote + dense` không hơn hybrid ở ít nhất 8/9 campus thì chỉ được nói $W^+$ hơn tầng 1, không được nói bỏ phiếu hơn một $W$. Các dòng `vote`, `dense` và tỉ lệ trong 5 m chỉ để mô tả.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`, Input: dataset `netvoych1k/denseuav`. *Save & Run All*. Ước tính khoảng 4 giờ: 4 lần huấn luyện, hai lần song song, mỗi lần 85 đến 89 phút (đo ở `tang1_val_denseuav`), phần còn lại suy từ thời gian của `wplus_denseuav`.

**Nếu phiên bị dừng:** gắn output của chính notebook này vào phiên sau; lần huấn luyện nào đã có `net_119.pth` thì không chạy lại. Gắn output của `tang1_val_denseuav` cũng được: `fit_vitb_global` của nó chính là mô hình của phần 0.

**Output** trong `/kaggle/working/wplus_campus/`: `tests.csv` (kiểm định theo campus), `by_campus.csv`, `summary.csv` (gộp), `per_query.csv` (có vị trí ước lượng), `split.csv`. Checkpoint ở `/kaggle/working/DenseUAV/checkpoints/fit_*/`, cần giữ lại cho các bước chọn biến thể sau này.
'''),
('code', sub(sub(_T1_SETUP, 'tang1_val', 'wplus_campus'), 'import glob, os, queue, shutil, subprocess, sys, time',
             'import copy, glob, math, os, queue, re, shutil, subprocess, sys, time')
 + '\n\n' + cut(SETUP, '@torch.no_grad()')),
('markdown', r'''
## 1. $W^+$ và tự kiểm trên thế giới tổng hợp
Ô dưới chép nguyên từ `wplus_denseuav.ipynb`. Nó phải qua trước khi tốn 3 giờ huấn luyện.
'''),
('code', WPLUS_CORE),
('markdown', r'''
## 2. Dữ liệu và cách chia campus
Truy vấn là `train/drone`, gallery là `train/satellite`. Cách đọc GPS, đổi sang mét và kích thước ô vệ tinh giống `wplus_denseuav.ipynb`. Các campus cách nhau hơn 200 m theo định nghĩa, nên không cần vùng đệm.
'''),
('code', _IDX + r'''

LINK_M = 200.0  # campus = connected component of places within 200 m (the report's definition)
VAL_FRAC = (0.15, 0.25)  # fold 0 = the validation set of tang1_val_denseuav.ipynb, same rule and seed


''' + cut(_T1_SPLIT, 'def pick_groups', 'gps = load_gps') + r'''pairs = cKDTree(xy).query_pairs(LINK_M, output_type='ndarray')
n_camp, camp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy),) * 2),
                                    directed=False)
size = np.bincount(camp)
rest = sorted(set(camp[~pick_groups(camp)]), key=lambda c: (-size[c], c))  # the other campuses, largest first
half = 1 + len(rest) // 2
FOLD = np.zeros(len(names), int)  # held-out fold of each place
for k, cs in enumerate((rest[:1], rest[1:half], rest[half:]), 1):
    FOLD[np.isin(camp, cs)] = k
if not FAKE:
    assert sorted(size, reverse=True) == [658, 298] + [200] * 6 + [100]
    assert np.bincount(FOLD).tolist() == [498, 658, 600, 500]
pd.DataFrame({'place': names, 'campus': camp, 'fold': FOLD, 'east_m': xy[:, 0], 'north_m': xy[:, 1]}).to_csv(
    f'{OUT}/split.csv', index=False)
print(f'{Q} queries, {len(names)} places, {n_camp} campuses')
display(pd.DataFrame({'fold': pd.Series(FOLD).groupby(camp).first(), 'places': size}).rename_axis('campus').sort_values('fold'))
'''),
('markdown', r'''
## 3. Huấn luyện 4 mô hình
Chép từ `tang1_val_denseuav.ipynb`: cùng cache ảnh UAV cạnh ngắn 512 px, cùng lệnh `train.py`, mỗi GPU một lần chạy. Log ở `/kaggle/working/logs/fit_<tên>.log`. Cuối ô, mỗi checkpoint phải đúng cấu hình và đúng số vị trí huấn luyện của phần đó.
'''),
('code', cut(_T1_TRAIN, 'def link', 'IMG = (') + cut(_T1_TRAIN, 'BASE = dict', 'RUNS = {') + r'''RUNS = {r: {'backbone': 'ViTB-224'} for r in ('vitb_global', 'vitb_fold1', 'vitb_fold2', 'vitb_fold3')}  # run k never sees fold k

t = time.time()
for c in names:
    os.makedirs(f'{DATA}/drone/{c}', exist_ok=True)
with ThreadPool(os.cpu_count()) as pool:
    pool.map(shrink, [(p, f'{DATA}/drone/{c}/{os.path.basename(p)}') for p, c in zip(q_paths, q_cls)], chunksize=32)
for k, r in enumerate(RUNS):
    fit = [n for n, f in zip(names, FOLD) if f != k]
    for view, src in (('drone', f'{DATA}/drone'), ('satellite', f'{ROOT}/train/satellite')):
        os.makedirs(f'{DATA}/{r}/{view}', exist_ok=True)
        for c in fit:
            link(f'{src}/{c}', f'{DATA}/{r}/{view}/{c}')
        assert sorted(os.listdir(f'{DATA}/{r}/{view}')) == fit
print(f'{len(q_paths)} drone images cached in {time.time() - t:.0f} s')

''' + sub(cut(_T1_TRAIN, 'DEADLINE_H = float'), "f'{DATA}/fit'", "f'{DATA}/{run}'") + r'''    assert opt['nclasses'] == (FOLD != list(RUNS).index(r)).sum(), (r, 'was trained on another split')
shutil.rmtree(DATA, ignore_errors=True)  # the drone cache; symlinks inside are removed, not followed
'''),
('markdown', r'''
## 4. Tầng 1, hybrid và $W^+$ trên từng phần
Mã tầng 1, hybrid và vòng $W^+$ theo đúng `wplus_denseuav.ipynb`, chỉ khác là mỗi phần dùng mô hình của nó và `K_CAM` cố định 1,0. Mốc: phần 0 ở `tang1_val_denseuav` có R@1 $74{,}16$ (lật ảnh) và $74{,}10$ (D4 + DBA năm). Gắn output của notebook đó thì phải ra đúng hai số này; huấn luyện lại thì có thể lệch chút ít.
'''),
('code', _DECODE.strip('\n') + '\n\n' + cut(VIT, 'IN_MEAN = ') + r'''

K_CAM, RADIUS_M = 1.0, 50.0  # frozen: K_CAM is the label-free pick of wplus_denseuav.ipynb
QK = {h: query_kernels(R_TOK * SAT_SIDE[h] / (K_CAM * h)) for h in HEIGHTS}
POS = torch.from_numpy(pos).float().to(DEV)
K48 = disc_kernels(torch.tensor([[G / 2, G / 2]]), G / 2, 4, 8, 'decay')[0].view(4, 8, -1)  # densev4's one W at the centre
VITS = {}
p_flip, p1, p_single, p_hybrid, p_dense, p_s1dense, n_cand = np.zeros((7, Q), int)  # chosen place of every row, candidates
VOTE, VOTE_DENSE, PSI, SUPPORT, ORACLE = np.zeros((Q, 2)), np.zeros((Q, 2)), np.zeros(Q), np.zeros(Q), np.zeros(Q, bool)


def evaluate(k):
    """Every query of fold k with the model that never saw its campus: fills their rows of the arrays above."""
    rows, t = np.flatnonzero(FOLD[q_lab] == k), time.time()
    n, path = len(rows), ckpt(list(RUNS)[k])
    vit = make_model(SimpleNamespace(**yaml.safe_load(open(f'{os.path.dirname(path)}/opts.yaml'))))
    vit.load_state_dict(torch.load(path, map_location='cpu'))
    VITS.update({d: copy.deepcopy(vit).to(d).eval() for d in DEVS})

    # stage 1: D4 on both views + the two years of a tile (DBA)
    fq, fg = run2(d4_features, XQ[rows], 64).numpy(), run2(d4_features, XG, 64).numpy()
    dba = np.zeros((key.max() + 1, fg.shape[2]), np.float32)
    np.add.at(dba, key, fg[:, 1])
    dba /= np.linalg.norm(dba, axis=1, keepdims=True)
    p_flip[rows] = (fq[:, 0] @ fg[:, 0].T).reshape(n, -1, NG).max(2).argmax(1)
    S1 = (fq[:, 1] @ dba[key].T).reshape(n, -1, NG).max(2)
    p1[rows] = S1.argmax(1)
    cand = np.linalg.norm(xy[None] - xy[p1[rows]][:, None], axis=2) <= RADIUS_M  # (query, place)
    n_cand[rows], ORACLE[rows] = cand.sum(1), cand[np.arange(n), q_lab[rows]]

    # hybrid: one W at the image centre, 4 x 8, f_decay, sector-shift heading
    gi = np.flatnonzero(cand.any(0)[g_lab])  # every image of every place that is a candidate of some query
    Tq, Tg = run2(tokens, XQC[rows], 64), run2(tokens, XG[gi], 64)
    dq, dg = (torch.cat([F.normalize(torch.einsum('bpc,rsp->brsc', T[i:i + 256].to(DEV).float(), K48), dim=-1).half()
                         for i in range(0, len(T), 256)]) for T in (Tq, Tg))
    best = None
    for s in range(8):
        g = dg.roll(s, 2).flatten(1)
        c = torch.cat([(q @ g.T).float() for q in dq.flatten(1).split(256)]) / 32
        best = c if best is None else torch.maximum(best, c)
    S_W = np.full((n, len(g_lab)), -np.inf, np.float32)
    S_W[:, gi] = best.cpu().numpy()
    S_W = S_W.reshape(n, -1, NG).max(2)
    del dq, dg, best, g, c
    torch.cuda.empty_cache()

    CI = np.argsort(~cand, 1, kind='stable')[:, :cand.sum(1).max()]  # (query, slot): candidate places first
    PAD = np.where(np.take_along_axis(cand, CI, 1), 0, -np.inf).astype(np.float32)

    def zc(Sc):  # scores on the candidate slots, z-scored per query over its candidates, 0 on the padding
        s = np.where(PAD == 0, np.take_along_axis(Sc, CI, 1).astype(np.float64), np.nan)
        return np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9)).astype(np.float32)

    top = lambda score: CI[np.arange(n), (score + PAD).argmax(-1)]
    p_single[rows], p_hybrid[rows] = top(zc(S_W)), top(zc(S1) + zc(S_W))

    # W+ on the candidate tiles at the query's height, tokens averaged over the two years
    k2 = key[gi]
    assert (k2[0::2] == k2[1::2]).all()
    TM = Tg[0::2] / 2 + Tg[1::2] / 2  # (place-height, G*G, d) fp16
    row_of = np.full(key.max() + 1, -1)
    row_of[k2[0::2]] = np.arange(len(TM))
    DS = np.full((n, len(names)), -np.inf, np.float32)
    for j, i in enumerate(rows):
        pl, h = np.flatnonzero(cand[j]), int(q_h[i])
        maps = TM[row_of[pl * len(HEIGHTS) + q_hi[i]]].to(DEV)
        r = localize_one(Tq[j].to(DEV), maps, POS[pl], K_CAM * h / G, SAT_SIDE[h] / G, *QK[h])
        VOTE[i], VOTE_DENSE[i] = r['vote'].cpu().numpy(), r['vote_dense'].cpu().numpy()
        PSI[i], SUPPORT[i], DS[j, pl] = r['psi'], r['support'], r['dense'].cpu().numpy()
    p_dense[rows], p_s1dense[rows] = DS.argmax(1), top(zc(S1) + zc(DS))
    ok = lambda p: 100 * (p[rows] == q_lab[rows]).mean()
    print(f'fold {k} ({path}): {n} queries, R@1 flip {ok(p_flip):.2f}, stage 1 {ok(p1):.2f}, hybrid {ok(p_hybrid):.2f}; '
          f'{n_cand[rows].mean():.1f} candidates, oracle {100 * ORACLE[rows].mean():.2f}; {time.time() - t:.0f} s', flush=True)


for k in range(len(RUNS)):
    evaluate(k)
'''),
('markdown', r'''
## 5. Kết quả
- `by_campus`: R@1 từng campus và chênh lệch của `vote + dense` với tầng 1 (`diff`). `oracle` là tỉ lệ ô đúng nằm trong 50 m quanh top-1.
- `tests`: mỗi dòng là một phép so. `better / worse` đếm campus, `sign p` là kiểm định dấu hai phía (campus bằng nhau bị bỏ), `mean diff` là trung bình không trọng số trên các campus. `lost / gained / McNemar p` gộp mọi truy vấn, chỉ để tham khảo.
- `summary`: các chỉ số gộp như `wplus_denseuav.ipynb`.
'''),
('code', HELPERS + r'''
PRIMARY, STAGE1, HYBRID = 'F1 W+: vote + dense', *[r for r in ANCHORS if r.startswith(('stage 1', 'hybrid'))]
ROWS = {**ANCHORS, 'F1 W+: vote': place_err(nearest(VOTE), VOTE), PRIMARY: place_err(nearest(VOTE_DENSE), VOTE_DENSE),
        'F1 W+: dense': place_err(p_dense, pos[p_dense]),
        'F1 W+: stage 1 + dense, lambda 1': place_err(p_s1dense, pos[p_s1dense])}
q_camp = camp[q_lab]
by_camp = lambda x: 100 * pd.Series(np.asarray(x, float)).groupby(q_camp).mean()
R1 = pd.DataFrame({r: by_camp(v[0] == q_lab) for r, v in ROWS.items()})  # (campus, row)

BYC = pd.concat([pd.DataFrame({'fold': pd.Series(FOLD).groupby(camp).first(), 'places': size, 'oracle': by_camp(ORACLE)}), R1,
                 (R1[PRIMARY] - R1[STAGE1]).rename('diff'),
                 by_camp(ROWS[PRIMARY][1] <= 5).rename('vote + dense: err <= 5 m')], axis=1).rename_axis('campus')
BYC.to_csv(f'{OUT}/by_campus.csv')
display(BYC.round(2))


def campus_test(new, ref):
    """Sign test over campuses of R@1 new - ref (primary), and the pooled exact McNemar (reference only)."""
    d = R1[new] - R1[ref]
    up, down = int((d > 0).sum()), int((d < 0).sum())
    return {'better': up, 'worse': down, 'campuses': len(d), 'sign p': binomtest(up, up + down).pvalue if up + down else 1.0,
            'mean diff': d.mean(), 'min diff': d.min(), 'max diff': d.max(),
            **dict(zip(('lost', 'gained', 'McNemar p'), mcnemar(ROWS[new][0] == q_lab, ROWS[ref][0] == q_lab)))}


TESTS = pd.DataFrame({f'{a} vs {b}': campus_test(a, b) for a, b in (
    (PRIMARY, STAGE1), (PRIMARY, HYBRID), (HYBRID, STAGE1), (PRIMARY, 'F1 W+: vote'), (PRIMARY, 'F1 W+: dense'))}).T
TESTS.to_csv(f'{OUT}/tests.csv')
display(TESTS.round(4))

SUM = pd.DataFrame({r: metrics(*v, REFS) for r, v in ROWS.items()}).T
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(4))

pd.DataFrame({'query': [os.path.relpath(p, ROOT) for p in q_paths], 'campus': q_camp, 'fold': FOLD[q_lab], 'height': q_h,
              'true place': q_lab, 'candidates': n_cand, 'oracle': ORACLE, 'support': SUPPORT, 'psi (deg)': np.degrees(PSI),
              **{f'{n} {a} (m)': P[:, j] for n, P in (('true', pos[q_lab]), ('vote', VOTE), ('vote + dense', VOTE_DENSE))
                 for j, a in enumerate(('east', 'south'))},
              **{f'{r}: place': v[0] for r, v in ROWS.items()}, **{f'{r}: err (m)': v[1] for r, v in ROWS.items()}}
             ).to_csv(f'{OUT}/per_query.csv', index=False)

# the pre-written reading (table at the top)
up, up_h, n = TESTS['better'].iloc[0], TESTS['better'].iloc[1], len(R1)
print(f'PRIMARY: vote + dense beats stage 1 on {up:.0f} of {n} campuses, sign p = {TESTS["sign p"].iloc[0]:.4f}, '
      f'mean diff {TESTS["mean diff"].iloc[0]:+.2f} points')
print('->', 'W+ is confirmed outside the four test areas' if up >= 8 else
      'W+ helps but not in every area: look at the failing campuses before any upgrade' if up >= 6 else
      '95.50 does not generalise: report it and stop tuning W+ on DenseUAV')
print(f'vs the hybrid: better on {up_h:.0f} of {n} campuses ->', 'voting beats one W at the centre' if up_h >= 8 else
      'only claim that W+ beats stage 1, not that voting beats one W')
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 6. Giới hạn
- Chín campus vẫn thuộc một bộ dữ liệu: cùng máy ảnh, cùng độ cao, cùng nguồn ảnh vệ tinh. Kết quả nói về khu vực mới, không nói về máy bay hay địa hình khác.
- Các campus trong cùng một phần dùng chung một mô hình, nên không độc lập hoàn toàn. Mỗi mô hình chỉ có một seed.
- Mỗi mô hình huấn luyện trên 1598 đến 1758 vị trí thay vì 2256, nên R@1 tuyệt đối không so trực tiếp với $90{,}26$ và $95{,}50$. Chỉ chênh lệch trong cùng một campus là có nghĩa.
- Hai campus của phần 0 đã được dùng để chọn ViT-B cho tầng 1 (`tang1_val_denseuav`). Phép so chính dùng cùng một mô hình ở cả hai vế nên lựa chọn đó không thiên vị $W^+$.
- Sau lần chạy này, 9 campus trở thành tập kiểm định của $W^+$. Biến thể chọn trên chúng phải được xác nhận ở nơi khác.
'''),
]


# ------------------------------------------------------------------ voting variants with the stage-1 score, nine campuses
_EVAL, _RES = pick(CAMPUS, 'def evaluate')[1], pick(CAMPUS, 'def campus_test')[1]

VARIANTS = [
('markdown', r'''
# Biến thể phiếu bầu của $W^+$, cộng điểm tầng 1, trên 9 campus (Kaggle GPU T4 ×2)

**Câu hỏi.** Ở `wplus_campus_denseuav` (22/12/2026), $W^+$ hơn tầng 1 trên 9/9 campus nhưng chỉ hơn hybrid (tầng 1 + một $W$ ở tâm ảnh) trên 5/9. Phép so đó không cân: hybrid cộng điểm tầng 1, $W^+$ thì không. Khi hai vế cùng cộng điểm tầng 1, bỏ phiếu có hơn một $W$ không? Và ba cách lọc phiếu dưới đây có giúp thêm không?

**Điểm phiếu của một ứng viên.** Mỗi tâm token UAV bỏ phiếu cho 3 tâm vệ tinh giống nhất, đúng như $W^+$ gốc. Điểm của một phiếu là số phiếu cùng cụm (bán kính 1 token, 1,5 quạt). Phiếu thuộc về vị trí có GPS gần nó nhất trong mọi vị trí. Ứng viên nhận điểm của phiếu tốt nhất thuộc về nó, hoặc 0 nếu không có phiếu. Sau đó cộng như hybrid: $z(s_1)+z(\text{phiếu})$, $\lambda=1$. Không có tham số mới. Bước kiểm chứng dày bỏ đi vì nó không giúp gì ở lần chạy trước.

**Bốn cấu hình, liệt kê trước:**

| Tên | Token để so | Phiếu được giữ |
|---|---|---|
| `votes` | token thô | tất cả ($W^+$ gốc) |
| `votes, mutual` | token thô | chỉ phiếu hai chiều: tâm UAV cũng nằm trong 3 tâm UAV giống tâm vệ tinh đó nhất |
| `votes, diff` | token vi sai | tất cả |
| `votes, diff, mutual` | token vi sai | chỉ phiếu hai chiều |

Token vi sai là cặp hiệu (trái–phải, trên–dưới) của các token kề nhau. Khi thử hướng $\psi$, cặp hiệu của ảnh UAV được **xoay theo $\psi$** trước khi so. Không xoay thì một cặp khớp đúng chỉ có độ giống $\cos\psi$ (đã chứng minh trong Lean: `axis_diff_inner`, `axis_diff_steered`); ô tự kiểm có đối chứng cho việc này.

**Cách đọc, viết trước khi chạy.** Đơn vị là campus. "Đạt" nghĩa là hơn ở ít nhất 8/9 campus; campus bằng nhau không tính là hơn.

1. **Chọn cấu hình.** So ba cấu hình lọc phiếu với `votes`, tất cả đều cộng điểm tầng 1. Trong các cấu hình đạt, chọn cấu hình có mức tăng trung bình lớn nhất. Không cấu hình nào đạt thì giữ `votes`.
2. **Kết quả chính:** cấu hình đã chọn so với hybrid.

| Cấu hình đã chọn so với hybrid | Việc tiếp theo |
|---|---|
| hơn ở ít nhất 8/9 campus | Trên 9 campus này, bỏ phiếu hơn một $W$ khi cùng có điểm tầng 1. Chốt cấu hình này, sang bước đổi backbone, rồi xác nhận trên dữ liệu khác. |
| không quá 7/9 campus | Dừng cải tiến phiếu bầu trên DenseUAV. Báo cáo ghi: hybrid cho R@1, $W^+$ cho toạ độ và hướng bay. |

Nếu không cấu hình nào thật sự hơn và các campus độc lập, xác suất để ít nhất một trong bốn cấu hình hơn hybrid ở 8/9 campus do may mắn không quá $4\times10/512\approx7{,}8\%$.

**Đây là bước chọn, không phải xác nhận.** Giả thuyết "thiếu điểm tầng 1" được rút ra từ chính 9 campus này, nên kết quả dương vẫn phải kiểm ở nơi khác. Notebook không chạm vào tập test.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`. Input, **bắt buộc cả hai**:
- dataset `netvoych1k/denseuav`;
- output của lần chạy `wplus_campus_denseuav` (có 4 thư mục `fit_*`). Thiếu thì notebook dừng ngay ở ô 3, không huấn luyện lại.

*Save & Run All*. Ước tính 35–45 phút, chưa đo trên T4: lần trước mỗi phần mất 341–396 s, và trên máy cá nhân bốn cấu hình chậm hơn $W^+$ gốc khoảng 1,3 lần (74 so với 58 ms mỗi truy vấn).

**Output** trong `/kaggle/working/wplus_variants/`: `tests.csv`, `by_campus.csv`, `summary.csv`, `votes.csv` (phiếu đúng bị loại bao nhiêu), `per_query.csv`.
'''),
('code', sub(pick(CAMPUS, 'def run2')[1], 'wplus_campus', 'wplus_variants')),
('markdown', r'''
## 1. $W^+$ gốc, các biến thể và tự kiểm
Ô đầu chép nguyên từ `wplus_denseuav.ipynb`. Ô sau thêm phiếu hai chiều, token vi sai và điểm phiếu theo ứng viên. Tự kiểm trên thế giới tổng hợp: `votes` phải cho đúng cụm thắng của $W^+$ gốc; cả bốn cấu hình phải tìm được vị trí đúng và hướng đúng; token vi sai **không xoay** phải kém hẳn.
'''),
('code', WPLUS_CORE),
('code', r'''
CONFIGS = {'votes': (False, False), 'votes, mutual': (False, True),
           'votes, diff': (True, False), 'votes, diff, mutual': (True, True)}  # name -> (differential tokens, mutual votes)


def diff_tokens(T):
    """tokens (b, G*G, d) -> (b, G*G, 2d): differences of neighbouring tokens along the columns, then along the rows
    (central inside the grid, one-sided on its rim)."""
    row, col = torch.gradient(T.float().unflatten(1, (G, G)), dim=(1, 2))
    return torch.cat([col, row], -1).flatten(1, 2)


def rot_match_diff(dq, dr):
    """rot_match for differential tokens: before shift s is scored, the (column, row) pair of the drone cells is turned by
    psi = -s * DTH into the map frame (Lean: axis_diff_steered)."""
    a, b = dq.chunk(2, -1)
    r, out = dr.unflatten(1, (N_R, N_T)).half(), []
    for s in range(N_T):
        cs, sn = math.cos(-s * DTH), math.sin(-s * DTH)
        q = torch.cat([cs * a - sn * b, sn * a + cs * b], -1)
        out.append(q.flatten(1).half() @ r.roll(s, 2).flatten(1).T)
    return torch.stack(out).float().div(N_R * N_T).max(0)


def cast_votes(oq, P, d, s, rho, mutual, K=VOTE_K):
    """The votes of vote_pose, all of them: positions C (m K, 2), headings, scores and neighbourhoods. mutual: the vote of
    drone centre i for tile centre j is kept only if i is among the K drone centres nearest to j (all kept if none is).
    A dropped vote scores -1 and counts for nobody."""
    dk, idx = d.topk(K, 1, largest=False)
    psi = -s.gather(1, idx).float() * DTH
    C = (P[idx] - rot(oq[:, None], psi)).reshape(-1, 2)
    alive = torch.ones_like(idx, dtype=torch.bool)
    if mutual:
        back = d.topk(K, 0, largest=False).indices  # (K, V): the drone centres each tile centre chooses
        alive = (back[:, idx] == torch.arange(len(d), device=d.device)[:, None]).any(0)
        if not alive.any():
            alive = ~alive
    psi, dk, alive = psi.reshape(-1), dk.reshape(-1), alive.reshape(-1)
    near = torch.cdist(C, C) <= rho
    near &= ((psi[:, None] - psi[None] + math.pi) % (2 * math.pi) - math.pi).abs() <= 1.5 * DTH
    near &= alive[None] & alive[:, None]
    score = near.sum(1) - 0.5 * dk / dk.max().clamp_min(1e-9)
    return C, psi, torch.where(alive, score, torch.full_like(score, -1.0)), near


def cluster(C, psi, near, w):
    """Mean position and circular mean heading of the neighbourhoods of the votes w (n,)."""
    m = near[w].float()
    return m @ C / m.sum(1, keepdim=True).clamp_min(1), torch.atan2(m @ torch.sin(psi), m @ torch.cos(psi))


def place_votes(C, psi, score, near, places, pl):
    """Vote score, position and heading of every candidate place pl (n,) (indices into places (N, 2)): the best vote whose
    nearest place, among ALL places, is that candidate; score 0 and the place itself when it has no vote."""
    owner = torch.cdist(C, places).argmin(1)
    best, w = torch.where(owner[None] == pl[:, None], score, score.new_tensor(-1.0)).max(1)
    X, ang = cluster(C, psi, near, w)
    has = best > 0
    return best.clamp_min(0), torch.where(has[:, None], X, places[pl]), torch.where(has, ang, torch.zeros_like(ang))


@torch.no_grad()
def vote_configs(tq, maps, ppos, sp_q, sp_g, kq, lq):
    """cast_votes of every configuration for one drone image (arguments as localize_one)."""
    P, oq, out = (ppos[:, None] + (LR - G / 2) * sp_g).flatten(0, 1), (lq - G / 2) * sp_q, {}
    for diff in (False, True):
        f, match = (diff_tokens, rot_match_diff) if diff else (lambda T: T, rot_match)
        sim, s = match(describe(f(tq[None]), kq)[0], describe(f(maps), KR).flatten(0, 1))
        for name, (df, mutual) in CONFIGS.items():
            if df == diff:
                out[name] = cast_votes(oq, P, 1 - sim, s, VOTE_RHO * sp_g, mutual)
    return out


def selfcheck_variants(n=24):
    ppos, maps, view, sp_g = synthetic_world()
    sp_q = 80 / G
    kq, lq = query_kernels(R_TOK * sp_g / sp_q)
    hit, dpsi, kept, plain = dict.fromkeys(CONFIGS, 0), {c: [] for c in CONFIGS}, {c: [] for c in CONFIGS}, 0
    for i, psi, cand in synthetic_queries(ppos, n):
        tq = view(ppos[i], psi, sp_q)
        args = (tq, maps[cand], ppos[cand], sp_q, sp_g, kq, lq)
        V, ref = vote_configs(*args), localize_one(*args)
        for c, v in V.items():
            sc, X, ang = place_votes(*v, ppos, cand)
            j = int(sc.argmax())
            hit[c] += int(cand[j]) == i
            dpsi[c].append(abs((float(ang[j]) - psi + math.pi) % (2 * math.pi) - math.pi))
            true = (v[0] - ppos[i]).norm(dim=1) <= VOTE_RHO * sp_g
            kept[c].append(float((true & (v[2] > 0)).sum() / true.sum().clamp_min(1)))
        C, a, sc, near = V['votes']  # the unfiltered votes must give the winning cluster of the original W+
        X, _ = cluster(C, a, near, sc.argmax()[None])
        assert torch.allclose(X[0], ref['vote'], atol=1e-3) and abs(float(sc.max()) - ref['support']) < 1e-3
        # negative control: differential tokens compared along the fixed image axes, not turned with the heading
        sim, s = rot_match(describe(diff_tokens(tq[None]), kq)[0], describe(diff_tokens(maps[cand]), KR).flatten(0, 1))
        P = (ppos[cand][:, None] + (LR - G / 2) * sp_g).flatten(0, 1)
        plain += int(cand[place_votes(*cast_votes((lq - G / 2) * sp_q, P, 1 - sim, s, VOTE_RHO * sp_g, False), ppos, cand)[0].argmax()]) == i
    print(f'selfcheck_variants, places found of {n}: {hit}; differential tokens NOT turned with the heading: {plain}')
    print('worst heading error (deg):', {c: round(math.degrees(max(v)), 1) for c, v in dpsi.items()},
          '| true votes kept:', {c: round(float(np.mean(v)), 3) for c, v in kept.items()})
    assert min(hit.values()) >= 0.9 * n, hit
    assert max(np.median(v) for v in dpsi.values()) <= DTH, 'wrong heading: check the sign of psi in rot_match_diff'
    assert plain <= 0.7 * hit['votes, diff'], 'the control should fail: the steering is not what makes diff tokens work'


selfcheck_variants()
'''),
('markdown', r'''
## 2. Dữ liệu, các phần và 4 checkpoint
Giống `wplus_campus_denseuav.ipynb`. Bốn checkpoint phải đến từ cùng một lần chạy và đúng cách chia: mỗi mô hình có số lớp bằng số vị trí nằm ngoài phần của nó.
'''),
('code', pick(CAMPUS, 'def pick_groups')[1] + r'''
RUNS = ('vitb_global', 'vitb_fold1', 'vitb_fold2', 'vitb_fold3')  # run k never saw fold k
_f1 = sorted(glob.glob(f'{INPUT}/**/fit_vitb_fold1/net_119.pth', recursive=True))
assert _f1, 'attach the output of wplus_campus_denseuav (Add Input > Notebooks): its four fit_* checkpoints are needed'


def ckpt(run):
    # next to fit_vitb_fold1, never the fit_vitb_global of another attached notebook
    return f'{os.path.dirname(os.path.dirname(_f1[0]))}/fit_{run}/net_119.pth'


for k, r in enumerate(RUNS):
    assert os.path.exists(ckpt(r)), f'missing {ckpt(r)}'
    opt = yaml.safe_load(open(f'{os.path.dirname(ckpt(r))}/opts.yaml'))
    assert opt['backbone'] == 'ViTB-224' and opt['nclasses'] == (FOLD != k).sum(), (r, 'was trained on another split')
print('checkpoints from', os.path.dirname(os.path.dirname(_f1[0])))
'''),
('markdown', r'''
## 3. Tầng 1, hybrid và bốn cấu hình trên từng phần
Tầng 1 và hybrid chép nguyên từ notebook trước. Cuối ô, nếu có `wplus_campus/per_query.csv` của lần chạy trước thì so từng truy vấn: tầng 1, hybrid và `vote` phải trùng.
'''),
('code', cut(_EVAL, _EVAL[:20], 'p_flip, p1, p_single') + r'''p_flip, p1, p_single, p_hybrid, n_cand = np.zeros((5, Q), int)  # chosen place of every row, candidates
ORACLE = np.zeros(Q, bool)
ALONE = {c: np.zeros((Q, 2)) for c in CONFIGS}         # position of the winning cluster, no stage-1 score
P_SUM = {c: np.zeros(Q, int) for c in CONFIGS}         # place chosen by z(stage 1) + z(votes)
X_SUM = {c: np.zeros((Q, 2)) for c in CONFIGS}         # and its position
PSI = {c: np.zeros(Q) for c in CONFIGS}                # and heading
N_VOTE = {c: np.zeros((Q, 3), int) for c in CONFIGS}   # kept votes, kept votes near the truth, all votes near the truth


''' + cut(_EVAL, 'def evaluate', '    DS = np.full(') + r'''    VS = {c: np.full((n, len(names)), -np.inf, np.float32) for c in CONFIGS}
    XS = {c: np.zeros((n, len(names), 3), np.float32) for c in CONFIGS}  # position and heading of every candidate
    for j, i in enumerate(rows):
        pl, h = np.flatnonzero(cand[j]), int(q_h[i])
        maps, sp_g = TM[row_of[pl * len(HEIGHTS) + q_hi[i]]].to(DEV), SAT_SIDE[h] / G
        ipl = torch.from_numpy(pl).to(DEV)
        for c, v in vote_configs(Tq[j].to(DEV), maps, POS[ipl], K_CAM * h / G, sp_g, *QK[h]).items():
            C, a, sc, near = v
            s, X, ang = place_votes(*v, POS, ipl)
            true = (C - POS[q_lab[i]]).norm(dim=1) <= VOTE_RHO * sp_g  # label used for the vote statistics only
            VS[c][j, pl], XS[c][j, pl] = s.cpu().numpy(), torch.cat([X, ang[:, None]], 1).cpu().numpy()
            ALONE[c][i] = cluster(C, a, near, sc.argmax()[None])[0][0].cpu().numpy()
            N_VOTE[c][i] = [int((sc > 0).sum()), int((true & (sc > 0)).sum()), int(true.sum())]
    ok = lambda p: 100 * (p[rows] == q_lab[rows]).mean()
    for c in CONFIGS:
        P_SUM[c][rows] = top(zc(S1) + zc(VS[c]))
        best = XS[c][np.arange(n), P_SUM[c][rows]]
        X_SUM[c][rows], PSI[c][rows] = best[:, :2], best[:, 2]
    print(f'fold {k}: {n} queries, R@1 stage 1 {ok(p1):.2f}, hybrid {ok(p_hybrid):.2f}, stage 1 + '
          + ', '.join(f'[{c}] {ok(P_SUM[c]):.2f}' for c in CONFIGS) + f'; {time.time() - t:.0f} s', flush=True)


for k in range(len(RUNS)):
    evaluate(k)
''' + cut(HELPERS, 'def nearest', 'def mcnemar') + r'''_old = sorted(glob.glob(f'{INPUT}/**/wplus_campus/per_query.csv', recursive=True))
if _old:  # the frozen rows of the first run, query by query
    old = pd.read_csv(_old[0])
    assert (old['query'].str.replace('\\', '/') == [os.path.relpath(p, ROOT).replace('\\', '/') for p in q_paths]).all()
    AGREE = {r: 100 * (old[f'{r}: place'].to_numpy() == p).mean() for r, p in (
        ('stage 1: ViT-B D4 + DBA', p1), ('hybrid: stage 1 + one W, fixed (densev4)', p_hybrid), ('F1 W+: vote', nearest(ALONE['votes'])))}
    print('same place as in the first run (% of queries):', {r: round(v, 2) for r, v in AGREE.items()})
    if min(AGREE.values()) < 99:
        print('WARNING: the first run is not reproduced; find out why before reading the results')
else:
    print('no per_query.csv of the first run attached; expected pooled R@1: stage 1 82.98, hybrid 88.27, vote alone 90.19')
'''),
('markdown', r'''
## 4. Kết quả
- `by_campus`: R@1 từng campus. Các dòng `stage 1 + ...` là bốn cấu hình được so; các dòng `alone` không có điểm tầng 1, chỉ để mô tả.
- `tests`: `better / worse` đếm campus, `sign p` là kiểm định dấu hai phía. McNemar gộp mọi truy vấn chỉ để tham khảo.
- `votes`: phiếu đúng là phiếu cách vị trí thật không quá bán kính cụm (dùng nhãn, chỉ để phân tích). `true votes kept` là tỉ lệ phiếu đúng còn lại sau khi lọc; `share of true votes` là tỉ lệ phiếu đúng trong các phiếu được giữ.
'''),
('code', HELPERS + r'''
STAGE1, HYBRID = [r for r in ANCHORS if r.startswith(('stage 1', 'hybrid'))]
SUM_ROW = {c: f'stage 1 + {c}' for c in CONFIGS}
ROWS = {**ANCHORS, **{SUM_ROW[c]: place_err(P_SUM[c], X_SUM[c]) for c in CONFIGS},
        **{f'{c} alone': place_err(nearest(ALONE[c]), ALONE[c]) for c in CONFIGS}}
''' + cut(_RES, 'q_camp = camp[q_lab]', 'BYC = ') + r'''BYC = pd.concat([pd.DataFrame({'fold': pd.Series(FOLD).groupby(camp).first(), 'places': size, 'oracle': by_camp(ORACLE)}), R1],
                axis=1).rename_axis('campus')
BYC.to_csv(f'{OUT}/by_campus.csv')
display(BYC.round(2).T)


''' + cut(_RES, 'def campus_test', 'TESTS = ') + r'''BASE_ROW, NEED = SUM_ROW['votes'], 8  # a configuration passes when it is better on at least 8 of the 9 campuses
CHOICE = pd.DataFrame({r: campus_test(r, BASE_ROW) for r in SUM_ROW.values() if r != BASE_ROW}).T  # step 1: the filters
passed = CHOICE[CHOICE['better'] >= NEED]
CHOSEN = passed['mean diff'].astype(float).idxmax() if len(passed) else BASE_ROW
VS_H = pd.DataFrame({r: campus_test(r, HYBRID) for r in SUM_ROW.values()}).T  # step 2 is the row CHOSEN
MORE = pd.DataFrame({f'{a} vs {b}': campus_test(a, b) for a, b in ((BASE_ROW, STAGE1), (HYBRID, STAGE1), (BASE_ROW, 'votes alone'))}).T
TESTS = pd.concat([CHOICE.rename(lambda r: f'{r} vs {BASE_ROW}'), VS_H.rename(lambda r: f'{r} vs hybrid'), MORE])
TESTS.to_csv(f'{OUT}/tests.csv')
display(TESTS.round(4))

SUM = pd.DataFrame({r: metrics(*v, REFS) for r, v in ROWS.items()}).T
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(4))

VOTES = pd.DataFrame({c: {'votes per query': v[:, 0].mean(), 'true votes kept (%)': 100 * v[:, 1].sum() / max(v[:, 2].sum(), 1),
                          'share of true votes (%)': 100 * v[:, 1].sum() / max(v[:, 0].sum(), 1),
                          'queries with no true vote (%)': 100 * (v[:, 1] == 0).mean()} for c, v in N_VOTE.items()}).T
VOTES.to_csv(f'{OUT}/votes.csv')
display(VOTES.round(2))

pd.DataFrame({'query': [os.path.relpath(p, ROOT) for p in q_paths], 'campus': q_camp, 'fold': FOLD[q_lab], 'height': q_h,
              'true place': q_lab, 'true east (m)': pos[q_lab, 0], 'true south (m)': pos[q_lab, 1], 'candidates': n_cand, 'oracle': ORACLE,
              **{f'{SUM_ROW[c]}: {a} (m)': X_SUM[c][:, j] for c in CONFIGS for j, a in enumerate(('east', 'south'))},
              **{f'{SUM_ROW[c]}: psi (deg)': np.degrees(PSI[c]) for c in CONFIGS},
              **{f'{c}: {a}': N_VOTE[c][:, j] for c in CONFIGS for j, a in enumerate(('kept', 'kept true', 'all true'))},
              **{f'{r}: place': v[0] for r, v in ROWS.items()}, **{f'{r}: err (m)': v[1] for r, v in ROWS.items()}}
             ).to_csv(f'{OUT}/per_query.csv', index=False)

# the pre-written reading (tables at the top)
h, n = VS_H.loc[CHOSEN], len(R1)
print(f'STEP 1: {len(passed)} of 3 filters beat [{BASE_ROW}] on at least {NEED} campuses -> chosen: [{CHOSEN}]')
print(f'STEP 2 (PRIMARY): [{CHOSEN}] vs the hybrid: better on {h["better"]:.0f}, worse on {h["worse"]:.0f} of {n} campuses, '
      f'sign p = {h["sign p"]:.4f}, mean diff {h["mean diff"]:+.2f} points')
print('->', 'on these campuses voting beats one W once both have the stage-1 score: keep this configuration, confirm it on other data'
      if h['better'] >= NEED else 'stop tuning the votes on DenseUAV: hybrid for R@1, W+ for the position in metres and the heading')
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 5. Giới hạn
- Đây là bước chọn trên 9 campus mà giả thuyết cũng được rút ra từ đó. Con số của cấu hình thắng vì vậy lạc quan, và phải được đo lại trên dữ liệu khác trước khi vào kết luận chính.
- Chín campus thuộc một bộ dữ liệu; các campus trong một phần dùng chung một mô hình, mỗi mô hình một seed.
- Điểm tầng 1 được cộng với $\lambda=1$, đúng như hybrid; $\lambda$ không được chỉnh.
- Token vi sai lấy hiệu trên lưới $14\times14$ (khoảng 5,9 m mỗi token ở H80), nên bỏ mất phần thông tin nằm trong một token.
'''),
]


# ------------------------------------------------------------------ is it the votes or the token? one W with differential tokens
_VCORE, _VEVAL, _VCKPT = (pick(VARIANTS, k)[1] for k in ('def cast_votes', 'P_SUM = {c', '_f1 = sorted'))

ONEW = [
('markdown', r'''
# Bỏ phiếu hay token vi sai? Một $W$ tại tâm ảnh với token vi sai, trên 9 campus (Kaggle GPU T4 ×2)

**Câu hỏi.** Ở `wplus_variants_denseuav` (22/12/2026), tầng 1 + phiếu vi sai hai chiều hơn hybrid ở 9/9 campus (R@1 gộp $92{,}36$ so với $88{,}27$). Phép so đó đổi hai thứ cùng lúc: cách ghép (bỏ phiếu thay cho một $W$ tại tâm ảnh) và token (vi sai thay cho thô). Notebook này cho **một $W$ tại tâm ảnh cũng dùng token vi sai**, rồi so lại. Khi cùng token, bỏ phiếu còn hơn không?

**Các dòng một $W$, đều cộng điểm tầng 1 với $\lambda=1$ như hybrid:**

| Tên | Token | Ô của $W$ |
|---|---|---|
| hybrid | thô | $4\times8$, hướng bước 45° (như cũ) |
| `one W 4x8, diff` | vi sai | $4\times8$, hướng bước 45° |
| `one W 4x16, diff` | vi sai | $4\times16$, hướng bước 22,5° |
| `one W 4x16, raw` | thô | $4\times16$, chỉ để mô tả |

Dòng $4\times16$ có mặt vì bỏ phiếu thử hướng theo bước 22,5°. Token vi sai phải xoay theo hướng, nên bước 45° có thể làm một $W$ thiệt. Có cả hai dòng thì đối chứng không bị yếu vì lý do đó. Cặp hiệu được xoay theo hướng đang thử, đúng như ở phiếu.

**Các dòng phiếu không tính lại:** chúng được đọc từ `per_query.csv` của lần chạy `wplus_variants_denseuav`, cùng truy vấn và cùng 4 checkpoint. Notebook tính lại tầng 1 và hybrid, và dừng nếu chúng không trùng với file đó ở ít nhất 99% truy vấn.

**Cách đọc, viết trước khi chạy.** Đơn vị là campus, "đạt" là hơn ở ít nhất 8/9 campus. Kết quả chính: cấu hình phiếu đã chọn (`votes, diff, mutual`) so với **từng** dòng một $W$ vi sai.

| `votes, diff, mutual` | Được nói gì |
|---|---|
| đạt so với **cả hai** dòng một $W$ vi sai | Trên 9 campus này, khi cùng token, bỏ phiếu vẫn hơn một $W$. Vẫn cần xác nhận trên dữ liệu khác. |
| không đạt với ít nhất một dòng | Không được nói bỏ phiếu hơn một $W$ về R@1. Phần tăng so với hybrid phải ghi là nhờ token vi sai, hoặc nhờ cả hai mà chưa tách được. $W^+$ vẫn cho toạ độ và hướng bay. |

**Kết quả phụ:** một $W$ vi sai so với hybrid, cùng ngưỡng. Đạt thì token vi sai giúp cả khi không bỏ phiếu. Bảng `split` tách mức tăng thành phần của token và phần của bỏ phiếu.

**Giới hạn biết trước:** cấu hình phiếu được chọn trong bốn cấu hình trên chính 9 campus này, còn một $W$ thì không được chọn gì, nên phép so hơi thiên về bỏ phiếu. Đây vẫn không phải bước xác nhận. Notebook không chạm vào tập test.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`. Input, **bắt buộc cả ba**:
- dataset `netvoych1k/denseuav`;
- output của lần chạy `wplus_campus_denseuav` (có 4 thư mục `fit_*`);
- output của lần chạy `wplus_variants_denseuav` (có `wplus_variants/per_query.csv`).

*Save & Run All*. Không huấn luyện. Ước tính 20–35 phút, chưa đo: `wplus_variants_denseuav` mất 34 phút cho đọc ảnh và 4 phần, kể cả phần bỏ phiếu mà notebook này không chạy.

**Output** trong `/kaggle/working/onew_diff/`: `tests.csv`, `by_campus.csv`, `split.csv` (chia campus), `gain_split.csv`, `summary.csv`, `per_query.csv`.
'''),
('code', sub(pick(CAMPUS, 'def run2')[1], 'wplus_campus', 'onew_diff')),
('markdown', r'''
## 1. Một $W$ tại tâm ảnh và tự kiểm
`diff_tokens` chép nguyên từ `wplus_variants_denseuav.ipynb`. Tự kiểm trên thế giới tổng hợp: token vi sai có xoay phải tìm được vị trí đúng, không xoay phải kém hẳn.
'''),
('code', COMMON + '\n\n' + cut(_VCORE, 'def diff_tokens', 'def rot_match_diff') + r'''CENTRE = torch.tensor([[G / 2, G / 2]])
K48 = disc_kernels(CENTRE, G / 2, 4, 8, 'decay')[0].view(4, 8, -1)  # densev4's one W at the centre
K416 = disc_kernels(CENTRE, G / 2, 4, 16, 'decay')[0].view(4, 16, -1)
ONE_W = {'4x8, raw': (K48, False), '4x8, diff': (K48, True), '4x16, raw': (K416, False), '4x16, diff': (K416, True)}


@torch.no_grad()
def one_w(Tq, Tg, K, diff, steer=True):
    """(query, image) similarity of one W at the image centre, K (rings, sectors, G*G): the max over cyclic sector shifts
    of the mean cell cosine. diff: differential tokens, whose (column, row) pair in the drone image is turned by the
    heading of every shift, psi = -s * sector, before it is scored (as rot_match_diff of the votes)."""
    (n_r, n_t), f = K.shape[:2], diff_tokens if diff else (lambda T: T)
    dq, dg = (torch.cat([F.normalize(torch.einsum('bpc,rsp->brsc', f(T[i:i + 256].to(DEV).float()), K), dim=-1).half()
                         for i in range(0, len(T), 256)]) for T in (Tq, Tg))
    best = None
    for s in range(n_t):
        q, g = dq, dg.roll(s, 2).flatten(1)
        if diff and steer:
            (a, b), psi = dq.float().chunk(2, -1), -2 * math.pi * s / n_t
            q = torch.cat([math.cos(psi) * a - math.sin(psi) * b, math.sin(psi) * a + math.cos(psi) * b], -1).half()
        c = torch.cat([(x @ g.T).float() for x in q.flatten(1).split(256)]) / (n_r * n_t)
        best = c if best is None else torch.maximum(best, c)
    return best


def selfcheck_onew(n=24):
    ppos, maps, view, _ = synthetic_world()
    hit = dict.fromkeys([*ONE_W, '4x8, diff, not turned', '4x16, diff, not turned'], 0)
    for i, psi, cand in synthetic_queries(ppos, n):
        tq = view(ppos[i], psi, 80 / G)[None]
        for c in hit:
            K, diff = ONE_W[c.replace(', not turned', '')]
            hit[c] += int(cand[one_w(tq, maps[cand], K, diff, 'not turned' not in c)[0].argmax()]) == i
    print(f'selfcheck_onew, places found of {n}: {hit}')
    for c in ('4x8, diff', '4x16, diff'):
        assert hit[c] >= 0.8 * n and hit[f'{c}, not turned'] <= 0.7 * hit[c], 'wrong heading: check the sign of psi in one_w'


selfcheck_onew()
'''),
('markdown', r'''
## 2. Dữ liệu, các phần, 4 checkpoint và kết quả phiếu của lần trước
Cách chia và các checkpoint giống `wplus_variants_denseuav.ipynb`. Thiếu một trong ba input thì notebook dừng ở ô này.
'''),
('code', _VCKPT + r'''
_old = sorted(glob.glob(f'{INPUT}/**/wplus_variants/per_query.csv', recursive=True))
assert _old, 'attach the output of wplus_variants_denseuav (Add Input > Notebooks): its wplus_variants/per_query.csv is needed'
OLD = pd.read_csv(_old[0])
assert OLD['query'].str.replace('\\', '/').tolist() == [os.path.relpath(p, ROOT).replace('\\', '/') for p in q_paths], 'other queries'
print('votes from', _old[0])
'''),
('markdown', r'''
## 3. Tầng 1 và các dòng một $W$ trên từng phần
Tầng 1, tập ứng viên và cách cộng điểm chép nguyên từ `wplus_campus_denseuav.ipynb`.
'''),
('code', sub(cut(_EVAL, _EVAL[:20], 'p_flip, p1, p_single'), "K48 = disc_kernels(torch.tensor([[G / 2, G / 2]]), G / 2, 4, 8, 'decay')[0].view(4, 8, -1)  # densev4's one W at the centre\n", '')
 + r'''p_flip, p1, p_single, n_cand = np.zeros((4, Q), int)  # chosen place of every row, candidates
ORACLE = np.zeros(Q, bool)
P_ONE = {c: np.zeros(Q, int) for c in ONE_W}  # place chosen by z(stage 1) + z(one W)


''' + cut(_EVAL, 'def evaluate', '    # hybrid: one W') + r'''    # one W at the image centre against every image of every place that is a candidate of some query
    gi = np.flatnonzero(cand.any(0)[g_lab])
    Tq, Tg = run2(tokens, XQC[rows], 64), run2(tokens, XG[gi], 64)
    S_W = {}
    for c, (K, diff) in ONE_W.items():
        S = np.full((n, len(g_lab)), -np.inf, np.float32)
        S[:, gi] = one_w(Tq, Tg, K, diff).cpu().numpy()
        S_W[c] = S.reshape(n, -1, NG).max(2)
        torch.cuda.empty_cache()

''' + cut(_EVAL, '    CI = np.argsort', '    p_single[rows], p_hybrid[rows]') + r'''    p_single[rows] = top(zc(S_W['4x8, raw']))
    for c in ONE_W:
        P_ONE[c][rows] = top(zc(S1) + zc(S_W[c]))
    ok = lambda p: 100 * (p[rows] == q_lab[rows]).mean()
    print(f'fold {k}: {n} queries, R@1 stage 1 {ok(p1):.2f}, stage 1 + one W: '
          + ', '.join(f'[{c}] {ok(P_ONE[c]):.2f}' for c in ONE_W) + f'; {time.time() - t:.0f} s', flush=True)


for k in range(len(RUNS)):
    evaluate(k)
p_hybrid = P_ONE['4x8, raw']
AGREE = {r: 100 * (OLD[f'{r}: place'].to_numpy() == p).mean() for r, p in (
    ('stage 1: ViT-B D4 + DBA', p1), ('hybrid: stage 1 + one W, fixed (densev4)', p_hybrid))}
print('same place as in the voting run (% of queries):', {r: round(v, 2) for r, v in AGREE.items()})
assert min(AGREE.values()) >= 99, 'the voting run is not reproduced: its rows cannot be paired with these'
'''),
('markdown', r'''
## 4. Kết quả
- `by_campus`: R@1 từng campus, mọi dòng đều cộng điểm tầng 1 (trừ `stage 1`). Các dòng `votes` lấy từ lần chạy trước.
- `tests`: `better / worse` đếm campus, `sign p` là kiểm định dấu hai phía. McNemar gộp mọi truy vấn chỉ để tham khảo.
- `gain_split`: R@1 trung bình không trọng số trên campus của bốn tổ hợp {một $W$, phiếu} $\times$ {token thô, token vi sai}, và mức tăng khi đổi từng thứ.
'''),
('code', HELPERS + r'''
STAGE1, HYBRID = [r for r in ANCHORS if r.startswith(('stage 1', 'hybrid'))]
ONE_ROW = {c: f'stage 1 + one W {c}' for c in ONE_W if c != '4x8, raw'}  # 4x8, raw is the hybrid
VOTE_ROWS = [f'stage 1 + {c}' for c in ('votes', 'votes, mutual', 'votes, diff', 'votes, diff, mutual')]
ROWS = {STAGE1: ANCHORS[STAGE1], HYBRID: ANCHORS[HYBRID],
        **{r: place_err(P_ONE[c], pos[P_ONE[c]]) for c, r in ONE_ROW.items()},
        **{r: (OLD[f'{r}: place'].to_numpy(), OLD[f'{r}: err (m)'].to_numpy()) for r in VOTE_ROWS}}
''' + cut(_RES, 'q_camp = camp[q_lab]', 'BYC = ') + r'''BYC = pd.concat([pd.DataFrame({'fold': pd.Series(FOLD).groupby(camp).first(), 'places': size, 'oracle': by_camp(ORACLE)}), R1],
                axis=1).rename_axis('campus')
BYC.to_csv(f'{OUT}/by_campus.csv')
display(BYC.round(2).T)


''' + cut(_RES, 'def campus_test', 'TESTS = ') + r'''CHOSEN, NEED = VOTE_ROWS[-1], 8  # the vote configuration chosen in the previous run; better on at least 8 of the 9 campuses
CONTROLS = [ONE_ROW['4x8, diff'], ONE_ROW['4x16, diff']]
TESTS = pd.DataFrame({f'{a} vs {b}': campus_test(a, b) for a, b in (
    *((CHOSEN, c) for c in CONTROLS),  # primary: both must pass
    *((c, HYBRID) for c in CONTROLS),  # secondary: do differential tokens help one W too
    *((VOTE_ROWS[2], c) for c in CONTROLS),  # same token, no mutual filter
    (ONE_ROW['4x16, raw'], HYBRID), (CHOSEN, HYBRID))}).T
TESTS.to_csv(f'{OUT}/tests.csv')
display(TESTS.round(4))

M = R1.mean()  # unweighted mean over campuses
SPLIT = pd.DataFrame({t: {'one W': M[o], 'votes': M[v], 'gain from voting': M[v] - M[o]} for t, o, v in (
    ('raw tokens', HYBRID, VOTE_ROWS[0]), ('differential tokens, one W 4x8', CONTROLS[0], VOTE_ROWS[2]),
    ('differential tokens, one W 4x16', CONTROLS[1], VOTE_ROWS[2]))}).T
SPLIT['gain from the token, one W'] = SPLIT['one W'] - SPLIT['one W'].iloc[0]
SPLIT['gain from the token, votes'] = SPLIT['votes'] - SPLIT['votes'].iloc[0]
SPLIT.to_csv(f'{OUT}/gain_split.csv')
display(SPLIT.round(2))

SUM = pd.DataFrame({r: metrics(*v, REFS) for r, v in ROWS.items()}).T
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(4))

pd.DataFrame({'query': [os.path.relpath(p, ROOT) for p in q_paths], 'campus': q_camp, 'fold': FOLD[q_lab], 'height': q_h,
              'true place': q_lab, 'candidates': n_cand, 'oracle': ORACLE,
              **{f'{r}: place': v[0] for r, v in ROWS.items()}, **{f'{r}: err (m)': v[1] for r, v in ROWS.items()}}
             ).to_csv(f'{OUT}/per_query.csv', index=False)

# the pre-written reading (table at the top)
n, up = len(R1), [int(TESTS.loc[f'{CHOSEN} vs {c}', 'better']) for c in CONTROLS]
for c, u in zip(CONTROLS, up):
    t = TESTS.loc[f'{CHOSEN} vs {c}']
    print(f'PRIMARY: [{CHOSEN}] vs [{c}]: better on {u}, worse on {t["worse"]:.0f} of {n} campuses, sign p = {t["sign p"]:.4f}, '
          f'mean diff {t["mean diff"]:+.2f} points')
print('->', 'with the same token, voting still beats one W on these campuses; confirm it on other data' if min(up) >= NEED else
      'do not claim that voting beats one W for R@1: the gain over the hybrid is not separated from the token')
up = [int(TESTS.loc[f'{c} vs {HYBRID}', 'better']) for c in CONTROLS]
print(f'SECONDARY: one W with differential tokens beats the hybrid on {up[0]} (4x8) and {up[1]} (4x16) of {n} campuses')
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 5. Giới hạn
- Cấu hình phiếu được chọn trên chính 9 campus này, một $W$ thì không, nên phép so hơi thiên về bỏ phiếu. Kết quả dương vẫn phải xác nhận trên dữ liệu khác.
- Một $W$ được so với ảnh vệ tinh ở cả ba tỉ lệ và hai năm, lấy điểm cao nhất, đúng như hybrid cũ. Phiếu chỉ dùng ô vệ tinh đúng độ cao bay, trung bình hai năm. Phép so này giữ nguyên hai phương pháp và chỉ đổi token.
- Chín campus thuộc một bộ dữ liệu; các campus trong một phần dùng chung một mô hình, mỗi mô hình một seed.
'''),
]


# ------------------------------------------------------------------ differential tokens once on the test set, frozen
DIFFTEST = [
('markdown', r'''
# Token vi sai trên tập test, chấm một lần với cấu hình cố định (Kaggle GPU T4 ×2)

**Câu hỏi.** Trên 9 campus của tập train (22/12/2026), thay token bằng token vi sai làm R@1 tăng ở cả 9 campus, dù dùng một $W$ tại tâm ảnh ($88{,}27 \to 90{,}99$) hay bỏ phiếu ($92{,}36$). Token này được chọn trên chính 9 campus đó. Nó còn giúp ở nơi chưa từng dùng để chọn nó không? Bốn khu vực test là nơi như vậy: token vi sai chưa từng được đo ở đây.

**Hai cấu hình, cố định trước, không tham số nào được chỉnh trong notebook này:**

| Ký hiệu | Cấu hình | Điểm của ứng viên |
|---|---|---|
| **A** | một $W$ tại tâm ảnh, $4\times8$, token vi sai có xoay theo hướng | $z(s_1)+z(s_W)$ |
| **B** | phiếu vi sai + hai chiều, `K_CAM` $=1{,}0$ | $z(s_1)+z(\text{phiếu})$ |

A chỉ khác hybrid ở token. Lấy lưới $4\times8$ vì nó giống hybrid; $4\times16$ không được chạy ở đây.

**Mốc:** hybrid (tầng 1 + một $W$ token thô), $94{,}17\%$ trong các lần chạy trước. Tầng 1, `vote` và `vote + dense` của $W^+$ gốc được tính lại để kiểm tra: phải ra $90{,}26$, $95{,}24$ và $95{,}50$. Lệch quá $0{,}2$ điểm thì notebook **dừng trước khi tính A và B**.

**Kiểm định chính, viết trước khi chạy.** Tập test chỉ có 4 khu vực nên không đếm theo khu vực được: 4/4 cũng chỉ cho $p=0{,}125$. Các truy vấn gần nhau lại không độc lập, nên McNemar trên từng truy vấn quá lạc quan. Vì vậy đơn vị là **ô đất $100\times100$ m** (tối đa khoảng 25 vị trí, 75 truy vấn mỗi ô): cộng số truy vấn được trừ số truy vấn mất trong mỗi ô, rồi đổi dấu ngẫu nhiên từng ô 100 000 lần. Có hai phép so chính nên mỗi phép cần $p<0{,}025$ và hiệu dương.

| A so với hybrid | B so với hybrid | Được nói gì |
|---|---|---|
| đạt | đạt | Token vi sai được xác nhận trên 4 khu vực test, có hay không có bỏ phiếu. |
| đạt | không | Token vi sai được xác nhận với một $W$. Không dùng B. |
| không | đạt | Chỉ xác nhận cả gói B. Không được nói token vi sai tự nó giúp. |
| không | không | Không xác nhận được. Ghi kết quả âm; giữ cấu hình cũ. |

**B so với A** chỉ để mô tả. Dù kết quả thế nào cũng không đổi kết luận từ 9 campus rằng bỏ phiếu chưa hơn một $W$ một cách ổn định.

**Khoảng còn lại hẹp:** oracle của tầng 1 là $97{,}21\%$, nên trên hybrid chỉ còn khoảng 3 điểm. Kiểm định cũng không nhạy với mức tăng nhỏ: trên dữ liệu mô phỏng (giả định mỗi ô đất dao động chung $\pm3$ điểm), nó báo nhầm $2{,}7\%$ khi không có khác biệt thật (McNemar: $17\%$), và chỉ phát hiện mức tăng thật 1 / 1,5 / 2 điểm trong $26\%$ / $54\%$ / $85\%$ số lần. Vì vậy không đạt **không** chứng tỏ token vi sai vô ích.

**Chỉ chạy một lần.** Kết quả nào cũng được báo cáo. Không sửa cấu hình rồi chạy lại trên tập test.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`. Input, **bắt buộc cả hai**:
- dataset `netvoych1k/denseuav`;
- model `mutilationnqk/vitb-global` (`net_119.pth` và `opts.yaml`). Chỉ gắn đúng một checkpoint: đừng gắn output của `wplus_campus_denseuav`.

*Save & Run All*. Không huấn luyện. Ước tính 20–35 phút, chưa đo.

**Output** trong `/kaggle/working/diff_test/`: `tests.csv`, `by_area.csv`, `summary.csv`, `per_query.csv`.
'''),
('code', SETUP.replace('@OUT@', 'diff_test')),
('markdown', r'''
## 1. $W^+$ gốc, phiếu vi sai, một $W$ vi sai và tự kiểm
Ba ô chép nguyên từ `wplus_denseuav.ipynb`, `wplus_variants_denseuav.ipynb` và `onew_diff_denseuav.ipynb`. Tự kiểm chạy trên thế giới tổng hợp, không cần dữ liệu.
'''),
('code', WPLUS_CORE),
('code', _VCORE),
('code', cut(pick(ONEW, 'def one_w')[1], 'CENTRE = ')),
('markdown', DATA_MD),
('code', DATA),
('markdown', STAGE1_MD),
('code', sub(STAGE1, 'del Tg\n', '')),  # the one W with differential tokens still needs the tile tokens
('markdown', r'''
## 4. Kiểm tra mốc: $W^+$ gốc phải ra số cũ
`localize_one` với `K_CAM` $=1{,}0$. Sai mốc thì dừng ở đây, chưa tính gì về token vi sai.
'''),
('code', r'''
K_CAM = 1.0  # frozen: the label-free pick of wplus_denseuav.ipynb
QK = {h: query_kernels(R_TOK * SAT_SIDE[h] / (K_CAM * h)) for h in HEIGHTS}
POS = torch.from_numpy(pos).float().to(DEV)
FAKE = 'DENSEUAV_ROOT' in os.environ  # dry run on fake data: no reference numbers


def query_args(i):
    """(candidate places, arguments of localize_one and vote_configs) of query i."""
    pl, h = np.flatnonzero(cand[i]), int(q_h[i])
    maps = TM[row_of[pl * len(HEIGHTS) + q_hi[i]]].to(DEV)
    return pl, (Tq[i].to(DEV), maps, POS[torch.from_numpy(pl).to(DEV)], K_CAM * h / G, SAT_SIDE[h] / G, *QK[h])


OLD_W = {'vote': np.zeros((Q, 2)), 'vote_dense': np.zeros((Q, 2))}
t = time.time()
for i in range(Q):
    r = localize_one(*query_args(i)[1])
    for f in OLD_W:
        OLD_W[f][i] = r[f].cpu().numpy()
print(f'original W+: {time.time() - t:.0f} s')
''' + HELPERS + r'''
STAGE1, HYBRID = [r for r in ANCHORS if r.startswith(('stage 1', 'hybrid'))]
VOTE, VOTE_DENSE = 'F1 W+: vote', 'F1 W+: vote + dense'
ROWS = {STAGE1: ANCHORS[STAGE1], HYBRID: ANCHORS[HYBRID], VOTE: place_err(nearest(OLD_W['vote']), OLD_W['vote']),
        VOTE_DENSE: place_err(nearest(OLD_W['vote_dense']), OLD_W['vote_dense'])}
KNOWN = {STAGE1: 90.26, HYBRID: 94.17, VOTE: 95.24, VOTE_DENSE: 95.50}  # R@1 of the finished runs
for r, v in KNOWN.items():
    now = 100 * (ROWS[r][0] == q_lab).mean()
    print(f'{r}: R@1 {now:.2f} (earlier runs {v})')
    assert FAKE or abs(now - v) <= 0.2, 'an old row is not reproduced: check the inputs; nothing new was computed'
'''),
('markdown', r'''
## 5. Hai cấu hình cố định
'''),
('code', r'''
t = time.time()
S_ONE = {}
for c in ('4x8, raw', '4x8, diff'):
    S = np.full((Q, len(g_lab)), -np.inf, np.float32)
    S[:, gi] = one_w(Tq, Tg, *ONE_W[c]).cpu().numpy()
    S_ONE[c] = S.reshape(Q, -1, NG).max(2)
    torch.cuda.empty_cache()
del Tg, S
same = 100 * (top(Z1 + zc(S_ONE['4x8, raw'])) == p_hybrid).mean()
print(f'raw tokens in one_w give the place of the hybrid on {same:.2f} % of queries')
assert same >= 99.5, 'one_w is not the W of the hybrid'
p_a = top(Z1 + zc(S_ONE['4x8, diff']))

CONFIGS = {'votes, diff, mutual': CONFIGS['votes, diff, mutual']}  # the other vote configurations are not run on the test set
S_V = np.full((Q, len(names)), -np.inf, np.float32)
X_V = np.zeros((Q, len(names), 3), np.float32)  # position and heading of every candidate
for i in range(Q):
    pl, args = query_args(i)
    s, X, ang = place_votes(*vote_configs(*args)['votes, diff, mutual'], POS, torch.from_numpy(pl).to(DEV))
    S_V[i, pl], X_V[i, pl] = s.cpu().numpy(), torch.cat([X, ang[:, None]], 1).cpu().numpy()
p_b = top(Z1 + zc(S_V))
x_b = X_V[np.arange(Q), p_b]
A, B = 'A: stage 1 + one W 4x8, diff', 'B: stage 1 + votes, diff, mutual'
ROWS.update({A: place_err(p_a, pos[p_a]), B: place_err(p_b, x_b[:, :2])})
print(f'A and B: {time.time() - t:.0f} s')
'''),
('markdown', r'''
## 6. Kết quả
- `tests`: `block p` là kiểm định đổi dấu theo ô đất 100 m, `CI` là khoảng tin cậy 95 % của hiệu R@1 (điểm) khi lấy mẫu lại các ô đất. McNemar trên từng truy vấn chỉ để tham khảo. Hai dòng đầu là kết quả chính.
- `by_area`: R@1 ở 4 khu vực test.
- Các dòng chọn ô (tầng 1, hybrid, A) có sai số 0 m khi đúng ô, vì truy vấn được chụp tại đúng GPS của ô. Đừng so cột `err <= 5 m` của chúng với các dòng có toạ độ liên tục.
'''),
('code', r'''
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

BLOCK_M, N_DRAW, ALPHA = 100.0, 100_000, 0.025  # fixed in advance; ALPHA = 0.05 / two primary comparisons
BLOCK = np.unique(np.floor(pos[q_lab] / BLOCK_M), axis=0, return_inverse=True)[1].ravel()


def block_test(new, ref, seed=0):
    """R@1 of row new against row ref: sign-flip test and bootstrap interval over ground blocks, exact McNemar for reference."""
    a, b = ROWS[new][0] == q_lab, ROWS[ref][0] == q_lab
    net, n = np.bincount(BLOCK, a.astype(float) - b), np.bincount(BLOCK)
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], (N_DRAW, len(net))) @ net
    w = rng.multinomial(len(net), np.full(len(net), 1 / len(net)), N_DRAW)
    lo, hi = np.percentile(100 * (w @ net) / (w @ n), [2.5, 97.5])
    lost, gained, p = mcnemar(a, b)
    return {'diff': 100 * net.sum() / Q, 'CI low': lo, 'CI high': hi, 'block p': (1 + (abs(flips) >= abs(net.sum()) - 1e-9).sum()) / (N_DRAW + 1),
            'blocks better': int((net > 0).sum()), 'blocks worse': int((net < 0).sum()), 'blocks': len(net),
            'lost': lost, 'gained': gained, 'McNemar p': p}


TESTS = pd.DataFrame({f'{a} vs {b}': block_test(a, b) for a, b in (
    (A, HYBRID), (B, HYBRID),  # primary
    (B, A), (A, VOTE_DENSE), (B, VOTE_DENSE), (A, STAGE1), (B, STAGE1))}).T  # description
TESTS.to_csv(f'{OUT}/tests.csv')
display(TESTS.round(5))

pairs = cKDTree(xy).query_pairs(200.0, output_type='ndarray')  # areas as in the report: places linked within 200 m
area = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy),) * 2), directed=False)[1][q_lab]
BYA = pd.DataFrame({'queries': pd.Series(area).value_counts(sort=False),
                    'oracle': 100 * pd.Series(cand[np.arange(Q), q_lab]).groupby(area).mean(),
                    **{r: 100 * pd.Series(v[0] == q_lab).groupby(area).mean() for r, v in ROWS.items()}}).rename_axis('area')
BYA.to_csv(f'{OUT}/by_area.csv')
display(BYA.round(2).T)

SUM = pd.DataFrame({r: metrics(*v, REFS) for r, v in ROWS.items()}).T
SUM.to_csv(f'{OUT}/summary.csv')
display(SUM.round(4))

pd.DataFrame({'query': [os.path.relpath(p, ROOT) for p in q_paths], 'height': q_h, 'area': area, 'block': BLOCK, 'true place': q_lab,
              'true east (m)': pos[q_lab, 0], 'true south (m)': pos[q_lab, 1], 'candidates': cand.sum(1), 'oracle': cand[np.arange(Q), q_lab],
              f'{B}: east (m)': x_b[:, 0], f'{B}: south (m)': x_b[:, 1], f'{B}: psi (deg)': np.degrees(x_b[:, 2]),
              **{f'{r}: place': v[0] for r, v in ROWS.items()}, **{f'{r}: err (m)': v[1] for r, v in ROWS.items()}}
             ).to_csv(f'{OUT}/per_query.csv', index=False)

# the pre-written reading (table at the top)
PASS = {}
for k, r in (('A', A), ('B', B)):
    w = TESTS.loc[f'{r} vs {HYBRID}']
    PASS[k] = bool(w['diff'] > 0 and w['block p'] < ALPHA)
    print(f'PRIMARY {r} vs the hybrid: {w["diff"]:+.2f} points (95% CI {w["CI low"]:+.2f} to {w["CI high"]:+.2f}), '
          f'block p = {w["block p"]:.5f} -> {"passed" if PASS[k] else "not passed"}')
print('->', {(True, True): 'differential tokens are confirmed on the 4 test areas, with and without voting',
             (True, False): 'differential tokens are confirmed with one W; do not use B',
             (False, True): 'only the whole of B is confirmed; do not say that the token alone helps',
             (False, False): 'not confirmed: report the negative result and keep the old configuration'}[PASS['A'], PASS['B']])
print(sorted(os.listdir(OUT)))
'''),
('markdown', r'''
## 7. Giới hạn
- Kết quả này chỉ xác nhận hoặc không xác nhận **token vi sai**. Hybrid và $W^+$ gốc được phát triển trên chính tập test này, nên R@1 tuyệt đối của mọi dòng vẫn có thể lạc quan.
- Bốn khu vực test thuộc cùng bộ dữ liệu với 9 campus. Đây chưa phải bằng chứng cho dữ liệu khác.
- Ô đất cạnh nhau trong cùng khu vực vẫn có thể phụ thuộc nhau, nên `block p` vẫn hơi lạc quan, ít hơn McNemar. Một checkpoint, một seed.
'''),
]


# ------------------------------------------------------------------ mirrored photos as decoys for the W+ vote (UAV-VisLoc)
MIRROR_CORE = r'''
Q_FDR = 0.10    # target share of wrong answers among the accepted ones (fixed in advance)
WRONG_M = 100   # metres: an answer farther than this from the truth is at a wrong place (fixed in advance)


@torch.no_grad()
def vote_copies(copies, maps, ppos, sp_q, sp_g, kq, lq):
    """The W+ vote (as localize_one) of every token set in copies (the photo, its mirror image) on the same map tiles:
    [(position (2,), n1, n2)], n1 and n2 = supports of the two best clusters."""
    dr = describe(maps, KR).flatten(0, 1)
    P = (ppos[:, None] + (LR - G / 2) * sp_g).flatten(0, 1)
    out = []
    for tq in copies:
        sim, s = rot_match(describe(tq[None], kq)[0], dr)
        h = vote_pose((lq - G / 2) * sp_q, P, 1 - sim, s, rho=VOTE_RHO * sp_g)
        out.append((h[0][0], h[0][2], h[1][2] if len(h) > 1 else 0.0))
    return out


def mirror_gate(x, d, q=Q_FDR):
    """Target-decoy competition: x (n,) scores of the photos, d (n,) of their mirror images. A photo wins if x > d. The
    threshold is the smallest t with (1 + mirror wins with d >= t) / (photo wins with x >= t) <= q. No label is read.
    Returns (accepted mask, t); t = inf if no threshold reaches q."""
    win, z = x > d, np.maximum(x, d)
    best = np.inf
    for t in np.unique(z):  # ascending: the first t that meets q is the smallest
        if 1 + (~win & (z >= t)).sum() <= q * (win & (z >= t)).sum():
            best = t
            break
    return win & (x >= best), best


def fixed_tau(x, wrong, q=Q_FDR):
    """Smallest threshold on x whose accepted frames hold at most a share q of wrong ones: needs labels."""
    o = np.argsort(-x, kind='stable')
    k = np.flatnonzero(np.cumsum(wrong[o]) <= q * np.arange(1, len(o) + 1))
    return x[o][k[-1]] if len(k) else np.inf


def selfcheck_mirror(n=100):
    """Photos of the map (right) and photos of another world (no right answer exists), each against its mirror image."""
    ppos, maps, view, sp_g = synthetic_world()
    other = synthetic_world(1)[2]
    sp_q = 80 / G
    kq, lq = query_kernels(R_TOK * sp_g / sp_q)
    x, d, wrong = [], [], []
    for k, (i, psi, cand) in enumerate(synthetic_queries(ppos, 3 * n)):
        t = (view if k < n else other)(ppos[i], psi, sp_q)
        pair = (t, t.view(G, G, -1).flip(1).flatten(0, 1))  # a flipped image = flipped token columns in this world
        (C, a, _), (_, b, _) = vote_copies(pair, maps[cand], ppos[cand], sp_q, sp_g, kq, lq)
        if k == 0:
            r = localize_one(t, maps[cand], ppos[cand], sp_q, sp_g, kq, lq)
            assert torch.equal(r['vote'], C) and r['support'] == a, 'vote_copies must equal the vote of localize_one'
        x.append(a), d.append(b), wrong.append(k >= n or float((C - ppos[i]).norm()) > 10)
    x, d, wrong = map(np.array, (x, d, wrong))
    fair = (x > d)[n:].mean()
    acc, t = mirror_gate(x[:2 * n], d[:2 * n])
    fdp, kept = wrong[:2 * n][acc].mean(), (acc & ~wrong[:2 * n]).sum() / (~wrong[:2 * n]).sum()
    print(f'selfcheck_mirror: right photos beat their mirror image {100 * (x > d)[:n].mean():.0f} %, photos without a right '
          f'answer {100 * fair:.0f} % (fair = 50); half wrong, q {Q_FDR}: threshold {t:.1f}, wrong among accepted '
          f'{100 * fdp:.1f} %, right ones kept {100 * kept:.0f} %')
    assert (x > d)[:n].mean() >= 0.95 and abs(fair - 0.5) <= 0.12, fair  # 0.12 = 3.4 standard errors at 200 photos
    assert kept >= 0.8 and fdp <= 2 * Q_FDR, (kept, fdp)
    assert mirror_gate(np.zeros(5), np.ones(5)) [1] == np.inf  # nothing wins: nothing is accepted


selfcheck_mirror()
'''

MIRROR_REPAIR = r'''
# flight 06: photos first..last sit at the row k further down the csv (telemetry out of step with the photos)
SHIFTED = {'06': (99, 184, 6)}
TELEMETRY = ['lat', 'lon', 'height', 'Omega', 'Kappa', 'Phi1', 'Phi2']


def repair(d, fl):
    """d with the telemetry of the photos numbered first..last taken from the row numbered k more; adds `shifted`."""
    d = d.copy()
    num = d.filename.str.extract(r'_(\d+)\.')[0].astype(int)
    d['shifted'] = False
    if fl in SHIFTED:
        a, b, k = SHIFTED[fl]
        src = d.set_index(num)[TELEMETRY]
        m = num.between(a, b) & (num + k).isin(num)
        d.loc[m, TELEMETRY] = src.loc[num[m] + k].to_numpy()
        d.loc[m, 'shifted'] = True
    return d


'''

MIRROR_LOOP = r'''
K_CAMS = tuple(np.round(np.geomspace(0.45, 1.2, 8), 2))  # ground short side / AGL: chosen per flight without labels
N_CAL = 60                                                # frames per flight that choose K_CAM
FAR_V = 3.0                                               # wrong disc: centred at least this many views V from the truth


@functools.lru_cache(maxsize=None)
def qk(r):
    """Drone kernels and centres for a disc of r drone tokens (callers round r to 0.05)."""
    return query_kernels(r)


def vote_all(T2, agl, agl_med, tiles, centres, radius, K):
    """vote_copies of the photo and its mirror image for every search disc centre: rows (e, s, n1, n2) x 2, NaN position and
    zero support where the disc holds no tile. T2 = (photo tokens, mirror tokens), tiles = (positions, tokens, tree)."""
    side, (cpos, TM, tree) = K * agl_med, tiles
    out = np.tile([np.nan, np.nan, 0.0, 0.0], (len(centres), 2, 1))
    for i, c0 in enumerate(centres):
        c = np.array(tree.query_ball_point(c0, radius), dtype=np.int64) if np.isfinite(c0).all() else []
        if len(c) == 0:
            continue
        ratio = agl_med / agl[i]
        kq, lq = qk(round(R_TOK * ratio / 0.05) * 0.05)  # disc radius rounded to 0.05 tokens (<= 2.5 %) to reuse kernels
        r = vote_copies([t[i].to(DEV) for t in T2], TM[torch.from_numpy(c)].to(DEV),
                        torch.from_numpy(cpos[c]).float().to(DEV), side / ratio / G, side / G, kq, lq)
        out[i] = [[*C.tolist(), n1, n2] for C, n1, n2 in r]
    return out


ROWS, CAL, t0 = [], [], time.time()
for fl in FLIGHTS:
    d, geo = flight(fl)
    M = load_map(fl, geo)
    cx, cy = to_px(geo, d.e.to_numpy(), d.s.to_numpy())
    r = d.agl / d.agl.median()
    q = d[(cx >= 0) & (cy >= 0) & (cx < M.shape[1]) & (cy < M.shape[0]) & (r >= AGL_BAND[0]) & (r <= AGL_BAND[1])]
    q = q.reset_index(drop=True)
    X = load_all(q.path, load)
    T2 = run2(tokens, X, 64), run2(tokens, X.flip(-1), 64)  # the photo and its left-right mirror image
    pri, truth, agl, agl_med = q[['pe', 'ps']].to_numpy(), q[['e', 's']].to_numpy(), q.agl.to_numpy(), float(q.agl.median())
    radius = SEARCH * geo.view
    tiles_of = lambda c, K: (lambda p, t: (p, t, cKDTree(p)))(*tile_set(M, geo, c, radius, K * agl_med))
    cal = np.unique(np.linspace(0, len(q) - 1, N_CAL).round().astype(int))
    for K in K_CAMS:
        v = vote_all([t[torch.from_numpy(cal)] for t in T2], agl[cal], agl_med, tiles_of(pri[cal], K), pri[cal], radius, K)
        # the larger support of the two copies: exchanging them changes nothing, so the choice cannot favour the photo
        CAL.append(dict(flight=fl, K_CAM=K, support=v[:, :, 2].max(1).mean(), photo=v[:, 0, 2].mean(), mirror=v[:, 1, 2].mean()))
    sup = pd.DataFrame(CAL).query('flight == @fl').set_index('K_CAM').support
    K = float(sup.idxmax())
    tiles = tiles_of(pri, K)
    # wrong disc: the prior of a random other frame of the flight, too far for the true place to be in it
    rng, far = np.random.default_rng(100 + int(fl)), np.full_like(pri, np.nan)
    for i in range(len(q)):
        j = np.flatnonzero(np.hypot(*(pri - truth[i]).T) >= FAR_V * geo.view)
        if len(j):
            far[i] = pri[rng.choice(j)]
    A, B = (vote_all(T2, agl, agl_med, tiles, c, radius, K) for c in (pri, far))
    err = lambda v: np.nan_to_num(np.hypot(*(v[:, 0, :2] - truth).T), nan=np.inf)
    f = pd.DataFrame({'flight': fl, 'frame': q.filename, 'shifted': q.shifted, 'K_CAM': K, 'agl': agl,
                      'e': truth[:, 0], 's': truth[:, 1], 'pe': pri[:, 0], 'ps': pri[:, 1], 'has_far': np.isfinite(far[:, 0]),
                      'err prior': DRIFT * geo.view, 'err vote': err(A), 'err far': err(B)})
    for name, v in (('', A), (' far', B)):
        for c, copy_ in enumerate(('photo', 'mirror')):
            f[[f'{k} {copy_}{name}' for k in ('e', 's', 'n1', 'n2')]] = v[:, c]
    ROWS.append(f)
    pd.concat(ROWS).to_csv(f'{OUT}/per_frame.csv', index=False)  # after every flight, in case the session stops
    print(f'{fl}: {len(q)}/{len(d)} frames, K_CAM {K}, vote <= 25 m {100 * (f["err vote"] <= 25).mean():.1f} %, wrong '
          f'(> {WRONG_M} m) {100 * (f["err vote"] > WRONG_M).mean():.1f} %, no far disc {int((~f.has_far).sum())}, '
          f'{time.time() - t0:.0f} s', flush=True)
    del M, X, T2, tiles
CAL = pd.DataFrame(CAL)
CAL.to_csv(f'{OUT}/by_k_cam.csv', index=False)
'''

MIRROR_RESULTS = r'''
import matplotlib.pyplot as plt

R = pd.concat(ROWS, ignore_index=True)
if R['shifted'].any():  # the repaired labels of flight 06 are used only if the photos confirm them
    hit = R.loc[R['shifted'], 'err vote'].le(50).mean()
    print(f'flight 06, {int(R["shifted"].sum())} photos on the repaired positions: vote within 25 m '
          f'{100 * R.loc[R["shifted"], "err vote"].le(25).mean():.1f} %, within 50 m {100 * hit:.1f} % (published positions, '
          f'run of 11/12/2026, vote + dense: 0 % and 8.1 %) ->', 'repaired positions kept' if hit >= 0.5 else 'photos dropped')
    if hit < 0.5:
        R = R[~R['shifted']].reset_index(drop=True)
assert (R.loc[R.has_far, 'err far'] > WRONG_M).all(), 'an answer in a wrong disc lies near the truth: raise FAR_V'
FL, FLS = R.flight.to_numpy(), sorted(R.flight.unique())
coin = np.random.default_rng(7).random(len(R)) < 0.5
use_far = coin & R.has_far.to_numpy()
pickc = lambda a, b: np.where(use_far, R[b], R[a]).astype(float)
COND = {'normal: true place in the disc': [R[c].to_numpy(float) for c in ('n1 photo', 'n1 mirror', 'err vote')],
        'stress: half the discs are wrong': [pickc('n1 photo', 'n1 photo far'), pickc('n1 mirror', 'n1 mirror far'),
                                             pickc('err vote', 'err far')]}
x0, w0 = COND['normal: true place in the disc'][0], R['err vote'].to_numpy() > WRONG_M
TAU = {fl: fixed_tau(x0[FL != fl], w0[FL != fl]) for fl in FLS}  # labels of the other flights, normal discs


def rules(x, d, q=Q_FDR):
    """Accepted frames of every rule; the mirror rule runs inside each flight and reads no label."""
    m = np.zeros(len(x), bool)
    for fl in FLS:
        m[FL == fl] = mirror_gate(x[FL == fl], d[FL == fl], q)[0]
    return {'mirror': m, 'fixed threshold (labels of other flights)': x >= np.array([TAU[f] for f in FL]),
            'accept all': np.ones(len(x), bool)}


CONTROL = []
for cond, (x, d, e) in COND.items():
    for rule, acc in rules(x, d).items():
        for fl in FLS:
            a, right = acc[FL == fl], e[FL == fl] <= WRONG_M
            CONTROL.append({'condition': cond, 'rule': rule, 'flight': fl, 'accepted %': 100 * a.mean(),
                            'wrong among accepted %': 100 * (a & ~right).sum() / max(a.sum(), 1),
                            'right ones kept %': 100 * (a & right).sum() / max(right.sum(), 1)})
CONTROL = pd.DataFrame(CONTROL)
CONTROL.to_csv(f'{OUT}/control.csv', index=False)
W = CONTROL.pivot_table(index=['condition', 'rule'], columns='flight', values='wrong among accepted %')
print('wrong among accepted (%), by flight:')
display(W.round(1))
SUM = CONTROL.groupby(['condition', 'rule'])[['accepted %', 'wrong among accepted %', 'right ones kept %']].mean()
SUM[f'flights above {100 * Q_FDR:.0f} %'] = (W > 100 * Q_FDR).sum(1)
SUM.to_csv(f'{OUT}/summary.csv')
print('means over flights:')
display(SUM.round(2))


def fairness(x, d, m):
    """Share (%) of the frames in m whose photo beats its mirror image, by flight (ties count half), its mean over
    flights and the two-sided sign test against 50 %."""
    s = pd.Series(np.where(x == d, 0.5, x > d)[m]).groupby(FL[m]).mean() * 100
    up, down = int((s > 50).sum()), int((s < 50).sum())
    return {'frames': int(m.sum()), 'mean over flights %': s.mean(), 'flights above 50 %': up, 'flights below 50 %': down,
            'sign p': binomtest(up, up + down).pvalue if up + down else 1.0, **s.round(1).to_dict()}


far, xf, df = R.has_far.to_numpy(), R['n1 photo far'].to_numpy(), R['n1 mirror far'].to_numpy()
zf = np.maximum(xf, df)
top = far & (zf >= pd.Series(np.where(far, zf, np.nan)).groupby(FL).transform(lambda s: s.quantile(0.75)).to_numpy())
xn, dn, en = COND['normal: true place in the disc']
FAIR = pd.DataFrame.from_dict({'wrong disc, every frame': fairness(xf, df, far),
                               'wrong disc, top quarter by the larger support': fairness(xf, df, top),
                               f'true disc, answers > {WRONG_M} m off': fairness(xn, dn, en > WRONG_M),
                               f'true disc, answers <= {WRONG_M} m (should be near 100)': fairness(xn, dn, en <= WRONG_M)},
                              orient='index')
FAIR.to_csv(f'{OUT}/fairness.csv')
print('photo beats its mirror image:')
display(FAIR.round(3))

SWEEP = []
for cond, (x, d, e) in COND.items():
    for qq in (0.01, 0.05, 0.10, 0.20):
        a = rules(x, d, qq)['mirror']
        b = pd.DataFrame({'fl': FL, 'a': a, 'w': a & (e > WRONG_M), 'r': a & (e <= WRONG_M), 'n': e <= WRONG_M}).groupby('fl').sum()
        SWEEP.append({'condition': cond, 'q %': 100 * qq, 'accepted %': 100 * a.mean(),
                      'wrong among accepted %, mean over flights': 100 * (b.w / b.a.clip(lower=1)).mean(),
                      'right ones kept %, mean over flights': 100 * (b.r / b.n.clip(lower=1)).mean()})
SWEEP = pd.DataFrame(SWEEP)
SWEEP.to_csv(f'{OUT}/sweep.csv', index=False)
display(SWEEP.round(2))

ep = R['err prior'].to_numpy()  # not accepted: keep the prior
ERRS = {}
for k, a in {**rules(xn, dn), 'keep the prior': np.zeros(len(R), bool)}.items():
    e = np.where(a, en, ep)
    ERRS[k] = {'accepted %': 100 * a.mean(), '<= 25 m %': 100 * (e <= 25).mean(), 'mean err (m)': e.mean(),
               'median err (m)': np.median(e), 'p90 err (m)': np.quantile(e, 0.9), '> 200 m %': 100 * (e > 200).mean()}
ERRS = pd.DataFrame.from_dict(ERRS, orient='index')
ERRS.to_csv(f'{OUT}/errors.csv')
display(ERRS.round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))  # the share of wrong answers estimated without labels against the true one
for a, (cond, (x, d, e)) in zip(ax, COND.items()):
    for fl in FLS:
        m = FL == fl
        win, z = (x > d)[m], np.maximum(x, d)[m]
        pts = [((1 + (~win & (z >= t)).sum()) / n, (win & (z >= t) & (e[m] > WRONG_M)).sum() / n)
               for t in np.quantile(z, np.linspace(0, 0.98, 40)) for n in [(win & (z >= t)).sum()] if n >= 10]
        if pts:
            a.plot(*(100 * np.array(sorted(pts))).T, lw=1, label=fl)
    a.plot([0, 60], [0, 60], 'k:')
    a.set(title=cond, xlabel='estimated from the mirror images (%)', ylabel='true share of wrong answers (%)')
ax[0].legend(fontsize=7, title='flight')
fig.tight_layout()
fig.savefig(f'{OUT}/estimated_vs_true.png', dpi=90)
plt.show()

lim = 100 * Q_FDR
n_c, s_c = COND
fdp = lambda c, r: SUM.loc[(c, r), 'wrong among accepted %']
FIX = 'fixed threshold (labels of other flights)'
held = {c: fdp(c, 'mirror') <= lim for c in COND}
kept = SUM.loc[(n_c, 'mirror'), 'right ones kept %']
lower = int((W.loc[(s_c, 'mirror')] < W.loc[(s_c, FIX)]).sum())
higher = int((W.loc[(s_c, 'mirror')] > W.loc[(s_c, FIX)]).sum())
p2 = binomtest(lower, lower + higher).pvalue if lower + higher else 1.0
fair_bad = max(FAIR['mean over flights %'].iloc[:2]) > 50 and FAIR.loc[FAIR['mean over flights %'].iloc[:2].idxmax(), 'sign p'] < 0.05
need = fdp(s_c, FIX) > lim and held[s_c] and lower > higher and p2 < 0.05
print(f'PRIMARY 1 (error control, q {lim:.0f} %): ' + '; '.join(f'{c}: {fdp(c, "mirror"):.2f} % -> {"held" if h else "NOT held"}'
                                                                 for c, h in held.items()))
print(f'usefulness: right answers kept {kept:.1f} % (needs 50)')
print(f'PRIMARY 2 (is the mirror needed? stress): fixed threshold {fdp(s_c, FIX):.2f} % wrong, mirror {fdp(s_c, "mirror"):.2f} %, '
      f'mirror lower on {lower} / higher on {higher} flights, sign p {p2:.4f} -> {"yes" if need else "not shown"}')
print('decoys unfair (photo wins more than half at wrong places):', bool(fair_bad))
print('READING:', 'A' if all(held.values()) and kept >= 50 else 'B' if all(held.values()) else 'C' if fair_bad else 'D')
print(sorted(os.listdir(OUT)))
'''

MIRROR = [
('markdown', r'''
# Ảnh lật gương làm cổng tin cậy cho $W^+$ trên UAV-VisLoc (Kaggle GPU T4 ×2)

**Câu hỏi.** Khi nào nên tin vị trí mà $W^+$ báo, nếu không có nhãn? Cổng $n_1$ của lần chạy 11/12/2026 cần nhãn của các chuyến khác để chọn ngưỡng. Notebook này thử một cổng không đọc nhãn nào.

**Ý tưởng.** Lật ảnh UAV trái-phải thì được một cảnh không có thật trên bản đồ, nên mọi vị trí tìm được cho ảnh lật đều sai. Cho ảnh thật và ảnh lật cùng bỏ phiếu trên cùng một đĩa tìm kiếm:
- $x_i$ = số phiếu $n_1$ của ảnh thật, $d_i$ = số phiếu $n_1$ của ảnh lật. Ảnh thật thắng nếu $x_i>d_i$.
- Ngưỡng là $t$ nhỏ nhất sao cho $\dfrac{1+\#\{\text{ảnh lật thắng},\,d_i\ge t\}}{\#\{\text{ảnh thật thắng},\,x_i\ge t\}}\le q$. Nhận các ảnh thắng có $x_i\ge t$.

Nếu ở chỗ sai ảnh thật không thắng ảnh lật quá một nửa số lần, và các ảnh độc lập, thì tỉ lệ sai kỳ vọng trong các ảnh được nhận không quá $q$.

**Nguồn.** Quy tắc cạnh tranh với mồi nhử có từ nhận dạng protein (target-decoy, Elias và Gygi 2007) và bộ lọc knockoff (Barber và Candès 2015). Ở đây mồi nhử là ảnh lật gương của chính ảnh UAV. $W^+$ sai khoảng một phần tư số ảnh, nên kiểm được cổng có loại câu sai hay không, và ảnh lật có cần thiết so với một ngưỡng cố định hay không.

**Dữ liệu và phương pháp** như `gate_dino_visloc.ipynb`: 10 chuyến, mọi ảnh, token DINOv2-B/14, vị trí thô lệch $0{,}2V$, đĩa tìm bán kính $V$, không biết hướng bay. Ba điểm khác:
- Câu trả lời là **vote** (không có bước kiểm chứng dày), vì $n_1$ chính là số phiếu của câu trả lời đó.
- `K_CAM` chọn theo số phiếu **lớn hơn** trong hai bản. Đổi chỗ ảnh thật và ảnh lật thì lựa chọn không đổi, nên nó không thiên vị ảnh thật.
- Chuyến 06, ảnh 99 đến 184: bảng toạ độ công bố lệch 6 dòng so với ảnh (lần chạy 11/12 của đồ án có 0/86 ảnh trong 25 m ở đúng đoạn này, còn trước và sau là 68,5 % và 73,8 %). Notebook dùng toạ độ đã sửa **chỉ khi** ít nhất một nửa số ảnh đó rơi trong 50 m; nếu không thì bỏ 86 ảnh.

**Hai điều kiện thử**
- *Bình thường:* đĩa tìm chứa vị trí thật.
- *Khó:* với một nửa số ảnh (chọn ngẫu nhiên, seed cố định), đĩa tìm đặt ở chỗ khác của cùng chuyến, cách vị trí thật ít nhất $3V$. Ở đó mọi câu trả lời đều sai. Đây là lúc vị trí thô đã trôi quá xa.

**Chốt trước khi chạy.** *Sai* = lệch quá 100 m. $q=10\,\%$. Cổng chạy riêng trong từng chuyến.
- **Kết quả chính 1, kiểm soát lỗi:** tỉ lệ sai trong các ảnh được nhận, trung bình qua các chuyến, không quá 10 % ở **cả hai** điều kiện.
- **Hữu ích:** ở điều kiện bình thường giữ được ít nhất 50 % số câu trả lời đúng (trung bình qua các chuyến).
- **Kết quả chính 2, ảnh lật có cần không:** so với một ngưỡng $n_1$ cố định, chọn bằng nhãn của 9 chuyến kia để sai không quá 10 %. Ảnh lật là cần nếu ở điều kiện khó ngưỡng cố định vượt 10 %, ảnh lật thì không, và ảnh lật có tỉ lệ sai thấp hơn trên đa số chuyến với sign test $p<0{,}05$.
- **Mồi nhử có công bằng không** (phụ): ở đĩa sai, ảnh thật thắng ảnh lật bao nhiêu phần trăm; tính trên mọi ảnh và trên một phần tư có số phiếu cao nhất, vì cổng làm việc ở phần đó.

| Kết quả | Cách đọc |
|---|---|
| A: kiểm soát được, giữ ít nhất 50 % | Dùng được làm cổng không cần nhãn cho $W^+$ |
| B: kiểm soát được, giữ dưới 50 % | An toàn nhưng bỏ quá nhiều câu đúng; giữ cổng $n_1$ |
| C: không kiểm soát được, mồi nhử thiên vị ảnh thật | Ảnh lật không giống chỗ sai đối với token DINOv2; bỏ ý này cho $W^+$ |
| D: không kiểm soát được, mồi nhử công bằng | Lỗi đến từ chỗ khác (ảnh kề nhau phụ thuộc nhau); không kết luận, không chỉnh $q$ rồi chạy lại |

**Đã biết trước khi viết** (từ `per_frame.csv` của lần chạy 11/12, câu trả lời vote, bỏ 86 ảnh trên): 44,5 % số ảnh trong 25 m, 25,3 % sai quá 100 m; ngưỡng $n_1$ cố định nhắm 10 % cho trung bình 10,9 % nhưng 15 đến 23 % ở các chuyến 01, 02, 08, 10. Chưa có con số nào về ảnh lật.

**Mô phỏng tiêu chí** (số phiếu lấy lại từ lần chạy đó, số phiếu của ảnh lật là giả định, 150 lần mỗi trường hợp): nếu mồi nhử công bằng thì trung bình vượt 10 % ở 0 % số lần (bình thường) và 7 đến 17 % số lần (khó, tuỳ mức phụ thuộc giữa ảnh kề nhau), và cổng giữ khoảng 81 % và 72 % số câu đúng. Nếu ảnh thật thắng 60 % số lần ở chỗ sai thì điều kiện khó phát hiện được khoảng 9 trên 10 lần. Vì vậy một lần vượt nhẹ khi mồi nhử vẫn công bằng rơi vào dòng D, không phải bằng chứng chống lại ý tưởng.

**Settings:** Accelerator `GPU T4 x2`, Internet `On`. Input: dataset `hailong1610/uav-visloc-dataset`. *Save & Run All*. Không train. Thời gian: ước khoảng 1,5 đến 2 giờ, ngoại suy từ lần chạy cổng DINOv2 (3,6 giờ) và tốc độ đo trên RTX 4060; chưa đo trên T4.

**Output** `/kaggle/working/mirror_visloc/`: `per_frame.csv`, `control.csv`, `summary.csv`, `fairness.csv`, `sweep.csv`, `errors.csv`, `by_k_cam.csv`, `nuances.csv`, `estimated_vs_true.png`.
'''),
('code', SETUP.replace('@OUT@', 'mirror_visloc')),
('markdown', r'''
## 1. $W^+$, phép cạnh tranh với ảnh lật, tự kiểm

Ô đầu chép nguyên từ `wplus_denseuav.ipynb`. Ô thứ hai:
- `vote_copies`: bước vote của $W^+$ cho ảnh thật và ảnh lật trên cùng các ô vệ tinh; tự kiểm đòi kết quả bằng đúng `localize_one`.
- `mirror_gate`: quy tắc ở đầu notebook, không nhận nhãn làm tham số.
- `fixed_tau`: ngưỡng cố định, cần nhãn.

**Tự kiểm** trên thế giới tổng hợp: ảnh chụp đúng bản đồ phải thắng ảnh lật ít nhất 95 %; ảnh chụp một thế giới khác (không có đáp án đúng) phải thắng khoảng một nửa; trộn hai loại bằng nhau thì cổng giữ ít nhất 80 % câu đúng.
'''),
('code', WPLUS_CORE),
('code', MIRROR_CORE),
pick(VISLOC, '## 2. Dữ liệu'),
('code', sub(sub(pick(VISLOC, 'def flight(fl)')[1], 'def flight(fl):', MIRROR_REPAIR.strip('\n') + '\n\n\ndef flight(fl):'),
             "    d.columns = d.columns.str.strip()\n", "    d.columns = d.columns.str.strip()\n    d = repair(d, fl)\n")),
pick(VISLOC, 'elevation-tiles-prod'),
pick(VISLOC, 'NU = []'),
pick(VISLOC_GATE_DINO, '## 3. DINOv2'),
('code', DINO_ONLY),
('markdown', r'''
## 4. Bỏ phiếu cho ảnh thật và ảnh lật, ở đĩa đúng và ở đĩa sai

Mỗi chuyến: token của mọi ảnh và của ảnh lật (lật điểm ảnh rồi mới qua mạng), chọn `K_CAM` trên 60 ảnh, rồi bốn lượt vote cho mỗi ảnh (hai bản × hai đĩa). Đĩa sai lấy vị trí thô của một ảnh khác trong cùng chuyến, nên địa hình cùng loại và dùng lại đúng các ô vệ tinh đã có. Độ cao của ảnh giữ nguyên.
'''),
('code', MIRROR_LOOP),
('markdown', r'''
## 5. Kết quả

- `summary`: trung bình qua các chuyến cho ba quy tắc ở hai điều kiện. `wrong among accepted %` là tỉ lệ sai trong các ảnh được nhận.
- `fairness`: tỉ lệ ảnh thật thắng ảnh lật; ở chỗ sai cần không quá 50 %.
- `sweep`: đổi $q$, chỉ để tham khảo.
- `errors`: sai số cuối cùng khi ảnh không được nhận thì giữ vị trí thô.
- Hình: tỉ lệ sai ước lượng từ ảnh lật so với tỉ lệ sai thật; đường nằm dưới đường chéo là an toàn.

Ba dòng cuối in kết luận theo đúng bảng đọc ở đầu notebook.
'''),
('code', MIRROR_RESULTS),
('markdown', r'''
## 6. Giới hạn

- 10 chuyến này đã được dùng để phát triển $W^+$ với DINOv2. Cổng ảnh lật chưa từng chạy trên chúng, nhưng đây vẫn không phải tập dữ liệu mới.
- Ảnh kề nhau chồng lên nhau. Quy tắc giả định các ảnh độc lập, nên tỉ lệ sai của từng chuyến có thể dao động quanh $q$ nhiều hơn lý thuyết; vì vậy kết luận dựa trên trung bình qua 10 chuyến.
- Cổng cần mọi ảnh của chuyến mới chốt được ngưỡng, nên đây là xử lý sau chuyến bay, chưa phải trong lúc bay.
- Cảnh đối xứng gương làm $n_1$ của ảnh lật tăng: cổng bỏ thêm câu đúng chứ không nhận thêm câu sai. Cảnh lặp lại mà không đối xứng (dãy nhà giống nhau) thì ngược lại; phép thử ở đĩa sai nhắm vào trường hợp đó.
- Điều kiện khó là mô phỏng: tỉ lệ đĩa sai 50 % do notebook đặt ra.
'''),
]


def write(cells, name):
    nb = {'cells': [{'cell_type': t, 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True),
                     **({'outputs': [], 'execution_count': None} if t == 'code' else {})} for t, s in cells],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python', 'version': '3.11'},
                       'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': True, 'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    path = os.path.join(OUT_DIR, name)
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', path, len(cells), 'cells')


write(WPLUS, 'wplus_denseuav.ipynb')
write(PAPER, 'f1_paper_denseuav.ipynb')
write(MASK, 'mask_wplus_denseuav.ipynb')
write(VISLOC, 'wplus_visloc.ipynb')
write(VISLOC_KNOWN, 'wplus_visloc_known.ipynb')
write(VISLOC_GATE, 'gate_visloc.ipynb')
write(VISLOC_DINO, 'dino_visloc.ipynb')
write(VISLOC_GATE_DINO, 'gate_dino_visloc.ipynb')
write(HSD, 'hsd_denseuav.ipynb')
write(TANG1, 'tang1_val_denseuav.ipynb')
write(CAMPUS, 'wplus_campus_denseuav.ipynb')
write(VARIANTS, 'wplus_variants_denseuav.ipynb')
write(ONEW, 'onew_diff_denseuav.ipynb')
write(DIFFTEST, 'diff_test_denseuav.ipynb')
write(MIRROR, 'mirror_visloc.ipynb')
