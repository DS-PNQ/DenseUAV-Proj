# Builds wplus_denseuav.ipynb (Feature 1 W+ on DenseUAV), f1_paper_denseuav.ipynb (Feature 1 as in the paper), both on
# ViT-B patch tokens, mask_wplus_denseuav.ipynb (Feature 1 and W+ on building masks of the Inria network, as on
# AIRS / Inria) and wplus_visloc.ipynb (Feature 1 and W+ on the real UAV flights of UAV-VisLoc, ViT-B tokens), its
# known-heading variant wplus_visloc_known.ipynb and gate_visloc.ipynb (a label-free gate: W+ or the prior position) from
# shared cells. Usage: build_notebooks.py [out_dir]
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
    # ponytail: one tile per pose, the view's rim past that tile is dropped; mosaic all candidate tiles if that matters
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
        kq, lq = qk(round(R_TOK * ratio / 0.05) * 0.05)  # ponytail: disc radius rounded to 0.05 tokens (<= 2.5 %) to reuse kernels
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
               m=len(lq))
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
        kq, lq = qk(round(R_TOK * ratio / 0.05) * 0.05)  # ponytail: disc radius rounded to 0.05 tokens (<= 2.5 %) to reuse kernels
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
