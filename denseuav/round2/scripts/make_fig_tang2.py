# Vẽ fig10_tang2.png (R@1 của tầng 2 theo λ) và tách fig9_masks.png, từ output đã chạy của baseline09 (baseline09onkag.ipynb).
import base64, html, json, os, re
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
GREY, GREEN, BLUE, ORANGE, PURPLE = '#8c8c8c', '#2e7d4f', '#2f6eb5', '#d9822b', '#7b4ea3'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 11})
cell = lambda i: json.load(open(f'{OUT}/../baseline09onkag.ipynb', encoding='utf-8'))['cells'][i]['outputs']


def tables(outputs):
    """Every HTML table of a cell's outputs as {row label: {column: float}}."""
    res = []
    for o in outputs:
        h = ''.join(o.get('data', {}).get('text/html', ''))
        if not h:
            continue
        rows = [[html.unescape(re.sub('<.*?>', '', c)).strip() for c in re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r, re.S)]
                for r in re.findall(r'<tr[^>]*>(.*?)</tr>', h, re.S)]
        head = rows[0][1:]
        res.append({r[0]: dict(zip(head, map(float, r[1:]))) for r in rows[1:] if r and r[0]})
    return res


open(f'{OUT}/fig9_masks.png', 'wb').write(base64.b64decode(cell(10)[0]['data']['image/png']))
sem, patch, _ = tables(cell(16))
lams = [c for c in patch['4 x 8 shift'] if c.startswith('lambda')]
x = range(len(lams))
series = [('patch 4×8, best shift', '4×8 shift', BLUE, 'o', patch['4 x 8 shift']),
          ('patch 4×8, cung cố định', '4×8 cố định', ORANGE, 's', patch['4 x 8']),
          ('patch 4×1 (chỉ vòng)', '4×1', GREEN, '^', patch['4 x 1']),
          ('ngữ nghĩa 4×64, mềm, f≡1', 'ngữ nghĩa', PURPLE, 'D', sem['4 64 uniform soft shift'])]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.axhline(90.26, color=GREY, lw=1, ls='--')
ax.text(len(lams) - 1, 90.1, 'tầng 1: 90.26', color='#555', fontsize=9, ha='right', va='top')
for name, short, c, m, row in series:
    y = [row[l] for l in lams]
    ax.plot(x, y, color=c, marker=m, ms=5, lw=2, label=f'{name} (2-fold {row["2-fold"]:.2f})')
    ax.text(len(lams) - 0.85, y[-1], short, color='#333', fontsize=8.5, va='center')
ax.set_xticks(list(x), [l.split()[1] for l in lams])
ax.set_xlim(-0.3, len(lams) + 1.4)
ax.set_xlabel('λ trong $z(s_1)+\\lambda\\,z(s_2)$')
ax.set_ylabel('R@1 (%), λ chọn trên test')
ax.grid(axis='y', color='#e6e6e6', lw=0.8)
ax.legend(loc='lower left', fontsize=9, frameon=False)
fig.tight_layout()
fig.savefig(f'{OUT}/fig10_tang2.png', dpi=200)
