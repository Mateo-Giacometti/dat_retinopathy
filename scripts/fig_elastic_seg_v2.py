"""Figura de control de la deformacion elastica (EL): parches reales de train, antes y despues.

Uso: python scripts/fig_elastic_seg_v2.py --out docs/registro/figs/elastica_control.png
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.seg_v2 import LESIONS, MEAN, STD, PatchDatasetV2, elastic_deform, load_items  # noqa: E402

COL = [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 0, 1)]  # MA, HE, EX, SE

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=4)
a = ap.parse_args()
d = yaml.safe_load(open(ROOT / 'configs/seg_v2_el.yaml'))['data']
items = load_items('configs/splits/seg_v2_train.csv', ('ddr', 'idrid'))[::40][:a.n]
kw = dict(lesion_prob=1.0, seed=7, fov_size=d['fov_size'])
base = PatchDatasetV2(items, d['patch_size'], 1, **kw)


def show(ax, im, y, title):
    ax.imshow(im)
    for c in range(4):
        m = (y == c + 1).astype('uint8')
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for q in cs:
            ax.plot(*np.vstack([q[:, 0], q[:1, 0]]).T, color=COL[c], lw=0.8)
    ax.set_title(title, fontsize=8)
    ax.axis('off')


fig, ax = plt.subplots(a.n, 2, figsize=(6, 3 * a.n))
rng = np.random.default_rng(0)
for i in range(a.n):  # el mismo parche, sin y con la deformacion de EL
    x, y = base[i]
    im = np.clip(x.numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1).astype('float32')
    y = y.numpy().astype('uint8')
    di, dy = elastic_deform(im, y, rng, d['elastic']['grid'], d['elastic']['std'])
    show(ax[i, 0], im, y, f"{items[i]['image']}: original")
    show(ax[i, 1], di, dy, f"con deformacion (grilla {d['elastic']['grid']}, desvio {d['elastic']['std']:g} px)")
fig.suptitle('Contornos: ' + ', '.join(f'{l} {c}' for l, c in zip(LESIONS, ('amarillo', 'verde', 'cian', 'magenta'))), fontsize=8)
fig.tight_layout()
fig.savefig(a.out, dpi=110)
print('guardado', a.out)
