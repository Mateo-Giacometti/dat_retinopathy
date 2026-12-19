"""Figura: MA de DDR que el sistema R1+E2 no ve nunca (prob < ~1e-7 en toda la lesion), CV de 5.

Elige al azar (semilla 0) fotos de DDR con al menos una MA nunca vista, predice cada una con los
modelos de SU particion (fotos no vistas, mismo regimen que val_froc: final.pt, TTA) (GPU si hay), y
muestra un recorte de una MA nunca vista y, de referencia, uno de una MA vista a 8 FP/foto.
Control: n y det al umbral mas bajo recalculados coinciden con val_froc.npz. Sin test.

Uso: python scripts/fig_ma_no_vistas.py --n 8 --out docs/registro/figs/ma_no_vistas.png
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.data.seg_v2 import LESIONS, load_items, read_image, read_mask  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402
from src.seg_metrics import bin_of, predict  # noqa: E402

MA = LESIONS.index('MA')
DEV = "cuda" if torch.cuda.is_available() else "cpu"
R = 40  # medio lado del recorte, en pixeles de la foto


def load_model(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    c = ck['config']['model']
    m = Segmenter(encoder=c['encoder'], decoder=c['decoder'], n_classes=5, fpn_channels=c['fpn_channels'],
                  dat_img_size=c.get('dat_img_size', 256))
    m.load_state_dict(ck['model'])
    return m.to(DEV).eval(), ck["config"]["data"].get("fov_size")


def crop(a, cy, cx):
    a = np.pad(a, ((R, R), (R, R)) + ((0, 0),) * (a.ndim - 2))
    return a[cy:cy + 2 * R, cx:cx + 2 * R]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--bin8', type=int, default=328, help='umbral (bin) de 8 FP/foto, de diag_ma_cv5.json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    cand = []
    for k in range(5):
        cj = json.load(open(ROOT / f'checkpoints/seg_v2_mix_cv{k}/combinacion.json'))
        z = np.load(ROOT / f'checkpoints/seg_v2_mix_cv{k}/val_froc.npz')
        for i, nm in enumerate(z['names']):
            if nm.startswith('ddr/') and z['n'][i, MA] > z['det'][i, MA, 0]:
                cand.append((k, nm, int(z['n'][i, MA]), int(z['det'][i, MA, 0]), cj))
    rng = np.random.default_rng(0)
    pick = sorted((cand[j] for j in rng.choice(len(cand), a.n, replace=False)), key=lambda c: c[0])
    print(f'{len(cand)} fotos de DDR con MA nunca vistas; muestro {a.n}', flush=True)
    rows, M, kk = [], None, None
    for k, nm, n0, d0, cj in pick:
        if k != kk:
            M, kk = [load_model(ROOT / 'checkpoints' / r / cj['peso']) for r in cj['corridas']], k
        it = [x for x in load_items(cj['csv'], ('ddr',)) if f"ddr/{x['image']}" == nm][0]
        img, g = read_image(it), read_mask(it)
        with torch.no_grad():
            p = sum(predict(m, img, patch=512, stride=256, tta=True, size=s) for m, s in M) / len(M)
        pm = p[1 + MA].float().cpu().numpy()
        b = bin_of(p[1 + MA]).cpu().numpy()
        m = ((g >> MA) & 1).astype('uint8')
        ng, lab = cv2.connectedComponents(m, connectivity=8)
        top = np.zeros(ng, 'int64')
        np.maximum.at(top, lab[m > 0], b[m > 0])
        top = top[1:]
        assert len(top) == n0 and (top >= 4).sum() == d0, (nm, len(top), n0, (top >= 4).sum(), d0)
        miss, seen = np.flatnonzero(top < 4), np.flatnonzero(top >= a.bin8)
        sel = [('nunca vista', rng.choice(miss))] + ([('vista a 8 FP', rng.choice(seen))] if len(seen) else [])
        for tag, c in sel:
            ys, xs = np.nonzero(lab == c + 1)
            cy, cx = int(ys.mean()), int(xs.mean())
            rows.append((nm, tag, len(ys), crop(img, cy, cx), crop(m * (lab == c + 1), cy, cx),
                         crop(m, cy, cx), crop(pm, cy, cx)))
        print(f'{nm}: {n0} MA, {n0 - d0} nunca vistas', flush=True)
    fig, ax = plt.subplots(len(rows), 4, figsize=(9, 2.3 * len(rows)))
    for r, (nm, tag, area, im, me, mall, pr) in enumerate(rows):
        gch = cv2.createCLAHE(2.0, (4, 4)).apply(np.ascontiguousarray(im[..., 1]))
        ax[r, 0].imshow(im)
        ax[r, 1].imshow(gch, cmap='gray')
        ax[r, 2].imshow(gch, cmap='gray')
        ax[r, 2].contour(mall, [0.5], colors='yellow', linewidths=0.6)
        ax[r, 2].contour(me, [0.5], colors='red', linewidths=1.0)
        ax[r, 3].imshow(pr, vmin=0, vmax=1, cmap='magma')
        ax[r, 0].set_ylabel(f'{nm.split("/")[1]}\n{tag}\n{area} px', fontsize=7)
        for j in range(4):
            ax[r, j].set_xticks([])
            ax[r, j].set_yticks([])
    for j, t in enumerate(('RGB', 'verde + CLAHE', 'rojo: esta MA; amarillo: otras MA', 'prob. MA del sistema')):
        ax[0, j].set_title(t, fontsize=8)
    fig.suptitle('MA de DDR nunca vistas por el sistema R1+E2 (CV de 5, fotos no vistas)', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print('ok', a.out)


if __name__ == '__main__':
    main()
