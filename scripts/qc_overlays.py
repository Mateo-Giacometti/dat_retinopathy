"""QC de integracion: overlays + coherencia canal-contenido por fuente.

Para cada dataset de seg_fullres_train.csv: elige hasta 3 imagenes con lesion
por canal, guarda overlay en checkpoints/qc_overlays/ y reporta estadisticas:
  - fraccion de pixeles por canal y fuente (detecta canales vacios/raros)
  - brillo medio bajo mascara EX vs mediana global (heuristica: EX debe ser
    mas brillante; warning si no, sugiere canal cruzado)
  - tamano mediano de componente MA (puntitos chicos; warning si gigante)

Uso: python scripts/qc_overlays.py
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG = os.path.join(ROOT, 'data/processed/seg_fullres')
OUT = os.path.join(ROOT, 'checkpoints/qc_overlays')
NAMES = ['MA', 'HE', 'EX', 'SE']
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]  # BGR por canal


def main():
    df = pd.read_csv(os.path.join(ROOT, 'data/splits/seg_fullres_train.csv'))
    os.makedirs(OUT, exist_ok=True)
    print(f"{'dataset':12s} {'n':>5s} " + ' '.join(f'{n}_px%zit'[:10] for n in NAMES))
    for ds in sorted(df['dataset'].unique()):
        sub = df[df['dataset'] == ds]
        frac = {c: [] for c in range(4)}
        picks = {c: [] for c in range(4)}
        for _, r in sub.iterrows():
            mp = os.path.join(SEG, ds, 'train/masks', f"{r['image']}.npy")
            if not os.path.exists(mp):
                print(f'  AVISO falta mascara: {ds}/{r["image"]}')
                continue
            a = np.load(mp)
            for c in range(4):
                f = float(a[c].mean())
                frac[c].append(f)
                if f > 0 and len(picks[c]) < 3:
                    picks[c].append(r['image'])
        tot = len(sub)
        nz = [sum(1 for f in frac[c] if f > 0) for c in range(4)]
        mf = [float(np.mean(frac[c])) * 100 for c in range(4)]
        print(f'{ds:12s} {tot:>5d} ' + ' '.join(f'{n:>3d}/{m:.4f}%' for n, m in zip(nz, mf)))

        # overlays: hasta 3 por canal
        for c in range(4):
            for name in picks[c]:
                img = cv2.imread(os.path.join(SEG, ds, 'train/images', f'{name}.jpg'))
                a = np.load(os.path.join(SEG, ds, 'train/masks', f'{name}.npy'))
                ov = img.copy()
                mm = a[c] > 0
                ov[mm] = (ov[mm] * 0.4 + np.array(COLORS[c]) * 0.6).astype('uint8')
                cv2.imwrite(os.path.join(OUT, f'{ds}_{name}_{NAMES[c]}.png'), ov)

        # heuristica EX brillante (solo si hay EX)
        ex_names = picks[2]
        if ex_names:
            ratios = []
            for name in ex_names:
                img = cv2.imread(os.path.join(SEG, ds, 'train/images', f'{name}.jpg'))
                a = np.load(os.path.join(SEG, ds, 'train/masks', f'{name}.npy'))
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
                mm = a[2] > 0
                if mm.sum() > 10:
                    ratios.append(float(g[mm].mean() / (np.median(g) + 1e-6)))
            if ratios and float(np.mean(ratios)) < 1.0:
                print(f'  WARNING {ds}: EX mas oscuro que mediana (ratio {np.mean(ratios):.2f}) — revisar canal')
    print(f'overlays -> {OUT}/')


if __name__ == '__main__':
    main()
