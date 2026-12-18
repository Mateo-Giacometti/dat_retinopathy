"""Diagnostico exploratorio de K2 (despues de ver resultados): cuanto informan las lesiones solas."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cls_fusion_cv import LES, K, cv_probs, decide, multinomial, qwk  # noqa: E402

v = pd.read_csv('data/splits/eyepacs_val.csv')
f = pd.read_csv('checkpoints/cls_fusion/lesiones_eyepacs_val.csv').set_index('image').loc[v.image]
y, pac = v.level.values, v.image.str.rsplit('_', n=1).str[0].values
P = np.load('checkpoints/cls_fusion/fase1_probs.npz')
h = decide(P['K0'])
pm = np.clip(f[[f'{k}_pmax' for k in LES]].values, 1e-6, 1 - 1e-6)
F = np.c_[np.log1p(f[[f'{k}_n' for k in LES]].values),
          np.log10(f[[f'{k}_px' for k in LES]].values / f[['retina_px']].values + 1e-7),
          np.log(pm / (1 - pm))]
p = cv_probs(multinomial, F, y, pac)
n = f[[f'{k}_n' for k in LES]].values
hay = n.sum(1) > 0
auc = lambda q: {f'AUC>={c}': round(roc_auc_score(y >= c, q[:, c:].sum(1)), 4) for c in range(1, K)}  # noqa: E731
rep = {'solo_lesiones': {'QWK': round(qwk(y, decide(p)), 4), **auc(p)}, 'K0': auc(P['K0']),
       'fraccion_con_alguna_deteccion': {
           'por_grado': {g: round(hay[y == g].mean(), 4) for g in range(K)},
           'grado2_predicho_0': round(hay[(y == 2) & (h == 0)].mean(), 4),
           'grado2_predicho_2': round(hay[(y == 2) & (h == 2)].mean(), 4),
           'grado0_predicho_0': round(hay[(y == 0) & (h == 0)].mean(), 4)},
       'fraccion_con_MA': {g: round((n[y == g, 0] > 0).mean(), 4) for g in range(K)}}
Path('docs/registro/cls_fase1_diagnostico.json').write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
