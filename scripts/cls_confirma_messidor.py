"""Confirmacion unica de K3 en Messidor-2 (docs/BITACORA_CLASIFICACION.md, seccion 4).

K0 y K3 se ajustan en toda EyePACS val y se aplican sin tocar nada. No se sobrescribe:
si el informe ya existe, termina sin volver a evaluar.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cls_compare import comparar, otro_ojo  # noqa: E402
from scripts.cls_fusion_cv import K, multinomial, qwk  # noqa: E402

OUT = Path('docs/registro/cls_messidor2_K3.json')
if OUT.exists():
    raise SystemExit(f'{OUT} ya existe: la consulta era una sola')
st = lambda x: os.path.splitext(str(x).strip())[0]  # noqa: E731
v = pd.read_csv('data/splits/eyepacs_val.csv')
zv = np.load('checkpoints/cls_fusion/logits_tta_eyepacs_val.npz')
assert (zv['image'] == v.image.values.astype(str)).all()
pac, otro = otro_ojo(v.image.values.astype(str))
zm = np.load('checkpoints/cls_fusion/logits_tta_messidor2.npz')
par = pd.read_csv('data/messidor/messidor-2.csv', sep=';')
par.columns = [c.strip() for c in par.columns]
idx = {st(n): i for i, n in enumerate(zm['image'])}
om, gm = np.full(len(idx), -1), np.full(len(idx), -1)
for g, (a, b) in enumerate(zip(par.left, par.right)):
    i, j = idx[st(a)], idx[st(b)]
    om[i], om[j], gm[i], gm[j] = j, i, g, g
assert (om >= 0).all()
lab = pd.read_csv('data/messidor/labels.csv')
lab = {st(n): int(l) for n, l in zip(lab.image, lab.level)}
con = np.array([st(n) in lab for n in zm['image']])
y = np.array([lab[st(n)] for n in zm['image'][con]])


def probs(tta, ojos):
    Lv, Lm = (z['logits'].astype(float) for z in (zv, zm))
    Lv, Lm = (x.mean(1) if tta else x[:, 0] for x in (Lv, Lm))
    if ojos:
        Lv, Lm = np.c_[Lv, Lv[otro]], np.c_[Lm, Lm[om]]
    s = StandardScaler().fit(Lv)
    return multinomial().fit(s.transform(Lv), v.level.values).predict_proba(s.transform(Lm))[con]


P = {'K0': probs(0, 0), 'K0_espejos': probs(1, 0), 'K3': probs(0, 1), 'K3_espejos': probs(1, 1)}
rep = {'primaria_K3_espejos_menos_K0_espejos': comparar(y, P['K0_espejos'], P['K3_espejos'], gm[con]),
       'secundaria_K3_espejos_menos_K0': comparar(y, P['K0'], P['K3_espejos'], gm[con]),
       'secundaria_K0_espejos_menos_K0': comparar(y, P['K0'], P['K0_espejos'], gm[con])}
hot = lambda p: np.eye(K)[p.argmax(1)]  # noqa: E731
arg = {k: p.argmax(1) for k, p in P.items()}
arg['modelo_sin_ajuste'] = zm['logits'][con][:, 0].argmax(1)
rep['clase_mas_probable'] = {k: {'QWK': round(qwk(y, h), 4), 'sens': [round((h[y == g] == g).mean(), 4) for g in range(K)]}
                             for k, h in arg.items()}
OUT.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
np.savez_compressed('checkpoints/cls_fusion/messidor2_probs.npz', y=y, par=gm[con], **P)
