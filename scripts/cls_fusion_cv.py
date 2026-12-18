"""Fase 1 de clasificacion: K0 (control), K1 ordinal, K2 lesiones, K3 ambos ojos.

Validacion cruzada por paciente en EyePACS val sobre los logits guardados, sin
reentrenar la red. Diseno y criterio en docs/BITACORA_CLASIFICACION.md.

Uso: python scripts/cls_fusion_cv.py --lesiones checkpoints/cls_fusion/lesiones_eyepacs_val.csv \
         --out docs/registro/cls_fase1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

LES = ['MA', 'HE', 'EX', 'SE']
K = 5


class Ordinal:
    """Logit acumulado con pendientes comunes: P(y > k) = s(x.w - b_k). L2 sobre w, C = 1."""

    @staticmethod
    def _probs(th, X):
        b = np.cumsum(np.r_[th[0], np.exp(th[1:K - 1])])
        g = expit((X @ th[K - 1:])[:, None] - b)
        g = np.c_[np.ones(len(X)), g, np.zeros(len(X))]
        return g[:, :-1] - g[:, 1:]

    def fit(self, X, y):
        pr = np.clip([(y > k).mean() for k in range(K - 1)], 1e-6, 1 - 1e-6)
        b = -np.log(pr / (1 - pr))
        th0 = np.r_[b[0], np.log(np.diff(b)), np.zeros(X.shape[1])]

        def nll(th):
            p = self._probs(th, X)[np.arange(len(y)), y]
            return -np.log(np.clip(p, 1e-12, 1)).sum() + 0.5 * (th[K - 1:] ** 2).sum()
        r = minimize(nll, th0, method='L-BFGS-B', options={'maxiter': 2000, 'maxfun': 200000})
        assert r.success, r.message
        self.th = r.x
        return self

    def predict_proba(self, X):
        return self._probs(self.th, X)


def multinomial():
    return LogisticRegression(C=1.0, max_iter=5000)


def decide(p):
    """Grado que minimiza el costo cuadratico esperado."""
    g = np.arange(K)
    return (p @ (g[:, None] - g) ** 2).argmin(1)


def qwk(y, h, w=None):
    C = np.bincount(y * K + h, weights=w, minlength=K * K).reshape(K, K)
    W = (np.arange(K)[:, None] - np.arange(K)) ** 2
    return 1 - (C * W).sum() / ((C.sum(1)[:, None] * C.sum(0)) * W).sum() * C.sum()


def cv_probs(make, X, y, pac):
    P = np.zeros((len(y), K))
    for seed in range(5):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, pac):
            s = StandardScaler().fit(X[tr])
            P[te] += make().fit(s.transform(X[tr]), y[tr]).predict_proba(s.transform(X[te])) / 5
    return P


def stats(y, p, w):
    """QWK, AUC por corte, sensibilidad por grado y Brier, con pesos por foto."""
    h = decide(p)
    k = w > 0
    auc = [roc_auc_score(y[k] >= c, p[k, c:].sum(1), sample_weight=w[k]) for c in range(1, K)]
    sens = [(w * ((y == g) & (h == g))).sum() / (w * (y == g)).sum() for g in range(K)]
    brier = (w * ((p - np.eye(K)[y]) ** 2).sum(1)).sum() / w.sum()
    n20 = (w * ((y == 2) & (h == 0))).sum() / (w * (y == 2)).sum()
    return np.array([qwk(y, h, w), *auc, *sens, n20, brier])


NAMES = ['QWK', *(f'AUC>={c}' for c in range(1, K)), *(f'sens_{g}' for g in range(K)),
         'grado2_predicho_0', 'Brier']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lesiones', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--B', type=int, default=2000)
    a = ap.parse_args()
    v = pd.read_csv('data/splits/eyepacs_val.csv')
    z = np.load('data/logits/eyepacs_val.npz')
    L, y = z['logits'].astype(float), z['labels']
    assert (v.level.values == y).all()
    pac, ojo = v.image.str.rsplit('_', n=1).str[0].values, v.image.str.rsplit('_', n=1).str[1].values
    idx = {(p, o): i for i, (p, o) in enumerate(zip(pac, ojo))}
    otro = np.array([idx[p, 'left' if o == 'right' else 'right'] for p, o in zip(pac, ojo)])
    f = pd.read_csv(a.lesiones).set_index('image').loc[v.image]
    assert len(f) == len(v) and not f.isna().any().any()
    pm = np.clip(f[[f'{k}_pmax' for k in LES]].values, 1e-6, 1 - 1e-6)
    F = np.c_[np.log1p(f[[f'{k}_n' for k in LES]].values),
              np.log10(f[[f'{k}_px' for k in LES]].values / f[['retina_px']].values + 1e-7),
              np.log(pm / (1 - pm))]
    P = {'K0': cv_probs(multinomial, L, y, pac),
         'K1': cv_probs(Ordinal, L, y, pac),
         'K2': cv_probs(multinomial, np.c_[L, F], y, pac),
         'K3': cv_probs(multinomial, np.c_[L, L[otro]], y, pac)}
    one = np.ones(len(y))
    S = {k: stats(y, p, one) for k, p in P.items()}
    u, g = np.unique(pac, return_inverse=True)
    rng = np.random.default_rng(0)
    B = {k: [] for k in P}
    for _ in range(a.B):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[g].astype(float)
        for k, p in P.items():
            B[k].append(stats(y, p, w))
    B = {k: np.array(x) for k, x in B.items()}
    tab = lambda x: dict(zip(NAMES, np.round(x, 4).tolist()))  # noqa: E731
    rep = {'n': len(y), 'pacientes': len(u), 'replicas': a.B,
           'argmax_sin_ajuste_QWK': round(qwk(y, L.argmax(1)), 4),
           'brazos': {k: tab(x) | {'QWK_ic95': np.round(np.percentile(B[k][:, 0], [2.5, 97.5]), 4).tolist()}
                      for k, x in S.items()},
           'confusion': {k: np.bincount(y * K + decide(p), minlength=K * K).reshape(K, K).tolist()
                         for k, p in P.items()}, 'dif_con_K0': {}}
    for k in ('K1', 'K2', 'K3'):
        d = B[k] - B['K0']
        al = 100 * 0.05 / 3 / 2
        rep['dif_con_K0'][k] = {'dif': tab(S[k] - S['K0']),
                                'lo95': tab(np.percentile(d, 2.5, 0)), 'hi95': tab(np.percentile(d, 97.5, 0)),
                                'QWK_ic98.3': np.round(np.percentile(d[:, 0], [al, 100 - al]), 4).tolist()}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    np.savez_compressed(Path(a.lesiones).with_name('fase1_probs.npz'), y=y, image=v.image.values.astype(str), **P)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
