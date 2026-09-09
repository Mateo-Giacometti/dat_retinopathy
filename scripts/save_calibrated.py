"""Guarda checkpoint calibrado con Dirichlet (Fase B).

Toma checkpoints/dat_tiny_512/best.pt + calibrators_eyepacs_val.npz y guarda
checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt con:
  ckpt['dirichlet_coef_']      [5,5]   (W de la regresion multinomial)
  ckpt['dirichlet_intercept_'] [5]     (b)
  ckpt['calibration']          dict con antes/despues (NLL/Brier/ECE/QWK/saRPS)

La calibracion se aplica como  softmax(logits @ W.T + b).
scripts/evaluate.py ya sabe aplicarla (prioridad sobre 'temperature').

Uso:
    python scripts/save_calibrated.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics import compute_metrics


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    base = 'checkpoints/dat_tiny_512/best.pt'
    cal = np.load('checkpoints/calibration/calibrators_eyepacs_val.npz')
    W, b = cal['dirichlet_coef'], cal['dirichlet_intercept']

    ckpt = torch.load(base, map_location='cpu', weights_only=False)
    ckpt['dirichlet_coef_'] = W
    ckpt['dirichlet_intercept_'] = b

    before, after = {}, {}
    for name in ['eyepacs_val', 'aptos', 'messidor2']:
        d = np.load(f'data/logits/{name}.npz')
        lo, y = d['logits'].astype(np.float64), d['labels']
        m0 = compute_metrics(y, softmax(lo))
        m1 = compute_metrics(y, softmax(lo @ W.T + b))
        keep = ('qwk', 'accuracy', 'auc_macro', 'auc_referable', 'ece', 'brier')
        before[name] = {k: m0[k] for k in keep}
        after[name] = {k: m1[k] for k in keep}
    ckpt['calibration'] = {'method': 'dirichlet', 'fit': 'eyepacs_val',
                           'before': before, 'after': after}

    out = 'checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt'
    torch.save(ckpt, out)
    print(f'guardado {out}')
    print(json.dumps({'before': before, 'after': after}, indent=2))


if __name__ == '__main__':
    main()
