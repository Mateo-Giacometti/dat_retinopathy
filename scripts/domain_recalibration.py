"""Robustez de la calibracion bajo domain shift (Fase D).

D1. Tabla cruzada 3x3: calibrador (temperature / Dirichlet) ajustado en el
    dominio X y evaluado en el dominio Y. Metricas: NLL, Brier, ECE.
    Cuantifica cuanto se degrada la calibracion al cambiar de centro.
D2. Recalibracion few-shot por centro: ajusta Dirichlet en el target con
    n = 50/100/200/500 muestras estratificadas (3 seeds) y evalua en el
    resto del target. Protocolo de despliegue: calibrar en cada centro con
    pocos labels locales. Techo = CV 5-fold intra-set (Fase A2b).

Todo CPU sobre data/logits/*.npz.

Uso:
    python scripts/domain_recalibration.py --out checkpoints/calibration
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.eval_posteriors import (  # noqa: E402
    SETS, apply_dirichlet, apply_temp, epsr_brier, epsr_ece, epsr_nll,
    fit_dirichlet, fit_temperature, softmax,
)

FEWS = [50, 100, 200, 500]
SEEDS = [0, 1, 2]


def load(logit_dir):
    out = {}
    for name in SETS:
        d = np.load(os.path.join(logit_dir, f'{name}.npz'))
        out[name] = (d['logits'].astype(np.float64), d['labels'].astype(int))
    return out


def full_report(y, p):
    return {'nll': epsr_nll(y, p), 'brier': epsr_brier(y, p), 'ece': epsr_ece(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logit-dir', default='data/logits')
    ap.add_argument('--out', default='checkpoints/calibration')
    args = ap.parse_args()

    data = load(args.logit_dir)
    out = {'D1_cross': {}, 'D2_fewshot': {}}

    # ---- D1: cruzada ----
    print('=== D1. Cruzada fit -> eval (NLL / Brier / ECE) ===')
    fits = {}
    for fset in SETS:
        lo, y = data[fset]
        fits[fset] = (fit_temperature(lo, y), fit_dirichlet(lo, y))
    for method in ['temp', 'dirichlet']:
        out['D1_cross'][method] = {}
        for fset in SETS:
            out['D1_cross'][method][fset] = {}
            cal = fits[fset][0] if method == 'temp' else fits[fset][1]
            for eset in SETS:
                lo, y = data[eset]
                p = apply_temp(lo, cal) if method == 'temp' else apply_dirichlet(cal, lo)
                out['D1_cross'][method][fset][eset] = full_report(y, p)
        print(f'[{method}] NLL:')
        print('        ' + ''.join(f'{e:>12}' for e in SETS))
        for fset in SETS:
            row = ' '.join(f"{out['D1_cross'][method][fset][e]['nll']:12.4f}" for e in SETS)
            print(f'  fit={fset}: {row}')

    # ---- D2: few-shot ----
    print('=== D2. Recalibracion few-shot Dirichlet en target ===')
    for target in ['aptos', 'messidor2']:
        lo, y = data[target]
        p_raw = softmax(lo)
        base = full_report(y, p_raw)
        out['D2_fewshot'][target] = {'transfer_val': full_report(
            y, apply_dirichlet(fit_dirichlet(*data['eyepacs_val']), lo)),
            'raw': base, 'n': {}}
        print(f'{target}: raw NLL={base["nll"]:.4f} | transfer(val) NLL='
              f'{out["D2_fewshot"][target]["transfer_val"]["nll"]:.4f}')
        for n in FEWS:
            reps = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                # muestreo estratificado por clase
                idx_tr = []
                for c in np.unique(y):
                    ic = np.where(y == c)[0]
                    k = min(max(1, int(round(n * len(ic) / len(y)))), len(ic))
                    idx_tr += rng.choice(ic, size=k, replace=False).tolist()
                idx_tr = np.array(idx_tr)
                mask = np.ones(len(y), bool)
                mask[idx_tr] = False
                diri = fit_dirichlet(lo[idx_tr], y[idx_tr])
                reps.append(full_report(y[mask], apply_dirichlet(diri, lo[mask])))
            agg = {m: {'mean': float(np.mean([r[m] for r in reps])),
                       'std': float(np.std([r[m] for r in reps]))}
                   for m in ('nll', 'brier', 'ece')}
            agg['n_fit'] = int(len(idx_tr))
            out['D2_fewshot'][target]['n'][str(n)] = agg
            print(f"  n={n} (fit real {agg['n_fit']}): "
                  f"NLL={agg['nll']['mean']:.4f}±{agg['nll']['std']:.4f} "
                  f"Brier={agg['brier']['mean']:.4f}±{agg['brier']['std']:.4f} "
                  f"ECE={agg['ece']['mean']:.4f}±{agg['ece']['std']:.4f}")

    with open(os.path.join(args.out, 'domain_report.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f"reporte -> {args.out}/domain_report.json")


if __name__ == '__main__':
    main()
