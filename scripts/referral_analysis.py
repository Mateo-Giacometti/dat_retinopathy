"""Analisis de referral clinico con probs Dirichlet (Fase C).

Usa data/logits/*.npz + calibrador Dirichlet final (fit=eyepacs_val,
checkpoints/calibration/calibrators_eyepacs_val.npz) — el pipeline desplegable.

C1. Decisiones de Bayes binarias (derivar si P(grado>=2) > 1/(1+k)) para
    k = 5/10/20 (costo FN = k x costo FP). Comparadores: argmax binarizado
    (pred>=2) y umbral 0.5 sobre P(referible). Reporta tasa de derivacion,
    sensibilidad/especificidad referible y costo esperado empirico.
C2. Curva riesgo-cobertura: deriva el X% mas incierto (entropia vs 1-maxprob),
    metricas en aceptados para coberturas 70-100%.
C3. AUC de la incertidumbre (entropia) como predictor del error del argmax.

Uso:
    python scripts/referral_analysis.py --out checkpoints/calibration
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SETS = ['eyepacs_val', 'aptos', 'messidor2']
COSTS = [5, 10, 20]
COVERAGES = [1.0, 0.95, 0.90, 0.85, 0.80, 0.70]


def load_probs(logit_dir):
    cal = np.load('checkpoints/calibration/calibrators_eyepacs_val.npz')
    W, b = cal['dirichlet_coef'], cal['dirichlet_intercept']
    out = {}
    for name in SETS:
        d = np.load(os.path.join(logit_dir, f'{name}.npz'))
        lo, y = d['logits'].astype(np.float64), d['labels'].astype(int)
        z = lo @ W.T + b
        e = np.exp(z - z.max(axis=1, keepdims=True))
        out[name] = (e / e.sum(axis=1, keepdims=True), y)
    return out


def ref_metrics(y_true_ref, derive):
    tp = int((derive & (y_true_ref == 1)).sum())
    fn = int(((~derive) & (y_true_ref == 1)).sum())
    fp = int((derive & (y_true_ref == 0)).sum())
    tn = int(((~derive) & (y_true_ref == 0)).sum())
    return {
        'deriv_rate': float(derive.mean()),
        'sens_ref': tp / (tp + fn) if (tp + fn) else float('nan'),
        'spec_ref': tn / (tn + fp) if (tn + fp) else float('nan'),
        'n': len(y_true_ref),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logit-dir', default='data/logits')
    ap.add_argument('--out', default='checkpoints/calibration')
    args = ap.parse_args()

    probs = load_probs(args.logit_dir)
    out = {'C1_bayes': {}, 'C2_risk_coverage': {}, 'C3_uncertainty_auc': {}}

    # ---- C1 ----
    print('=== C1. Decisiones de Bayes (derivar si P(ref) > 1/(1+k)) ===')
    for name in SETS:
        p, y = probs[name]
        p_ref, y_ref = p[:, 2:].sum(axis=1), (y >= 2).astype(int)
        pred_argmax_ref = (p.argmax(axis=1) >= 2)
        res = {'argmax_bin': {**ref_metrics(y_ref, pred_argmax_ref), 'thresh': 'argmax>=2'},
               'thresh_0.5': {**ref_metrics(y_ref, p_ref > 0.5), 'thresh': 0.5}}
        for k in COSTS:
            t = 1.0 / (1.0 + k)
            derive = p_ref > t
            m = ref_metrics(y_ref, derive)
            # costo esperado empirico normalizado por costo FP
            fn = int(((~derive) & (y_ref == 1)).sum())
            fp = int((derive & (y_ref == 0)).sum())
            m['exp_cost'] = float((k * fn + fp) / len(y))
            m['thresh'] = round(t, 4)
            res[f'k={k}'] = m
        # costo esperado tambien para comparadores
        for key in ['argmax_bin', 'thresh_0.5']:
            for k in COSTS:
                d = p_ref > res[key]['thresh'] if isinstance(res[key]['thresh'], float) else pred_argmax_ref
                fn = int(((~d) & (y_ref == 1)).sum())
                fp = int((d & (y_ref == 0)).sum())
                res[key][f'exp_cost_k{k}'] = float((k * fn + fp) / len(y))
        out['C1_bayes'][name] = res
        row = ' | '.join(
            f"{k}: der={res[k]['deriv_rate']:.3f} sens={res[k]['sens_ref']:.3f} "
            f"spec={res[k]['spec_ref']:.3f}" + (f" cost={res[k]['exp_cost']:.4f}" if 'exp_cost' in res[k] else '')
            for k in (['argmax_bin', 'thresh_0.5'] + [f'k={k}' for k in COSTS]))
        print(f'{name}: {row}')

    # ---- C2 ----
    print('=== C2. Riesgo-cobertura (deriva mas inciertos) ===')
    for name in SETS:
        p, y = probs[name]
        y_ref = (y >= 2).astype(int)
        ent = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=1)
        conf = 1.0 - p.max(axis=1)
        res = {}
        for sname, score in [('entropy', ent), ('1-maxprob', conf)]:
            order = np.argsort(-score)  # mas incierto primero
            curve = []
            for cov in COVERAGES:
                n_acc = int(len(y) * cov)
                idx = order[len(y) - n_acc:] if n_acc else np.array([], dtype=int)
                ya, pa = y[idx], p[idx]
                pred = pa.argmax(axis=1)
                ra = (ya >= 2).astype(int)
                rp = (pred >= 2)
                tp = int((rp & (ra == 1)).sum())
                curve.append({
                    'coverage': cov, 'n_acc': int(n_acc),
                    'qwk': float(cohen_kappa_score(ya, pred, weights='quadratic')),
                    'acc': float((pred == ya).mean()),
                    'sens_ref': float(tp / ra.sum()),
                    'deriv_rate': float(1 - cov),
                })
            res[sname] = curve
        out['C2_risk_coverage'][name] = res
        for sname in res:
            line = ' '.join(f"cov={c['coverage']:.2f}:QWK={c['qwk']:.4f}/sens={c['sens_ref']:.3f}"
                            for c in res[sname])
            print(f'{name} [{sname}]: {line}')

    # ---- C3 ----
    print('=== C3. Incertidumbre como predictor de error ===')
    for name in SETS:
        p, y = probs[name]
        err = (p.argmax(axis=1) != y).astype(int)
        ent = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=1)
        auc = float(roc_auc_score(err, ent))
        out['C3_uncertainty_auc'][name] = {'auc_error': auc, 'err_rate': float(err.mean())}
        print(f'{name}: AUC(entropia->error)={auc:.4f} (tasa error={err.mean():.3f})')

    with open(os.path.join(args.out, 'referral_report.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f"reporte -> {args.out}/referral_report.json")


if __name__ == '__main__':
    main()
