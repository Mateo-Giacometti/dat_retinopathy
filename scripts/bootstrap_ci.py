"""IC bootstrap por paciente + test de generalizacion ΔAUC (Fase E).

Usa probs Dirichlet-transfer (pipeline final desplegable) sobre
data/logits/*.npz. Remuestreo por cluster de paciente (2000 replicas):
  - EyePACS val: paciente = prefijo de '{id}_{left|right}'.
  - Messidor-2: paciente = 2do token de '{fecha}_{id}_...' (supuesto
    documentado: el 2do campo identifica al paciente).
  - APTOS: sin ID de paciente en el CSV -> bootstrap por imagen
    (limitacion anotada; IC levemente optimista).
Metricas por replica: QWK (argmax), AUC macro, AUC referible, Brier, ECE, NLL.
Test ΔAUC<10pp: diferencia de AUC referible (y macro) entre EyePACS val y
cada dominio externo, con IC95% de la diferencia (bootstraps independientes).

Uso:
    python scripts/bootstrap_ci.py --out checkpoints/calibration
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.eval_posteriors import epsr_brier, epsr_ece, epsr_nll  # noqa: E402

SETS = ['eyepacs_val', 'aptos', 'messidor2']
N_BOOT = 2000
SEED = 42

CSVS = {
    'eyepacs_val': ('data/splits/eyepacs_val.csv', 'image'),
    'aptos': ('data/aptos/train.csv', 'id_code'),
    'messidor2': ('data/messidor/labels.csv', 'image'),
}


def patient_ids(name):
    csv, col = CSVS[name]
    ids = pd.read_csv(csv)[col].astype(str)
    if name == 'eyepacs_val':
        return np.array([s.rsplit('_', 1)[0] for s in ids])
    if name == 'messidor2':
        return np.array([s.split('_')[1] if '_' in s else s for s in ids])
    return np.arange(len(ids))  # APTOS: sin ID -> por imagen


def metrics_on(y, p):
    pred = p.argmax(axis=1)
    aucs = []
    for c in range(p.shape[1]):
        yb = (y == c).astype(int)
        aucs.append(roc_auc_score(yb, p[:, c]) if 0 < yb.sum() < len(yb) else float('nan'))
    yr = (y >= 2).astype(int)
    return {
        'qwk': float(cohen_kappa_score(y, pred, weights='quadratic')),
        'auc_macro': float(np.nanmean(aucs)),
        'auc_ref': float(roc_auc_score(yr, p[:, 2:].sum(axis=1))),
        'brier': epsr_brier(y, p),
        'ece': epsr_ece(y, p),
        'nll': epsr_nll(y, p),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logit-dir', default='data/logits')
    ap.add_argument('--out', default='checkpoints/calibration')
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    args = ap.parse_args()

    cal = np.load('checkpoints/calibration/calibrators_eyepacs_val.npz')
    W, b = cal['dirichlet_coef'], cal['dirichlet_intercept']
    rng = np.random.default_rng(SEED)
    out = {'E1_ci': {}, 'E2_delta_auc': {}}

    boots = {}
    print('=== E1. IC95% bootstrap por paciente (probs Dirichlet) ===')
    for name in SETS:
        d = np.load(os.path.join(args.logit_dir, f'{name}.npz'))
        lo, y = d['logits'].astype(np.float64), d['labels'].astype(int)
        z = lo @ W.T + b
        e = np.exp(z - z.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        assert len(y) == len(patient_ids(name)), (name, len(y))

        pats = np.unique(patient_ids(name))
        by_pat = [np.where(patient_ids(name) == pid)[0] for pid in pats]
        point = metrics_on(y, p)
        reps = []
        for _ in range(args.n_boot):
            idx = np.concatenate([by_pat[i] for i in rng.integers(0, len(by_pat), len(by_pat))])
            reps.append(metrics_on(y[idx], p[idx]))
        boots[name] = reps
        ci = {m: {'point': point[m],
                  'lo': float(np.percentile([r[m] for r in reps], 2.5)),
                  'hi': float(np.percentile([r[m] for r in reps], 97.5))}
              for m in point}
        out['E1_ci'][name] = {**ci, 'n': len(y), 'n_clusters': len(by_pat)}
        print(f"{name} (N={len(y)}, clusters={len(by_pat)}): " + ' | '.join(
            f"{m}={ci[m]['point']:.4f} [{ci[m]['lo']:.4f},{ci[m]['hi']:.4f}]"
            for m in ('qwk', 'auc_ref', 'auc_macro', 'brier', 'ece')))

    # ---- E2: ΔAUC con IC ----
    print('=== E2. ΔAUC (val - externo), AUC referible y macro ===')
    for ext in ['aptos', 'messidor2']:
        out['E2_delta_auc'][ext] = {}
        for m in ['auc_ref', 'auc_macro']:
            diffs = np.array([a[m] - b[m] for a, b in zip(boots['eyepacs_val'], boots[ext])])
            d = {'point': float(np.mean(diffs)),
                 'lo': float(np.percentile(diffs, 2.5)),
                 'hi': float(np.percentile(diffs, 97.5)),
                 'passes_10pp': bool(np.percentile(diffs, 97.5) < 0.10 and np.percentile(diffs, 2.5) > -0.10)}
            out['E2_delta_auc'][ext][m] = d
            ok = 'PASS' if d['passes_10pp'] else 'FAIL'
            print(f'val-{ext} {m}: Δ={d["point"]:+.4f} [{d["lo"]:+.4f},{d["hi"]:+.4f}] -> {ok} (<10pp)')

    with open(os.path.join(args.out, 'bootstrap_report.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f"reporte -> {args.out}/bootstrap_report.json")


if __name__ == '__main__':
    main()
