"""Evaluacion de posteriors del DAT con Proper Scoring Rules + CalLoss (Fase A).

Lee data/logits/{eyepacs_val,aptos,messidor2}.npz (logits SIN calibrar) y reporta:

A1. EPSRs por set: NLL (cruda + normalizada por priors), Brier global,
    Brier por clase (OvR), Brier referible P(grado>=2), sa-RPS ordinal
    (Galdran 2023, eq.7), ECE top-1 como referencia.
A2. CalLoss = EPSR_raw - EPSR_cal (absoluto y relativo) en NLL y Brier, con:
      - calibradores ajustados en eyepacs_val y aplicados a los 3 sets
        (mide transferencia = antesala Fase D);
      - CalLoss local por set con CV 5-fold estratificado.
    Calibradores: temperature scaling (LBFGS/NLL, propio) y Dirichlet
    (regresion logistica multinomial sobre logits ~= AffineCalLogLoss de
    psrcal; se usa sklearn por paridad con scripts/calibrate.py --method platt).
A3. Reliability diagrams por clase (OvR) + P(referible) -> PNGs.

Uso:
    python scripts/eval_posteriors.py --out checkpoints/calibration
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.xai.calibration import fit_temperature

SETS = ['eyepacs_val', 'aptos', 'messidor2']
K = 5


# ---------- EPSRs ----------
def softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def epsr_nll(y, p, eps=1e-12):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0)).mean())


def epsr_nll_norm(y, p):
    """NLL normalizada por la del modelo tonto (priors empiricos). >1 = peor que no mirar."""
    prior = np.bincount(y, minlength=p.shape[1]) / len(y)
    base = float(-np.log(np.clip(prior[y], 1e-12, 1.0)).mean())
    return epsr_nll(y, p) / base


def epsr_brier(y, p):
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(((p - oh) ** 2).sum(axis=1).mean())


def epsr_brier_per_class(y, p):
    out = []
    for c in range(p.shape[1]):
        yc = (y == c).astype(float)
        out.append(float(((p[:, c] - yc) ** 2).mean()))
    return out


def epsr_brier_referable(y, p):
    yr = (y >= 2).astype(float)
    pr = p[:, 2:].sum(axis=1)
    return float(((pr - yr) ** 2).mean())


def epsr_sa_rps(y, p):
    """Squared-absolute RPS (Galdran 2023, eq.7): 1/(K-1) * [sum_i |CDFp_i - CDFy_i|]^2."""
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    gaps = np.abs(np.cumsum(p, axis=1) - np.cumsum(oh, axis=1)).sum(axis=1)
    return float(((gaps ** 2) / (p.shape[1] - 1)).mean())


def epsr_ece(y, p, n_bins=15):
    conf = p.max(axis=1)
    acc = (p.argmax(axis=1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i else (conf >= bins[i]) & (conf <= bins[i + 1])
        if m.sum():
            ece += abs(acc[m].mean() - conf[m].mean()) * m.sum() / len(y)
    return float(ece)


def all_epsrs(y, p):
    return {
        'nll': epsr_nll(y, p),
        'nll_norm': epsr_nll_norm(y, p),
        'brier': epsr_brier(y, p),
        'brier_per_class': epsr_brier_per_class(y, p),
        'brier_referable': epsr_brier_referable(y, p),
        'sa_rps': epsr_sa_rps(y, p),
        'ece_top1': epsr_ece(y, p),
    }


# ---------- Calibradores ----------
def apply_temp(logits, T):
    return softmax(logits / T)


def fit_dirichlet(logits, y):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(logits, y)
    return clf


def apply_dirichlet(clf, logits):
    return clf.predict_proba(logits)


def calloss_report(y, p_raw, p_cal):
    raw_nll, cal_nll = epsr_nll(y, p_raw), epsr_nll(y, p_cal)
    raw_br, cal_br = epsr_brier(y, p_raw), epsr_brier(y, p_cal)
    return {
        'raw_nll': raw_nll, 'cal_nll': cal_nll,
        'calloss_nll': raw_nll - cal_nll,
        'rel_calloss_nll': 100 * (raw_nll - cal_nll) / raw_nll,
        'raw_brier': raw_br, 'cal_brier': cal_br,
        'calloss_brier': raw_br - cal_br,
        'rel_calloss_brier': 100 * (raw_br - cal_br) / raw_br,
    }


# ---------- A3: reliability OvR ----------
def plot_reliability_ovr(y_true_bin, p, title, path, n_bins=10):
    order = np.argsort(p)
    edges = np.linspace(0, 1, n_bins + 1)
    acc, conf, cnt = [], [], []
    for i in range(n_bins):
        m = (p > edges[i]) & (p <= edges[i + 1]) if i else (p >= edges[i]) & (p <= edges[i + 1])
        cnt.append(int(m.sum()))
        acc.append(float(y_true_bin[m].mean()) if m.sum() else float('nan'))
        conf.append(float(p[m].mean()) if m.sum() else float('nan'))
    acc, conf = np.array(acc), np.array(conf)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Ideal')
    valid = ~np.isnan(acc)
    ax.scatter(conf[valid], acc[valid],
               s=60 + 240 * np.array(cnt)[valid] / max(max(cnt), 1),
               c='#1f77b4', alpha=0.7, edgecolors='white', label='Bins')
    for i in np.where(valid)[0]:
        ax.plot([conf[i], conf[i]], [conf[i], acc[i]], color='#d62728', lw=1.2, alpha=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Prob. predicha')
    ax.set_ylabel('Frecuencia observada')
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logit-dir', default='data/logits')
    ap.add_argument('--out', default='checkpoints/calibration')
    args = ap.parse_args()

    data = {}
    for name in SETS:
        d = np.load(os.path.join(args.logit_dir, f'{name}.npz'))
        data[name] = (d['logits'].astype(np.float64), d['labels'].astype(int))

    out = {'A1_epsr_raw': {}, 'A2_calloss_transfer': {}, 'A2_calloss_local_cv': {}}

    # ---- A1: EPSRs crudos ----
    print('=== A1. EPSR crudos ===')
    for name in SETS:
        logits, y = data[name]
        r = all_epsrs(y, softmax(logits))
        out['A1_epsr_raw'][name] = r
        print(f"{name}: NLL={r['nll']:.4f} NLLnorm={r['nll_norm']:.4f} "
              f"Brier={r['brier']:.4f} BrierRef={r['brier_referable']:.4f} "
              f"saRPS={r['sa_rps']:.4f} ECE={r['ece_top1']:.4f}")

    # ---- A2a: transferencia (fit en eyepacs_val) ----
    print('=== A2a. CalLoss transferencia (fit=eyepacs_val) ===')
    lo_tr, y_tr = data['eyepacs_val']
    T = fit_temperature(lo_tr, y_tr)
    diri = fit_dirichlet(lo_tr, y_tr)
    print(f'T*={T:.4f}')
    for name in SETS:
        logits, y = data[name]
        p_raw = softmax(logits)
        out['A2_calloss_transfer'][name] = {
            'T': T,
            'temp': calloss_report(y, p_raw, apply_temp(logits, T)),
            'dirichlet': calloss_report(y, p_raw, apply_dirichlet(diri, logits)),
        }
        t, d_ = out['A2_calloss_transfer'][name]['temp'], out['A2_calloss_transfer'][name]['dirichlet']
        print(f"{name}: temp relCal NLL={t['rel_calloss_nll']:.1f}% Brier={t['rel_calloss_brier']:.1f}% | "
              f"diri relCal NLL={d_['rel_calloss_nll']:.1f}% Brier={d_['rel_calloss_brier']:.1f}%")

    # ---- A2b: CalLoss local con CV 5-fold ----
    print('=== A2b. CalLoss local (CV 5-fold intra-set) ===')
    for name in SETS:
        logits, y = data[name]
        p_raw = softmax(logits)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        acc = {'temp': [], 'dirichlet': []}
        for tri, tei in skf.split(logits, y):
            T_cv = fit_temperature(logits[tri], y[tri])
            diri_cv = fit_dirichlet(logits[tri], y[tri])
            acc['temp'].append(calloss_report(y[tei], p_raw[tei], apply_temp(logits[tei], T_cv)))
            acc['dirichlet'].append(calloss_report(y[tei], p_raw[tei], apply_dirichlet(diri_cv, logits[tei])))
        out['A2_calloss_local_cv'][name] = {
            m: {k: float(np.mean([r[k] for r in acc[m]])) for k in acc[m][0]} for m in acc
        }
        t = out['A2_calloss_local_cv'][name]['temp']
        d_ = out['A2_calloss_local_cv'][name]['dirichlet']
        print(f"{name}: temp relCal NLL={t['rel_calloss_nll']:.1f}% Brier={t['rel_calloss_brier']:.1f}% | "
              f"diri relCal NLL={d_['rel_calloss_nll']:.1f}% Brier={d_['rel_calloss_brier']:.1f}%")

    # ---- A3: reliability por clase + referible (probs calibradas con temp de val) ----
    print('=== A3. Reliability diagrams ===')
    figdir = os.path.join(args.out, 'figs')
    os.makedirs(figdir, exist_ok=True)
    for name in SETS:
        logits, y = data[name]
        p = apply_temp(logits, T)
        for c in range(K):
            plot_reliability_ovr((y == c).astype(float), p[:, c],
                                 f'{name} — grado {c} (temp cal.)',
                                 os.path.join(figdir, f'rel_{name}_grado{c}.png'))
        plot_reliability_ovr((y >= 2).astype(float), p[:, 2:].sum(axis=1),
                             f'{name} — P(referible) (temp cal.)',
                             os.path.join(figdir, f'rel_{name}_referible.png'))
        print(f'{name}: 6 PNGs -> {figdir}/')

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'posteriors_report.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f"reporte -> {args.out}/posteriors_report.json")


if __name__ == '__main__':
    main()
