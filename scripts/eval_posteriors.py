"""Evaluacion de posteriors del DAT con Proper Scoring Rules + CalLoss (Fase A).

Lee data/logits/{eyepacs_val,aptos,messidor2}.npz (logits SIN calibrar) y reporta:

A1. EPSRs por set: NLL (cruda + normalizada por priors), Brier global,
    Brier por clase (OvR), Brier referible P(grado>=2), sa-RPS ordinal
    (Galdran 2023, eq.7), ECE top-1 como referencia.
A2. CalLoss = EPSR_raw - EPSR_cal (absoluto y relativo) en NLL y Brier, con:
      - calibradores ajustados en eyepacs_val y aplicados a los 3 sets
        (mide transferencia = antesala Fase D);
      - CalLoss local por set con CV 5-fold estratificado.
    Calibradores: temperature scaling (LBFGS/NLL, propio), Dirichlet
    (regresion logistica multinomial sobre logits ~= AffineCalLogLoss de
    psrcal; se usa sklearn por paridad con scripts/calibrate.py --method platt)
    e isotonica OvR + renormalizacion.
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
from sklearn.isotonic import IsotonicRegression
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


def fit_isotonic(probs, y):
    """Isotonica one-vs-rest sobre probs + renormalizacion (estandar multiclase)."""
    models = []
    for c in range(probs.shape[1]):
        ir = IsotonicRegression(out_of_bounds='clip')
        ir.fit(probs[:, c], (y == c).astype(float))
        models.append(ir)
    return models


def apply_isotonic(models, probs):
    cal = np.stack([m.predict(probs[:, c]) for c, m in enumerate(models)], axis=1)
    cal = np.clip(cal, 1e-12, 1.0)
    return cal / cal.sum(axis=1, keepdims=True)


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
    p_tr = softmax(lo_tr)
    T = fit_temperature(lo_tr, y_tr)
    diri = fit_dirichlet(lo_tr, y_tr)
    iso = fit_isotonic(p_tr, y_tr)
    print(f'T*={T:.4f}')
    for name in SETS:
        logits, y = data[name]
        p_raw = softmax(logits)
        out['A2_calloss_transfer'][name] = {
            'T': T,
            'temp': calloss_report(y, p_raw, apply_temp(logits, T)),
            'dirichlet': calloss_report(y, p_raw, apply_dirichlet(diri, logits)),
            'isotonic': calloss_report(y, p_raw, apply_isotonic(iso, p_raw)),
        }
        r = out['A2_calloss_transfer'][name]
        print(f"{name}: temp relCal NLL={r['temp']['rel_calloss_nll']:.1f}% Brier={r['temp']['rel_calloss_brier']:.1f}% | "
              f"diri relCal NLL={r['dirichlet']['rel_calloss_nll']:.1f}% Brier={r['dirichlet']['rel_calloss_brier']:.1f}% | "
              f"iso relCal NLL={r['isotonic']['rel_calloss_nll']:.1f}% Brier={r['isotonic']['rel_calloss_brier']:.1f}%")

    # ---- A2b: CalLoss local con CV 5-fold ----
    print('=== A2b. CalLoss local (CV 5-fold intra-set) ===')
    for name in SETS:
        logits, y = data[name]
        p_raw = softmax(logits)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        acc = {'temp': [], 'dirichlet': [], 'isotonic': []}
        for tri, tei in skf.split(logits, y):
            T_cv = fit_temperature(logits[tri], y[tri])
            diri_cv = fit_dirichlet(logits[tri], y[tri])
            iso_cv = fit_isotonic(p_raw[tri], y[tri])
            acc['temp'].append(calloss_report(y[tei], p_raw[tei], apply_temp(logits[tei], T_cv)))
            acc['dirichlet'].append(calloss_report(y[tei], p_raw[tei], apply_dirichlet(diri_cv, logits[tei])))
            acc['isotonic'].append(calloss_report(y[tei], p_raw[tei], apply_isotonic(iso_cv, p_raw[tei])))
        out['A2_calloss_local_cv'][name] = {
            m: {k: float(np.mean([r[k] for r in acc[m]])) for k in acc[m][0]} for m in acc
        }
        r = out['A2_calloss_local_cv'][name]
        print(f"{name}: temp relCal NLL={r['temp']['rel_calloss_nll']:.1f}% Brier={r['temp']['rel_calloss_brier']:.1f}% | "
              f"diri relCal NLL={r['dirichlet']['rel_calloss_nll']:.1f}% Brier={r['dirichlet']['rel_calloss_brier']:.1f}% | "
              f"iso relCal NLL={r['isotonic']['rel_calloss_nll']:.1f}% Brier={r['isotonic']['rel_calloss_brier']:.1f}%")

    # ---- B: comparativa completa por metodo (fit=val) con todos los EPSRs ----
    print('=== B. Comparativa metodos (fit=eyepacs_val) ===')
    out['B_compare'] = {}
    cals = {'raw': None, 'temp': ('logits', T), 'dirichlet': ('logits', diri), 'isotonic': ('probs', iso)}
    for name in SETS:
        logits, y = data[name]
        p_raw = softmax(logits)
        out['B_compare'][name] = {'raw': all_epsrs(y, p_raw)}
        for m, spec in cals.items():
            if m == 'raw':
                continue
            kind, cal = spec
            p_cal = apply_temp(logits, cal) if kind == 'logits' and isinstance(cal, float) \
                else apply_dirichlet(cal, logits) if kind == 'logits' \
                else apply_isotonic(cal, p_raw)
            out['B_compare'][name][m] = all_epsrs(y, p_cal)
        row = ' | '.join(
            f"{m}: NLL={out['B_compare'][name][m]['nll']:.4f} Br={out['B_compare'][name][m]['brier']:.4f} "
            f"saRPS={out['B_compare'][name][m]['sa_rps']:.4f} ECE={out['B_compare'][name][m]['ece_top1']:.4f}"
            for m in ['raw', 'temp', 'dirichlet', 'isotonic'])
        print(f'{name}: {row}')

    # ---- Persistir calibradores finales (fit=eyepacs_val) ----
    np.savez(os.path.join(args.out, 'calibrators_eyepacs_val.npz'),
             dirichlet_coef=diri.coef_, dirichlet_intercept=diri.intercept_,
             temperature=np.array(T))
    print(f"calibradores -> {args.out}/calibrators_eyepacs_val.npz")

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
