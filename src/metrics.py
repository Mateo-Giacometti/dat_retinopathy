"""Metricas de evaluacion: QWK, AUC OVR por clase y macro, AUC referible, sens/spec."""
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score


def _ece_brier(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15):
    """ECE y Brier + datos para reliability diagram (top-1)."""
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_acc, bin_conf, bin_count = [], [], []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        cnt = int(m.sum())
        bin_count.append(cnt)
        if cnt == 0:
            bin_acc.append(float('nan'))
            bin_conf.append(float('nan'))
        else:
            bin_acc.append(float(acc[m].mean()))
            bin_conf.append(float(conf[m].mean()))
            ece += abs(bin_acc[-1] - bin_conf[-1]) * cnt / len(y_true)
    brier = float(np.mean(np.sum((y_prob - np.eye(y_prob.shape[1])[y_true]) ** 2, axis=1)))
    return {
        'ece': float(ece),
        'brier': float(brier),
        'bin_acc': bin_acc,
        'bin_conf': bin_conf,
        'bin_count': bin_count,
        'bin_edges': bins.tolist(),
    }


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int = 5) -> dict:
    """y_true: [N] ints, y_prob: [N, C] probabilidades."""
    y_pred = y_prob.argmax(axis=1)
    out = {}

    out['qwk'] = float(cohen_kappa_score(y_true, y_pred, weights='quadratic'))
    out['accuracy'] = float((y_pred == y_true).mean())
    out.update(_ece_brier(y_true, y_prob))

    # AUC one-vs-rest por clase y macro (robusto a clases ausentes en el subset)
    aucs = []
    for c in range(num_classes):
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            aucs.append(float('nan'))
            continue
        aucs.append(float(roc_auc_score(y_bin, y_prob[:, c])))
    out['auc_per_class'] = aucs
    valid = [a for a in aucs if not np.isnan(a)]
    out['auc_macro'] = float(np.mean(valid)) if valid else float('nan')

    # AUC "RD referible" (grados 2-3-4 vs 0-1): probabilidad de grado >= 2
    y_ref = (y_true >= 2).astype(int)
    if 0 < y_ref.sum() < len(y_ref):
        out['auc_referable'] = float(roc_auc_score(y_ref, y_prob[:, 2:].sum(axis=1)))
    else:
        out['auc_referable'] = float('nan')

    # Sensibilidad / especificidad por clase desde la matriz de confusion
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    sens, spec = [], []
    for c in range(num_classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens.append(float(tp / (tp + fn)) if (tp + fn) > 0 else float('nan'))
        spec.append(float(tn / (tn + fp)) if (tn + fp) > 0 else float('nan'))
    out['sensitivity_per_class'] = sens
    out['specificity_per_class'] = spec
    out['confusion_matrix'] = cm.tolist()

    return out
