"""Bootstrap pareado IDRiD: zero-shot calibrado vs fine-tune."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from finetune_idrid_cls import (  # noqa: E402
    IMG_DIR, OUT, TEST_DIR, load_base, predict,
)
from src.data.dataset import DRDataset  # noqa: E402
from src.data.transforms import get_val_transforms  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.models import build_model  # noqa: E402


def load_zero_shot(device):
    ck = torch.load(ROOT / 'checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt',
                    map_location='cpu', weights_only=False)
    cfg = ck['config']
    cfg['model']['img_size'] = 512
    cfg['model']['pretrained'] = None
    model = build_model(cfg['model']).to(device)
    model.load_state_dict(ck['model'])
    W = torch.tensor(np.asarray(ck['dirichlet_coef_']), dtype=torch.float32).to(device)
    b = torch.tensor(np.asarray(ck['dirichlet_intercept_']), dtype=torch.float32).to(device)
    return model, W, b


@torch.no_grad()
def test_logits(model, device, W=None, b=None):
    ds = DRDataset(str(ROOT / 'data/splits/idrid_cls_test.csv'),
                   str(TEST_DIR), transform=get_val_transforms(512))
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=8)
    out, ys = [], []
    model.eval()
    for x, y in loader:
        x = x.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(x)
        if W is not None:
            z = z.float() @ W.T + b
        out.append(z.float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def boot_qwk(y, pred, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], pred[idx]
        if len(np.unique(yy)) < 2:
            continue
        vals.append(cohen_kappa_score(yy, pp, weights='quadratic'))
    return np.asarray(vals)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, W, b = load_zero_shot(device)
    z_base, y_base = test_logits(model, device, W, b)
    fine = np.load(OUT / 'test_full_logits.npz')
    z_fine, y_fine = fine['logits'], fine['y']
    if not np.array_equal(y_base, y_fine):
        raise RuntimeError('orden de test distinto')
    p_base = torch.softmax(torch.from_numpy(z_base), 1).numpy()
    p_fine = torch.softmax(torch.from_numpy(z_fine), 1).numpy()
    m_base = compute_metrics(y_base, p_base, 5)
    m_fine = compute_metrics(y_fine, p_fine, 5)
    pred_base, pred_fine = p_base.argmax(1), p_fine.argmax(1)
    b_base = boot_qwk(y_base, pred_base)
    b_fine = boot_qwk(y_fine, pred_fine)
    # paired bootstrap: same indices
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y_base), len(y_base))
        yy = y_base[idx]
        if len(np.unique(yy)) < 2:
            continue
        q0 = cohen_kappa_score(yy, pred_base[idx], weights='quadratic')
        q1 = cohen_kappa_score(yy, pred_fine[idx], weights='quadratic')
        diffs.append(q1 - q0)
    diffs = np.asarray(diffs)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out = {
        'n': int(len(y_base)),
        'zero_shot_calibrated': {'qwk': m_base['qwk'],
                                'accuracy': m_base['accuracy'],
                                'auc_macro': m_base['auc_macro'],
                                'auc_referable': m_base['auc_referable'],
                                'ece': m_base['ece'], 'qwk_ci95': ci(b_base)},
        'fine_tuned_full_ensemble': {'qwk': m_fine['qwk'],
                                    'accuracy': m_fine['accuracy'],
                                    'auc_macro': m_fine['auc_macro'],
                                    'auc_referable': m_fine['auc_referable'],
                                    'ece': m_fine['ece'], 'qwk_ci95': ci(b_fine)},
        'paired_delta_qwk': {'mean': float(diffs.mean()),
                             'ci95': ci(diffs),
                             'p_gain': float((diffs > 0).mean())},
    }
    (OUT / 'bootstrap_idrid.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
