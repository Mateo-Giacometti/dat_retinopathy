"""Métricas de fidelidad, localización y estabilidad para mapas de explicabilidad.

Implementa las métricas pre-registradas en `docs/XAI_PROTOCOLO.md`:
Pointing Game, Energy PG, Dice/IoU top-k, coverage de lesiones,
deletion/insertion, ROAD-style y bootstrap.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import stats


def normalize_map(map2d: np.ndarray) -> np.ndarray:
    m = np.asarray(map2d, dtype=np.float64)
    lo, hi = float(np.min(m)), float(np.max(m))
    if hi <= lo:
        return np.zeros_like(m, dtype=np.float64)
    return (m - lo) / (hi - lo)


def topk_mask(map2d: np.ndarray, k_percent: float) -> np.ndarray:
    if not 0 < k_percent <= 100:
        raise ValueError(f'k_percent fuera de rango: {k_percent}')
    m = np.asarray(map2d, dtype=np.float64).ravel()
    n = max(1, int(round(m.size * k_percent / 100.0)))
    idx = np.argpartition(-m, n - 1)[:n]
    out = np.zeros(m.size, dtype=bool)
    out[idx] = True
    return out.reshape(np.asarray(map2d).shape)


def pointing_game(map2d: np.ndarray, mask: np.ndarray) -> float:
    arg = np.unravel_index(int(np.argmax(map2d)), np.asarray(map2d).shape)
    return float(np.asarray(mask)[arg] > 0)


def energy_pointing_game(map2d: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(map2d, dtype=np.float64)
    total = float(m.sum())
    if total <= 0:
        return 0.0
    return float((m * np.asarray(mask, dtype=bool)).sum() / total)


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    inter = float((p & g).sum())
    denom = float(p.sum() + g.sum())
    dice = (2.0 * inter / denom) if denom > 0 else float('nan')
    union = float((p | g).sum())
    iou = (inter / union) if union > 0 else float('nan')
    return dice, iou


def lesion_coverage(map2d: np.ndarray, mask: np.ndarray,
                    k_percent: float = 10.0) -> dict:
    gt = np.asarray(mask, dtype=bool)
    num, labels = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    if num <= 1:
        return {'coverage': float('nan'), 'pixel_coverage': float('nan'),
                'n_lesions': 0}
    top = topk_mask(map2d, k_percent)
    covered = 0
    pixel_cov = []
    for lab in range(1, num):
        comp = labels == lab
        if np.any(top & comp):
            covered += 1
        pixel_cov.append(float((top & comp).sum() / comp.sum()))
    return {
        'coverage': float(covered / (num - 1)),
        'pixel_coverage': float(np.mean(pixel_cov)),
        'n_lesions': int(num - 1),
    }


def _curve_auc(fractions: np.ndarray, probs: np.ndarray) -> float:
    trap = getattr(np, 'trapezoid', None)
    if trap is not None:
        return float(trap(probs, fractions))
    return float(np.sum((probs[1:] + probs[:-1]) * np.diff(fractions) / 2.0))


def _predict_batch(prob_fn, images: np.ndarray, target: int,
                   batch_size: int = 32) -> np.ndarray:
    out = []
    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size].astype(np.float32)
        p = prob_fn(chunk)
        out.append(np.asarray(p, dtype=np.float64)[:, int(target)])
    return np.concatenate(out, axis=0)


def deletion_insertion_curves(prob_fn, image: np.ndarray, map2d: np.ndarray,
                              target: int, baseline: np.ndarray,
                              steps: int = 50, batch_size: int = 32) -> dict:
    img = np.asarray(image, dtype=np.float32)
    base = np.asarray(baseline, dtype=np.float32)
    m = np.asarray(map2d, dtype=np.float64)
    n_pix = m.size
    order = np.argsort(-m.ravel())
    fractions = np.linspace(0.0, 1.0, steps + 1)

    del_imgs, ins_imgs = [], []
    for f in fractions:
        n = int(round(f * n_pix))
        mask = np.zeros(n_pix, dtype=bool)
        if n > 0:
            mask[order[:n]] = True
        mask = mask.reshape(m.shape)
        del_imgs.append(img * (1.0 - mask[..., None]) + base * mask[..., None])
        ins_imgs.append(base * (1.0 - mask[..., None]) + img * mask[..., None])

    del_probs = _predict_batch(prob_fn, np.stack(del_imgs), target, batch_size)
    ins_probs = _predict_batch(prob_fn, np.stack(ins_imgs), target, batch_size)
    p0 = float(del_probs[0])
    aopc = float(np.mean(p0 - del_probs))
    return {
        'fractions': fractions.tolist(),
        'deletion_probs': del_probs.tolist(),
        'insertion_probs': ins_probs.tolist(),
        'deletion_auc': _curve_auc(fractions, del_probs),
        'insertion_auc': _curve_auc(fractions, ins_probs),
        'aopc': aopc,
        'p0': p0,
    }


def road_curve(prob_fn, image: np.ndarray, map2d: np.ndarray, target: int,
               steps: int = 50, seed: int = 42, noise_std: float = 0.02,
               batch_size: int = 32) -> dict:
    img = np.asarray(image, dtype=np.float32)
    if img.max() <= 1.5:
        img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    else:
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    m = np.asarray(map2d, dtype=np.float64)
    order = np.argsort(-m.ravel())
    fractions = np.linspace(0.0, 1.0, steps + 1)
    rng = np.random.default_rng(seed)
    imgs = []
    for f in fractions:
        n = int(round(f * m.size))
        mask = np.zeros(m.size, dtype=bool)
        if n > 0:
            mask[order[:n]] = True
        mask2d = mask.reshape(m.shape).astype(np.uint8)
        if mask2d.any():
            inp = cv2.inpaint(img_u8, mask2d, 3, cv2.INPAINT_TELEA)
            out = inp.astype(np.float32) / 255.0
            noise = rng.normal(0.0, noise_std, out.shape).astype(np.float32)
            out[mask2d.astype(bool)] = np.clip(
                out[mask2d.astype(bool)] + noise[mask2d.astype(bool)], 0.0, 1.0)
        else:
            out = img_u8.astype(np.float32) / 255.0
        imgs.append(out)
    probs = _predict_batch(prob_fn, np.stack(imgs), target, batch_size)
    return {
        'fractions': fractions.tolist(),
        'probs': probs.tolist(),
        'road_auc': _curve_auc(fractions, probs),
        'p0': float(probs[0]),
    }


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 2026,
                 alpha: float = 0.05) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'),
                'n': 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return {
        'mean': float(arr.mean()),
        'lo': float(np.quantile(means, alpha / 2)),
        'hi': float(np.quantile(means, 1 - alpha / 2)),
        'n': int(arr.size),
    }


def paired_bootstrap_diff(a, b, n_boot: int = 2000, seed: int = 2026,
                          alpha: float = 0.05) -> dict:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_arr, b_arr = a_arr[ok], b_arr[ok]
    if a_arr.size == 0:
        return {'mean_diff': float('nan'), 'lo': float('nan'),
                'hi': float('nan'), 'n': 0, 'p_two_sided': float('nan')}
    diff = a_arr - b_arr
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {
        'mean_diff': float(diff.mean()),
        'lo': float(np.quantile(means, alpha / 2)),
        'hi': float(np.quantile(means, 1 - alpha / 2)),
        'n': int(diff.size),
        'p_two_sided': float(min(1.0, p)),
    }


def spearman_map(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float('nan')
    return float(stats.spearmanr(x, y).statistic)


def ssim_map(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return float('nan')
    x = normalize_map(a)
    y = normalize_map(b)
    return float(structural_similarity(x, y, data_range=1.0))
