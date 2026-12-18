"""Metricas de segmentacion v2 a partir de histogramas por imagen.

Para cada imagen y lesion se guardan dos histogramas del logit de la
probabilidad: pixeles con lesion y pixeles sin lesion. Con eso se calculan,
sin volver a correr el modelo, AUPR, Dice a cualquier umbral, metricas por
imagen y bootstrap. Una unica regla de decision en todo el flujo:
pixel positivo de la lesion c  <=>  p_c >= umbral_c.
"""
import cv2
import numpy as np
import torch

NB, LO, HI = 1024, -16.0, 16.0  # en logit: resuelve probabilidades muy chicas


def bin_of(p):
    """Indice de bin; sirve igual para un umbral escalar o un mapa."""
    p = torch.as_tensor(p, dtype=torch.float32)
    z = torch.logit(p.clamp(1e-7, 1 - 1e-7)).clamp(LO, HI - 1e-3)
    return ((z - LO) / (HI - LO) * NB).long()


def image_hist(probs, packed):
    """probs [5, H, W] en GPU, packed [H, W] uint8 -> [4, 2, NB] (0 = sin, 1 = con)."""
    out = torch.zeros(4, 2, NB, dtype=torch.int64, device=probs.device)
    for c in range(4):
        g = ((packed >> c) & 1).long()
        out[c] = torch.bincount((bin_of(probs[c + 1]) + NB * g).ravel(),
                                minlength=2 * NB).view(2, NB)
    return out


def _cum(h):
    """VP y FP acumulados para umbral = borde inferior de cada bin."""
    c = np.cumsum(h[..., ::-1].astype('float64'), -1)[..., ::-1]
    return c[..., 1, :], c[..., 0, :]


def dice_curve(h):
    tp, fp = _cum(h)
    return 2 * tp / np.maximum(tp + fp + h[..., 1, :].sum(-1, keepdims=True), 1)


def aupr(h):
    """Precision media (misma definicion que sklearn). NaN si no hay positivos."""
    tp, fp = _cum(h)
    tp, fp = tp[..., ::-1], fp[..., ::-1]
    P = tp[..., -1]
    ap = (np.diff(tp, axis=-1, prepend=0) * tp / np.maximum(tp + fp, 1)).sum(-1)
    return np.where(P > 0, ap / np.maximum(P, 1), np.nan)


def fit_bins(H):
    """Umbral (bin) que maximiza el Dice agrupado, por lesion. H [N, 4, 2, NB]."""
    return dice_curve(H.sum(0)).argmax(-1)


def bin_to_prob(b):
    z = LO + np.asarray(b) * (HI - LO) / NB
    return 1 / (1 + np.exp(-z))


def dice_at(H, bins):
    """Dice agrupado por lesion con umbrales dados."""
    return dice_curve(H.sum(0))[np.arange(4), bins]


def cv_dice(H, k=5, seed=0):
    """Dice agrupado con el umbral elegido en otras imagenes (k-fold)."""
    fold = np.random.default_rng(seed).permutation(len(H)) % k
    tot = np.zeros((4, 3))
    for f in range(k):
        te = H[fold == f].sum(0)
        tp, fp = _cum(te)
        b = fit_bins(H[fold != f])
        i = np.arange(4)
        tot += np.stack([tp[i, b], fp[i, b], te[:, 1].sum(-1)], 1)
    return 2 * tot[:, 0] / np.maximum(tot.sum(1), 1)


def per_image(H, bins):
    """Dice medio en imagenes con la lesion y tasa de falsas alarmas sin ella."""
    tp, fp = _cum(H)
    i = np.arange(4)
    tp, fp, n = tp[:, i, bins], fp[:, i, bins], H[:, :, 1].sum(-1)
    d = 2 * tp / np.maximum(tp + fp + n, 1)
    return (np.array([d[n[:, c] > 0, c].mean() if (n[:, c] > 0).any() else np.nan
                      for c in i]),
            np.array([(fp[n[:, c] == 0, c] > 0).mean() if (n[:, c] == 0).any()
                      else np.nan for c in i]))


def bootstrap(fn, N, B=1000, seed=0, q=(2.5, 97.5)):
    """IC 95 % remuestreando imagenes. fn recibe indices."""
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, N, N)) for _ in range(B)])
    return np.nanpercentile(v, q, axis=0)


@torch.no_grad()
def predict(model, img, patch=512, stride=256, tta=False, bs=8, size=None):
    """Ventana deslizante sobre la imagen completa -> probs [5, H, W] en GPU.

    size: lado al que se lleva la retina antes de predecir; las probabilidades
    vuelven a la resolucion original, donde se calculan todas las metricas.
    """
    from src.data.seg_v2 import MEAN, STD, pad_to
    if size and size != max(img.shape[:2]):
        z = size / max(img.shape[:2])
        wh = round(img.shape[1] * z), round(img.shape[0] * z)
        small = cv2.resize(img, wh, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
        p = predict(model, small, patch, stride, tta, bs)
        return torch.nn.functional.interpolate(p[None], img.shape[:2], mode='bilinear',
                                               align_corners=False)[0]
    H0, W0 = img.shape[:2]
    img = pad_to(img, patch)
    H, W = img.shape[:2]
    dev = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1).float() / 255
    x = (x - torch.tensor(MEAN, device=dev)[:, None, None]) \
        / torch.tensor(STD, device=dev)[:, None, None]
    grid = lambda n: sorted({*range(0, n - patch + 1, stride), n - patch})  # noqa: E731
    yx = [(a, b) for a in grid(H) for b in grid(W)]
    acc = torch.zeros(5, H, W, device=dev)
    cnt = torch.zeros(H, W, device=dev)
    flips = ([], [2], [3], [2, 3]) if tta else ([],)
    for i in range(0, len(yx), bs):
        b = torch.stack([x[:, a:a + patch, c:c + patch] for a, c in yx[i:i + bs]])
        p = 0
        for f in flips:
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                o = model(torch.flip(b, f) if f else b)
            o = o.float().softmax(1)
            p = p + (torch.flip(o, f) if f else o)
        for q, (a, c) in zip(p / len(flips), yx[i:i + bs]):
            acc[:, a:a + patch, c:c + patch] += q
            cnt[a:a + patch, c:c + patch] += 1
    return (acc / cnt)[:, :H0, :W0]


def collect(model, items, **kw):
    """Histogramas [N, 4, 2, NB] de una lista de imagenes."""
    from src.data.seg_v2 import read_image, read_mask
    model.eval()
    out = []
    for it in items:
        p = predict(model, read_image(it), **kw)
        out.append(image_hist(p, torch.from_numpy(read_mask(it)).to(p.device)).cpu())
    return torch.stack(out).numpy()
