"""Datos de segmentacion v2: recorte, lectura y muestreo de parches corregidos.

Diferencias con la version anterior (prepare_seg_data.py + patch_dataset.py):
  - el recorte usa el orden correcto de cv2.boundingRect (x, y, w, h) y solo la
    imagen: ya no se agranda mirando la mascara de referencia;
  - las mascaras se guardan como PNG de un canal, un bit por lesion;
  - el fondo se muestrea uniforme en toda la imagen (antes, la franja inferior
    y derecha de medio parche no salia nunca);
  - el azar de cada parche depende de (semilla, epoca, indice): cada epoca es
    distinta, no depende de los workers y se puede reanudar.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
SEG_ROOT = ROOT / 'data/processed/seg_v2'
LESIONS = ['MA', 'HE', 'EX', 'SE']
MEAN = np.array([0.485, 0.456, 0.406], 'float32')
STD = np.array([0.229, 0.224, 0.225], 'float32')


def crop_fov(img, thresh=10, pad_frac=0.02):
    """Caja (x0, y0, x1, y1) del campo de vision: mayor region iluminada."""
    H, W = img.shape[:2]
    m = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > thresh).astype('uint8')
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), 'uint8'))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return 0, 0, W, H
    x, y, w, h = st[1 + st[1:, cv2.CC_STAT_AREA].argmax(), :4]
    if w * h < 0.1 * W * H:
        return 0, 0, W, H
    pad = int(max(w, h) * pad_frac)
    return (int(max(x - pad, 0)), int(max(y - pad, 0)),
            int(min(x + w + pad, W)), int(min(y + h + pad, H)))


def pack_masks(m):
    """(4, H, W) binario -> (H, W) uint8 con un bit por lesion."""
    return sum((m[c] > 0).astype('uint8') << c for c in range(4)).astype('uint8')


def unpack_masks(p):
    return np.stack([(p >> c) & 1 for c in range(4)])


def to_target(packed):
    """Clase unica por pixel; si se superponen gana MA > HE > EX > SE."""
    t = np.zeros(packed.shape, 'uint8')
    for c in range(3, -1, -1):
        t[(packed >> c) & 1 == 1] = c + 1
    return t


def load_items(csv, datasets=None):
    df = pd.read_csv(ROOT / csv)
    if datasets:
        df = df[df['dataset'].isin(datasets)]
    items = []
    for ds, name in zip(df['dataset'], df['image']):
        it = {'dataset': ds, 'image': name,
              'img': SEG_ROOT / ds / 'images' / f'{name}.jpg',
              'mask': SEG_ROOT / ds / 'masks' / f'{name}.png'}
        for k in ('img', 'mask'):  # una imagen faltante es un error, no un aviso
            if not it[k].exists():
                raise FileNotFoundError(it[k])
        items.append(it)
    return items


def read_image(it):
    return cv2.cvtColor(cv2.imread(str(it['img'])), cv2.COLOR_BGR2RGB)


def read_mask(it):
    return cv2.imread(str(it['mask']), cv2.IMREAD_GRAYSCALE)


def pad_to(a, size):
    h, w = a.shape[:2]
    if h >= size and w >= size:
        return a
    return cv2.copyMakeBorder(a, 0, max(size - h, 0), 0, max(size - w, 0),
                              cv2.BORDER_CONSTANT, value=0)


def elastic_deform(img, mask, rng, grid=4, std=10.0):
    """Deformacion elastica suave: desplazamientos aleatorios en una grilla grid x grid
    (desvio std en pixeles), interpolados con cubica a todo el parche. La imagen se
    interpola en forma bilineal y la mascara por vecino mas cercano (guarda un bit
    por lesion), con el mismo campo y bordes reflejados."""
    H, W = mask.shape[:2]
    d = rng.normal(0.0, std, (2, grid, grid)).astype('float32')
    dx, dy = (cv2.resize(v, (W, H), interpolation=cv2.INTER_CUBIC) for v in d)
    ys, xs = np.mgrid[0:H, 0:W].astype('float32')
    mx, my = xs + dx, ys + dy
    img = cv2.remap(np.ascontiguousarray(img), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.remap(np.ascontiguousarray(mask), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img, mask


class PatchDatasetV2(Dataset):
    def __init__(self, items, patch_size=512, patches_per_image=8,
                 lesion_prob=0.7, seed=42, scale_aug=None,
                 fov_size=None, elastic=None):
        self.items, self.P = items, patch_size
        self.k, self.lesion_prob, self.seed = patches_per_image, lesion_prob, seed
        self.scale = scale_aug  # {'prob', 'min', 'max'}: zoom log-uniforme
        self.fov = fov_size  # lado comun al que se lleva cada retina
        self.elastic = elastic  # {'prob', 'grid', 'std'}: deformacion elastica suave
        self.epoch = 0

        def coords(it):
            pts = np.argwhere(read_mask(it) > 0)
            return pts[::max(1, len(pts) // 500)].astype('int32')
        with ThreadPoolExecutor(8) as ex:
            self.coords = list(ex.map(coords, items))

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.items) * self.k

    def corner(self, rng, i, H, W, P):
        pts = self.coords[i]
        if len(pts) and rng.random() < self.lesion_prob:
            y, x = pts[rng.integers(len(pts))] + rng.integers(-P // 3, P // 3 + 1, 2)
            y0, x0 = y - P // 2, x - P // 2
        else:
            y0, x0 = rng.integers(0, H - P + 1), rng.integers(0, W - P + 1)
        return int(np.clip(y0, 0, H - P)), int(np.clip(x0, 0, W - P))

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        i, P = idx // self.k, self.P
        img, mask = read_image(self.items[i]), read_mask(self.items[i])
        z = self.fov / max(mask.shape) if self.fov else 1.0
        if self.scale and rng.random() < self.scale['prob']:
            z *= np.exp(rng.uniform(np.log(self.scale['min']), np.log(self.scale['max'])))
        Q = round(P / z)  # lado de la ventana en la imagen original
        img, mask = pad_to(img, Q), pad_to(mask, Q)
        y0, x0 = self.corner(rng, i, *mask.shape, Q)
        img, mask = img[y0:y0 + Q, x0:x0 + Q], mask[y0:y0 + Q, x0:x0 + Q]
        if Q != P:
            img = cv2.resize(img, (P, P),
                             interpolation=cv2.INTER_AREA if Q > P else cv2.INTER_LINEAR)
            # la mascara guarda un bit por lesion: no se puede interpolar
            mask = cv2.resize(mask, (P, P), interpolation=cv2.INTER_NEAREST_EXACT)
        if self.elastic and rng.random() < self.elastic['prob']:
            img, mask = elastic_deform(img, mask, rng, self.elastic['grid'], self.elastic['std'])
        # mismas transformaciones que antes: espejos, giro de 90 y brillo/contraste
        if rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.5:
            img, mask = img[::-1], mask[::-1]
        if rng.random() < 0.5:
            k = int(rng.integers(4))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        x = img.astype('float32') / 255
        if rng.random() < 0.5:
            x = np.clip(x * (1 + rng.uniform(-0.2, 0.2)) + rng.uniform(-0.2, 0.2), 0, 1)
        x = ((x - MEAN) / STD).astype('float32').transpose(2, 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(to_target(mask)))
