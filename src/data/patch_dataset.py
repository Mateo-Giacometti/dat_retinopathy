"""Dataset de parches 256² extraídos on-the-fly desde imágenes full-res.

Cada __getitem__ carga una imagen full-res + su mascara multi-canal,
extrae un parche 256² (centrado en lesion con prob lesion_prob, o aleatorio)
y aplica augmentation (albumentations con mask).
"""
import os
import random

import cv2
import numpy as np
from torch.utils.data import Dataset

PATCH = 256


class PatchDataset(Dataset):
    """Patches de 4 tipos de lesion (MA, HE, EX, SE) + fondo.

    Args:
        image_pairs: lista de dicts {img_path, mask_path, inv_scale?}
                     img_path -> full-res jpg, mask_path -> (4,H,W) npy
        patch_size: 256
        lesion_prob: prob de muestrear parche centrado en lesion
        class_weights: lista [wMA,wHE,wEX,wSE] para two-stage sampling
                       (elegir clase, luego punto de ese canal). None = union
                       (comportamiento historico).
        transform: albumentations Compose(masks=False) con imagen only;
                   se aplica como transform(image=patch, mask=target_255)
                   donde target es argmax multi-clase [H,W] int64.
        n_classes: 5 (0 bg, 1 MA, 2 HE, 3 EX, 4 SE)
    """

    def __init__(self, image_pairs, patch_size=256, patches_per_image=10,
                 lesion_prob=0.70, transform=None, seed=42, n_classes=5,
                 class_weights=None, copypaste_prob=0.0):
        self.pairs = image_pairs
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.lesion_prob = lesion_prob
        self.transform = transform
        self.n_classes = n_classes
        self.rng = random.Random(seed)
        self.copypaste_prob = float(copypaste_prob)  # O5: pegar lesiones de otra imagen
        self._len = len(self.pairs) * patches_per_image
        if class_weights is not None:
            w = np.array(class_weights, dtype='float64')
            self.class_weights = w / w.sum()
        else:
            self.class_weights = None
        # pre-cache de lesion coords por imagen (lista de [N, 2] arrays)
        self._lesion_coords = {}
        # ... y por canal si hay class_weights
        self._lesion_coords_ch = {}
        for p in self.pairs:
            m = np.load(p['mask_path'])                 # (4, H, W) uint8
            union = m.any(axis=0)                        # (H, W) bool
            pts = np.argwhere(union)
            if len(pts):
                pts = pts[:: max(1, len(pts) // 500)]   # subsample a ~500
            self._lesion_coords[p['img_path']] = pts
            if self.class_weights is not None:
                chs = []
                for c in range(m.shape[0]):
                    cp = np.argwhere(m[c] > 0)
                    if len(cp):
                        cp = cp[:: max(1, len(cp) // 500)]
                    chs.append(cp)
                self._lesion_coords_ch[p['img_path']] = chs

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        pair = self.pairs[idx // self.patches_per_image]
        img = cv2.imread(pair['img_path'])
        if img is None:
            raise FileNotFoundError(pair['img_path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        masks = np.load(pair['mask_path'])              # (4, H, W)

        H, W = img.shape[:2]
        # elegir centro del parche
        lesion_pts = self._lesion_coords[pair['img_path']]
        use_ch = None
        if self.class_weights is not None:
            # two-stage: elegir clase con pesos, luego punto de ese canal
            chs = self._lesion_coords_ch[pair['img_path']]
            avail = [c for c in range(len(chs)) if len(chs[c])]
            if avail:
                w = np.array([self.class_weights[c] for c in avail])
                w = w / w.sum()
                use_ch = avail[np.searchsorted(np.cumsum(w), self.rng.random())]
                lesion_pts = chs[use_ch]
        if len(lesion_pts) and self.rng.random() < self.lesion_prob:
            y, x = lesion_pts[self.rng.randrange(len(lesion_pts))]
            yc = y + self.rng.randint(-self.patch_size // 3, self.patch_size // 3)
            xc = x + self.rng.randint(-self.patch_size // 3, self.patch_size // 3)
        else:
            yc = self.rng.randint(0, max(0, H - self.patch_size))
            xc = self.rng.randint(0, max(0, W - self.patch_size))
        y0 = int(np.clip(yc - self.patch_size // 2, 0, H - self.patch_size))
        x0 = int(np.clip(xc - self.patch_size // 2, 0, W - self.patch_size))

        patch = img[y0:y0 + self.patch_size, x0:x0 + self.patch_size]
        patch_masks = masks[:, y0:y0 + self.patch_size, x0:x0 + self.patch_size]

        # O5: copy-paste de un fragmento con lesion desde otra imagen (train)
        if self.copypaste_prob > 0 and self.rng.random() < self.copypaste_prob:
            donor = self.pairs[self.rng.randrange(len(self.pairs))]
            dpts = self._lesion_coords.get(donor['img_path'])
            if dpts is not None and len(dpts):
                dimg = cv2.imread(donor['img_path'])
                dmasks = np.load(donor['mask_path'])
                if dimg is not None:
                    dimg = cv2.cvtColor(dimg, cv2.COLOR_BGR2RGB)
                    dy, dx = dpts[self.rng.randrange(len(dpts))]
                    s = self.rng.choice([64, 96, 128])
                    s = min(s, self.patch_size)
                    dy0 = int(np.clip(dy - s // 2, 0, dimg.shape[0] - s))
                    dx0 = int(np.clip(dx - s // 2, 0, dimg.shape[1] - s))
                    py0 = self.rng.randint(0, self.patch_size - s)
                    px0 = self.rng.randint(0, self.patch_size - s)
                    patch[py0:py0 + s, px0:px0 + s] = dimg[dy0:dy0 + s, dx0:dx0 + s]
                    dm = dmasks[:, dy0:dy0 + s, dx0:dx0 + s]
                    patch_masks[:, py0:py0 + s, px0:px0 + s] = np.maximum(
                        patch_masks[:, py0:py0 + s, px0:px0 + s], dm)

        # target multi-clase: bg donde ninguna lesion
        bg = (patch_masks.sum(axis=0) == 0).astype('uint8')
        # prioridad por -lesion- donde hay solapamiento (raro): MA > HE > EX > SE
        stack = np.concatenate([bg[None], patch_masks], axis=0)  # (5, 256, 256)
        target = np.argmax(stack, axis=0).astype('uint8')

        if self.transform is not None:
            # el param `mask` de albumentations maneja uint8 [H,W] con nearest
            out = self.transform(image=patch, mask=target)
            return out['image'], out['mask']

        return patch, target
