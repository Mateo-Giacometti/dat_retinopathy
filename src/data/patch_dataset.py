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
        transform: albumentations Compose(masks=False) con imagen only;
                   se aplica como transform(image=patch, mask=target_255)
                   donde target es argmax multi-clase [H,W] int64.
        n_classes: 5 (0 bg, 1 MA, 2 HE, 3 EX, 4 SE)
    """

    def __init__(self, image_pairs, patch_size=256, patches_per_image=10,
                 lesion_prob=0.70, transform=None, seed=42, n_classes=5):
        self.pairs = image_pairs
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.lesion_prob = lesion_prob
        self.transform = transform
        self.n_classes = n_classes
        self._len = len(self.pairs) * patches_per_image
        self.rng = random.Random(seed)
        # pre-cache de lesion coords por imagen (lista de [N, 2] arrays)
        self._lesion_coords = {}
        for p in self.pairs:
            m = np.load(p['mask_path'])                 # (4, H, W) uint8
            union = m.any(axis=0)                        # (H, W) bool
            pts = np.argwhere(union)
            if len(pts):
                pts = pts[:: max(1, len(pts) // 500)]   # subsample a ~500
            self._lesion_coords[p['img_path']] = pts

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
