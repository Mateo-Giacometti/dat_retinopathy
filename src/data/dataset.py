"""Dataset de retinopatia diabetica: lee CSV (image, level) + directorio de imagenes."""
import os
import re

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class DRDataset(Dataset):
    def __init__(self, csv_path: str, img_dir: str, transform=None,
                 img_ext: str = '.jpg', subset: int = 0, seed: int = 42,
                 mask_dir: str = None, mask_ext: str = '.png'):
        df = pd.read_csv(csv_path)
        if subset and subset > 0:
            df = df.sample(n=min(subset, len(df)), random_state=seed).reset_index(drop=True)
        self.df = df
        self.img_dir = img_dir
        self.transform = transform
        self.img_ext = img_ext
        self.mask_dir = mask_dir          # si se pasa, devuelve (img, label, mask)
        self.mask_ext = mask_ext

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # el CSV puede traer la extension (p.ej. Messidor): normalizar
        name = re.sub(r'(?i)\.(jpe?g|png)$', '', str(row['image']))
        path = os.path.join(self.img_dir, name + self.img_ext)
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        label = int(row['level'])

        if self.mask_dir is not None:
            mpath = os.path.join(self.mask_dir, name + self.mask_ext)
            mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros(img.shape[:2], dtype='uint8')
            mask = (mask > 0).astype('uint8')
            if self.transform is not None:
                out = self.transform(image=img, mask=mask)
                m = out['mask']
                if torch.is_tensor(m):
                    return out['image'], label, m.float()
                return out['image'], label, torch.from_numpy(m).float()
            return img, label, torch.from_numpy(mask).float()

        if self.transform is not None:
            img = self.transform(image=img)['image']
        return img, label
