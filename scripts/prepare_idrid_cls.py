"""Prepara IDRiD disease grading para fine-tune del clasificador.

Split oficial: 413 train / 103 test. Train y test tienen nombres repetidos,
por eso se guardan en directorios separados y nunca se concatenan.
"""
from __future__ import annotations

import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from preprocess import process_one  # noqa: E402

GRAD = ROOT / 'data/idrid/B. Disease Grading'
OUT_ROOT = ROOT / 'data/processed/idrid_cls_512'
SPLITS = ROOT / 'data/splits'
SIZE = 512


def load_labels(csv_path, split):
    df = pd.read_csv(csv_path)
    df = df[['Image name', 'Retinopathy grade']].copy()
    df.columns = ['image', 'level']
    df['image'] = df['image'].astype(str).str.strip()
    df['level'] = df['level'].astype(int)
    if not df['level'].between(0, 4).all():
        raise ValueError(f'{split}: grados fuera de 0..4')
    if df['image'].duplicated().any():
        raise ValueError(f'{split}: IDs duplicados')
    return df.reset_index(drop=True)


def process_split(df, split):
    src = GRAD / '1. Original Images' / (
        'a. Training Set' if split == 'train' else 'b. Testing Set')
    dst = OUT_ROOT / split
    dst.mkdir(parents=True, exist_ok=True)
    fn = partial(process_one, img_dir=str(src), in_ext='.jpg',
                 out_dir=str(dst), size=SIZE)
    with Pool(12) as pool:
        failed = [r for r in tqdm(pool.imap_unordered(
            fn, df['image'].tolist(), chunksize=16),
            total=len(df), desc=f'preprocess {split}') if r]
    if failed:
        raise RuntimeError(f'{split}: fallaron {len(failed)} imágenes: {failed[:5]}')
    missing = [n for n in df['image']
               if not (dst / f'{n}.jpg').exists()]
    if missing:
        raise RuntimeError(f'{split}: faltan {missing[:5]}')
    print(f'{split}: {len(df)} imágenes -> {dst}')


def main():
    SPLITS.mkdir(parents=True, exist_ok=True)
    train = load_labels(GRAD / '2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv',
                        'train')
    test = load_labels(GRAD / '2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv',
                       'test')
    print('train', len(train), train['level'].value_counts().sort_index().to_dict())
    print('test ', len(test), test['level'].value_counts().sort_index().to_dict())

    process_split(train, 'train')
    process_split(test, 'test')

    train.to_csv(SPLITS / 'idrid_cls_train.csv', index=False)
    test.to_csv(SPLITS / 'idrid_cls_test.csv', index=False)

    folds = train.copy()
    folds['fold'] = -1
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (_, val_idx) in enumerate(skf.split(folds, folds['level'])):
        folds.loc[val_idx, 'fold'] = k
    if (folds['fold'] < 0).any():
        raise RuntimeError('folds incompletos')
    folds.to_csv(SPLITS / 'idrid_cls_folds.csv', index=False)

    fold_dir = SPLITS / 'idrid_cls_folds'
    fold_dir.mkdir(exist_ok=True)
    for k in range(5):
        tr = folds[folds['fold'] != k][['image', 'level']]
        va = folds[folds['fold'] == k][['image', 'level']]
        tr.to_csv(fold_dir / f'fold{k}_train.csv', index=False)
        va.to_csv(fold_dir / f'fold{k}_val.csv', index=False)
        print(f'fold {k}: train {len(tr)} / val {len(va)} '
              f'val dist {va["level"].value_counts().sort_index().to_dict()}')

    print('OK -> data/splits/idrid_cls_{train,test,folds}.csv')


if __name__ == '__main__':
    main()
