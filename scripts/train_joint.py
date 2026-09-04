"""Joint Multi-tarea con máscaras REALES: DAT compartido para clasificación + segmentación.

Backbone DAT-Tiny compartido, entrenado a la vez en:
  - EyePACS 35k (512², Focal) para clasificación
  - seg_fullres 437 (256² parches, FocalDice) para segmentación

Loss = Focal(cls) + λ * (0.6*Dice + 0.4*Focal_seg)

Uso:
    python scripts/train_joint.py --config configs/joint_real.yaml
"""
import argparse
import os
import sys

import albumentations as A
import numpy as np
import torch
import yaml
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import DRDataset
from src.data.patch_dataset import PatchDataset
from src.models.losses import FocalDiceLoss, FocalLoss
from src.models.multitask import DATMultiTask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_seg_transform(patch_size=256, train=True):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2(),
        ])
    return A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    run_name = cfg.get('run_name', 'joint_real')
    out_dir = os.path.join(ROOT, 'checkpoints', run_name)
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda'
    torch.manual_seed(cfg.get('seed', 42))

    # --- datos clasificación (EyePACS 512) ---
    from src.data.transforms import get_train_transforms, get_val_transforms
    cls_train = DRDataset(cfg['data']['cls_train_csv'], cfg['data']['cls_img_dir'],
                          transform=get_train_transforms(512),
                          mask_dir=None)
    cls_val = DRDataset(cfg['data']['cls_val_csv'], cfg['data']['cls_img_dir'],
                        transform=get_val_transforms(512), mask_dir=None)

    # --- datos segmentación (parches 256 full-res) ---
    seg_root = os.path.join(ROOT, cfg['data']['seg_root'])
    seg_pairs = []
    for ds in ('ddr', 'idrid'):
        d = os.path.join(seg_root, ds, 'train')
        for f in sorted(os.listdir(os.path.join(d, 'images'))):
            if f.endswith('.jpg'):
                seg_pairs.append({'img_path': os.path.join(d, 'images', f),
                                  'mask_path': os.path.join(d, 'masks', f[:-4] + '.npy')})
    seg_train_ds = PatchDataset(seg_pairs, patch_size=256, patches_per_image=12,
                                lesion_prob=0.70,
                                transform=get_seg_transform(256, train=True))
    # val seg: 4 parches fijos por imagen (estable)
    seg_val_ds = PatchDataset(seg_pairs[:44], patch_size=256, patches_per_image=4,
                              lesion_prob=0.5,
                              transform=get_seg_transform(256, train=False))

    cls_train_loader = DataLoader(cls_train, batch_size=cfg['train']['batch_size'],
                                  shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
    cls_val_loader = DataLoader(cls_val, batch_size=cfg['train']['batch_size']*2,
                                shuffle=False, num_workers=6, pin_memory=True)
    seg_train_loader = DataLoader(seg_train_ds, batch_size=16, shuffle=True,
                                  num_workers=6, pin_memory=True, drop_last=True)
    seg_val_loader = DataLoader(seg_val_ds, batch_size=16, shuffle=False,
                                num_workers=6, pin_memory=True)

    # --- modelo ---
    model = DATMultiTask(cls_checkpoint=cfg['model']['cls_checkpoint'])
    # Reconfigurar FPN a 5 clases para segmentación real (multitask original era binario)
    # El FPN ya está en 5 clases si viene de segmenter, pero DATMultiTask usa 1 por defecto
    # Parche: recrear FPN si es necesario (el checkpoint multitask viejo tenía 1 clase)
    # Para joint real, queremos 5 clases
    if model.fpn.head[-1].out_channels == 1:
        from src.models.fpn import FPNHead
        model.fpn = FPNHead(in_channels=(96, 192, 384, 768), fpn_channels=128, n_classes=5).cuda()
    model.to(device)
    # Optimizador discriminativo: backbone bajo, heads alto
    head_params = [p for n, p in model.named_parameters() if 'fpn' in n or 'cls_head' in n]
    bb_params = [p for n, p in model.named_parameters() if p not in set(head_params)]
    optimizer = torch.optim.AdamW([
        {'params': bb_params, 'lr': cfg['train']['lr_backbone']},
        {'params': head_params, 'lr': cfg['train']['lr']},
    ], weight_decay=cfg['train'].get('weight_decay', 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['train']['epochs'])

    focal = FocalLoss(gamma=2.0)
    seg_crit = FocalDiceLoss(n_classes=5, dice_weight=0.6, focal_weight=0.4)
    seg_weight = cfg['train'].get('seg_weight', 1.0)
    writer = SummaryWriter(os.path.join(ROOT, 'runs', run_name))

    best_qwk, best_dice = -1, 0
    patience_qwk, patience_dice = 5, 8
    bad_qwk = bad_dice = 0

    from src.metrics import compute_metrics
    import torch.nn.functional as F

    for epoch in range(cfg['train']['epochs']):
        model.train()
        # Intercalar batches: por cada batch de cls, un batch de seg
        seg_iter = iter(seg_train_loader)
        losses = []
        for cls_batch in tqdm(cls_train_loader, desc=f'epoch {epoch+1}/{cfg["train"]["epochs"]}', dynamic_ncols=True):
            # Clasificación
            imgs_c, labels_c = cls_batch[0].to(device), cls_batch[1].to(device)
            # Segmentación (circular sobre seg loader)
            try:
                imgs_s, masks_s = next(seg_iter)
            except StopIteration:
                seg_iter = iter(seg_train_loader)
                imgs_s, masks_s = next(seg_iter)
            imgs_s, masks_s = imgs_s.to(device), masks_s.to(device)

            # Dos forwards con backward secuencial (mitad de VRAM vs grafo combinado)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits_c = model(imgs_c, return_seg=False)
                loss_c = focal(logits_c, labels_c)
            loss_c.backward()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, seg_p = model(imgs_s, return_seg=True)
                loss_s = seg_crit(seg_p, masks_s)
            (seg_weight * loss_s).backward()
            loss = loss_c.detach() + seg_weight * loss_s.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        # Validación
        model.eval()
        # Clasificación
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in cls_val_loader:
                imgs = batch[0].to(device)
                logits = model(imgs)
                all_probs.append(F.softmax(logits.float(), 1).cpu().numpy())
                all_labels.append(batch[1].numpy())
        y_prob = np.concatenate(all_probs); y_true = np.concatenate(all_labels)
        from sklearn.metrics import cohen_kappa_score
        qwk = float(cohen_kappa_score(y_true, y_prob.argmax(1), weights='quadratic'))
        # Segmentación (val parches)
        dices = []
        with torch.no_grad():
            for imgs, masks in seg_val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                _, seg = model(imgs, return_seg=True)
                pred = seg.argmax(1)
                for i in range(len(masks)):
                    # Dice por imagen (mDice sin fondo)
                    d_list = []
                    for c in range(1, 5):
                        p = (pred[i] == c); g = (masks[i] == c)
                        inter = (p & g).sum().item(); denom = p.sum().item() + g.sum().item()
                        d_list.append(2*inter/(denom+1e-8) if denom>0 else (1.0 if not g.any() and not p.any() else 0.0))
                    dices.append(float(np.mean(d_list)))
        mdice = float(np.mean(dices)) if dices else 0.0

        print(f'epoch {epoch+1} | loss {np.mean(losses):.4f} | QWK {qwk:.4f} | mDice {mdice:.4f}')
        writer.add_scalar('train/loss', np.mean(losses), epoch)
        writer.add_scalar('val/qwk', qwk, epoch)
        writer.add_scalar('val/mDice', mdice, epoch)

        improved = False
        if qwk > best_qwk:
            best_qwk = qwk; bad_qwk = 0; improved = True
        else:
            bad_qwk += 1
        if mdice > best_dice:
            best_dice = mdice; bad_dice = 0; improved = True
        else:
            bad_dice += 1
        if improved:
            torch.save({'model': model.state_dict(), 'config': cfg, 'epoch': epoch,
                        'qwk': qwk, 'dice': mdice}, os.path.join(out_dir, 'best.pt'))
            print(f'  -> guardado (QWK {best_qwk:.4f}, Dice {best_dice:.4f})')
        if bad_qwk >= patience_qwk and bad_dice >= patience_dice:
            print(f'early stopping (QWK {patience_qwk} y Dice {patience_dice} sin mejora)')
            break

    writer.close()
    print(f'fin. mejor QWK {best_qwk:.4f} Dice {best_dice:.4f} -> {out_dir}/best.pt')


if __name__ == '__main__':
    main()
