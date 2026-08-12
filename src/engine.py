"""Loops de entrenamiento y evaluacion con AMP bf16 y gradient accumulation.

Soporta dos modos:
  - clasificacion pura:  batch (img, label), loss = criterio(logits, label)
  - multi-tarea:         batch (img, label, mask), model(x) -> (logits, seg)
                         loss = cls_loss + seg_weight * dice(seg, mask)
"""
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .metrics import compute_metrics


def _compute_loss(model, criterion, dice_criterion, imgs, labels, masks,
                  seg_weight):
    if masks is None:
        logits = model(imgs)
        return criterion(logits, labels), None
    logits, seg = model(imgs, return_seg=True)
    cls_loss = criterion(logits, labels)
    dice_loss = dice_criterion(seg, masks)
    return cls_loss + seg_weight * dice_loss, dice_loss.detach()


def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None,
                    accum_steps: int = 1, amp: bool = True, epoch: int = 0,
                    num_epochs: int = 0, logger=None, dice_criterion=None,
                    seg_weight: float = 1.0):
    model.train()
    running_loss, n_seen = 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=f'epoch {epoch + 1}/{num_epochs} [train]', dynamic_ncols=True)
    for step, batch in enumerate(pbar):
        imgs = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        masks = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            loss, _ = _compute_loss(model, criterion, dice_criterion, imgs,
                                    labels, masks, seg_weight)
            loss = loss / accum_steps

        loss.backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        bs = imgs.size(0)
        running_loss += loss.item() * accum_steps * bs
        n_seen += bs
        pbar.set_postfix(loss=f'{running_loss / max(n_seen, 1):.4f}')

    return running_loss / max(n_seen, 1)


@torch.no_grad()
def evaluate(model, loader, device, amp: bool = True, desc: str = '[eval]',
             return_seg=False):
    """Devuelve metrics de clasificacion (+ dice de segmentacion si hay masks)."""
    model.eval()
    all_probs, all_labels, all_dice = [], [], []

    for batch in tqdm(loader, desc=desc, dynamic_ncols=True):
        imgs = batch[0].to(device, non_blocking=True)
        labels = batch[1]
        masks = batch[2] if len(batch) > 2 else None
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            if masks is not None:
                logits, seg = model(imgs, return_seg=True)
                seg_prob = torch.sigmoid(seg.float())
                for i in range(len(masks)):
                    pred = (seg_prob[i, 0] > 0.5).float()
                    gt = masks[i].float().to(device)
                    inter = (pred * gt).sum()
                    denom = pred.sum() + gt.sum()
                    all_dice.append((2 * inter / (denom + 1e-8)).item())
            else:
                logits = model(imgs)
        probs = F.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    metrics = compute_metrics(y_true, y_prob, num_classes=y_prob.shape[1])
    metrics['y_true'] = y_true
    metrics['y_prob'] = y_prob
    if all_dice:
        metrics['dice_seg'] = float(np.mean(all_dice))
    return metrics
