"""Focal Loss multi-clase (Lin et al., 2017) para el desbalance de grados de RD."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """FL(pt) = -alpha_t * (1 - pt)^gamma * log(pt).

    Args:
        gamma: factor de foco (0 == CE plano).
        alpha: None, escalar, o tensor de pesos por clase [num_classes]
               (p.ej. frecuencia inversa normalizada).
    """

    def __init__(self, gamma: float = 2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        if alpha is not None and not torch.is_tensor(alpha):
            alpha = torch.tensor(alpha, dtype=torch.float32)
        self.register_buffer('alpha', alpha if torch.is_tensor(alpha) else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)  # probabilidad asignada a la clase verdadera
        loss = (1.0 - pt).pow(self.gamma) * ce
        if self.alpha is not None:
            loss = self.alpha.to(logits.device)[targets] * loss
        return loss.mean()


def class_inverse_freq_alpha(train_csv_col, num_classes: int = 5) -> torch.Tensor:
    """Alpha = frecuencia inversa normalizada a media 1 (suaviza el desbalance)."""
    counts = train_csv_col.value_counts().sort_index().values.astype('float64')
    assert len(counts) == num_classes
    inv = 1.0 / counts
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32)


class DiceLoss(nn.Module):
    """Soft Dice Loss.

    - Binario (C=1):   seg_logits [B,1,H,W], targets [B,H,W] uint8.
    - Multi-clase (C>1): seg_logits [B,C,H,W], targets [B,H,W] long -> one-hot.
    - class_weights: tensor [C] opcional para ponderar el Dice por clase (O2).
    """

    def __init__(self, smooth: float = 1.0, mode: str = 'binary',
                 class_weights=None, skip_absent: bool = False):
        super().__init__()
        self.smooth = smooth
        # v2 (L1): promedia solo las clases presentes en cada parche. Con una
        # clase ausente el Dice vale 1/(1+p): castiga casi igual pocos o muchos
        # pixeles de falsa alarma y empuja a no predecirla.
        self.skip_absent = skip_absent
        self.mode = mode  # 'binary' | 'multiclass'
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer('class_weights',
                             class_weights if torch.is_tensor(class_weights) else None)

    def forward(self, seg_logits: torch.Tensor,
                seg_targets: torch.Tensor) -> torch.Tensor:
        if self.mode == 'binary':
            # seg_logits [B,1,H,W], targets [B,H,W]
            p = torch.sigmoid(seg_logits).flatten(1)
            t = seg_targets.float().flatten(1)
            inter = (p * t).sum(1)
            denom = p.sum(1) + t.sum(1)
            dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
            return 1.0 - dice.mean()

        # multiclass: seg_logits [B,C,H,W], targets [B,H,W] long
        C = seg_logits.shape[1]
        p = torch.softmax(seg_logits, dim=1)  # [B,C,H,W]
        # ignorar fondo (0) si se quiere, pero por ahora promediar todas las clases
        # one-hot
        t = F.one_hot(seg_targets.long(), num_classes=C).permute(0, 3, 1, 2).float()
        p = p.flatten(2)  # [B,C,N]
        t = t.flatten(2)
        inter = (p * t).sum(2)
        denom = p.sum(2) + t.sum(2)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        if self.skip_absent:
            present = (t.sum(2) > 0).float()
            return ((1.0 - dice) * present).sum() / present.sum()
        per_class = 1.0 - dice.mean(0)  # [C]
        if self.class_weights is not None:
            w = self.class_weights.to(seg_logits.device)
            return (per_class * (w / w.sum() * C)).mean()
        return per_class.mean()


class FocalDiceLoss(nn.Module):
    """Combinacion Focal (multiclass) + Dice. Pesos: 0.4 Focal + 0.6 Dice
    (proporcion de Multi-Resolution Feature Stem, 2026).
    O2: focal_alpha [C] pondera el Focal por clase; dice_weights [C]
    pondera el Dice por clase."""

    def __init__(self, gamma: float = 2.0, dice_weight: float = 0.6,
                 focal_weight: float = 0.4, n_classes: int = 5,
                 focal_alpha=None, dice_weights=None, skip_absent: bool = False):
        super().__init__()
        self.dice = DiceLoss(mode='multiclass' if n_classes > 1 else 'binary',
                             class_weights=dice_weights, skip_absent=skip_absent)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.gamma = gamma
        self.n_classes = n_classes
        if focal_alpha is not None and not torch.is_tensor(focal_alpha):
            focal_alpha = torch.tensor(focal_alpha, dtype=torch.float32)
        self.register_buffer('focal_alpha',
                             focal_alpha if torch.is_tensor(focal_alpha) else None)

    def forward(self, seg_logits, seg_targets):
        dice = self.dice(seg_logits, seg_targets)
        # focal multiclass
        if self.n_classes > 1:
            ce = F.cross_entropy(seg_logits, seg_targets.long(), reduction='none')
        else:
            ce = F.binary_cross_entropy_with_logits(seg_logits[:, 0], seg_targets.float(),
                                                    reduction='none')
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma * ce)
        if self.focal_alpha is not None:
            focal = self.focal_alpha.to(seg_logits.device)[seg_targets.long()] * focal
        focal = focal.mean()
        return self.dice_weight * dice + self.focal_weight * focal
