"""Multi-tarea: DAT (clasificacion) + FPN (segmentacion de lesiones)."""
import torch
import torch.nn as nn

from .fpn import FPNHead, FeatureHooks
from .model import build_model


class DATMultiTask(nn.Module):
    """Clasificacion 5 grados + segmentacion binaria de lesiones.

    Se inicializa desde un checkpoint de clasificacion (best.pt): el backbone
    y la head de clasificacion heredan los pesos; la FPN arranca aleatoria.
    """

    def __init__(self, cls_checkpoint: str, fpn_channels: int = 128):
        super().__init__()
        ckpt = torch.load(cls_checkpoint, map_location='cpu', weights_only=False)
        cfg = ckpt['config']
        cfg['model']['img_size'] = 512

        self.classifier = build_model({**cfg['model'], 'pretrained': None})
        self.classifier.load_state_dict(ckpt['model'])
        self.backbone = self.classifier.backbone

        self.fpn = FPNHead(in_channels=(96, 192, 384, 768),
                           fpn_channels=fpn_channels)
        self.hooks = FeatureHooks(self.backbone)

    def forward(self, x, return_seg=False):
        logits = self.classifier(x)
        if not return_seg:
            return logits
        feats = self.hooks.get()
        seg = self.fpn(feats)
        self.hooks.clear()
        return logits, seg

    def train(self, mode=True):
        super().train(mode)
        # la FPN siempre en train durante el entrenamiento multi-tarea
        return self
