"""Cabeza FPN ligera para segmentacion de lesiones sobre el backbone DAT.

Usa los feature maps de las 4 etapas del DAT (via forward hooks):
    f1 128x128x96, f2 64x64x192, f3 32x32x384, f4 16x16x768   (@512)
Lateral 1x1 -> top-down 2x -> fusión -> logits de lesion a resolucion original.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FPNHead(nn.Module):
    def __init__(self, in_channels=(96, 192, 384, 768), fpn_channels: int = 128,
                 n_classes: int = 5):
        """FPN ligero. n_classes: 1=binario, 5=multi-clase (bg + 4 lesiones)."""
        super().__init__()
        self.n_classes = n_classes
        self.laterals = nn.ModuleList(
            [nn.Conv2d(c, fpn_channels, 1) for c in in_channels]
        )
        self.smooth = nn.ModuleList(
            [nn.Conv2d(fpn_channels, fpn_channels, 3, 1, 1) for _ in range(len(in_channels))]
        )
        self.head = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels, n_classes if n_classes > 1 else 1, 1),
        )

    def forward(self, feats):
        """feats: [f1, f2, f3, f4] en orden shallow->deep."""
        lat = [l(f) for l, f in zip(self.laterals, feats)]
        top = [lat[-1]]
        for i in range(len(lat) - 2, -1, -1):
            up = F.interpolate(top[-1], size=lat[i].shape[-2:],
                               mode='bilinear', align_corners=False)
            top.append(lat[i] + up)
        top = [s(t) for s, t in zip(self.smooth, top[::-1])]

        out = top[0]
        for t in top[1:]:
            out = out + F.interpolate(t, size=out.shape[-2:],
                                      mode='bilinear', align_corners=False)
        # upsample final a la resolucion de entrada (feats[0] es 1/4 del input)
        H, W = feats[0].shape[-2] * 4, feats[0].shape[-1] * 4
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return self.head(out)


class FeatureHooks:
    """Captura las salidas de las 4 etapas del DAT."""

    def __init__(self, backbone):
        self.outputs = {}
        self.handles = []
        for i, stage in enumerate(backbone.stages):
            handle = stage.register_forward_hook(self._make_hook(i))
            self.handles.append(handle)

    def _make_hook(self, idx):
        def hook(module, inp, out):
            # la etapa del DAT devuelve (x, positions, references)
            self.outputs[idx] = out[0] if isinstance(out, tuple) else out
        return hook

    def get(self):
        return [self.outputs[i] for i in range(4)]

    def clear(self):
        self.outputs.clear()

    def remove(self):
        for h in self.handles:
            h.remove()

class HRFPNHead(FPNHead):
    """FPN con rama de alta resolución (stride 4) y fusión residual.

    Mantiene el FPN estándar y agrega dos convoluciones 3x3 sobre f1 antes de
    la cabeza. Objetivo: preservar detalle fino para MA sin cambiar el encoder.
    """

    def __init__(self, in_channels=(96, 192, 384, 768), fpn_channels: int = 128,
                 n_classes: int = 5):
        super().__init__(in_channels=in_channels, fpn_channels=fpn_channels,
                         n_classes=n_classes)
        self.hr = nn.Sequential(
            nn.Conv2d(in_channels[0], fpn_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels, fpn_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats):
        lat = [l(f) for l, f in zip(self.laterals, feats)]
        top = [lat[-1]]
        for i in range(len(lat) - 2, -1, -1):
            up = F.interpolate(top[-1], size=lat[i].shape[-2:],
                               mode='bilinear', align_corners=False)
            top.append(lat[i] + up)
        top = [s(t) for s, t in zip(self.smooth, top[::-1])]
        out = top[0]
        for t in top[1:]:
            out = out + F.interpolate(t, size=out.shape[-2:],
                                      mode='bilinear', align_corners=False)
        out = out + self.hr(feats[0])
        H, W = feats[0].shape[-2] * 4, feats[0].shape[-1] * 4
        out = F.interpolate(out, size=(H, W), mode='bilinear',
                            align_corners=False)
        return self.head(out)
