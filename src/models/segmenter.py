"""Encoder intercambiable + FPN para segmentacion de lesiones por parches.

Encoders soportados:
  - 'dat_tiny'          : DAT-Tiny backbone (vendorizado, window 8) + hooks FPN
  - 'efficientnet_b2'   : timm EfficientNet-B2 features_only (out_indices 1..4)

Ambos producen 4 feature maps en orden shallow->deep y comparten el mismo
FPNHead (evaluacion limpia del encoder).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fpn import FPNHead, HRFPNHead, FeatureHooks


class DATExtractor(nn.Module):
    """Wrapper DAT-Tiny que expone 4 feature maps via hooks."""

    def __init__(self, pretrained_path: str = None, img_size: int = 256,
                 window_size: int = 8):
        super().__init__()
        from .vendor.dat import DAT
        # config exacta DAT-Tiny v1 (ver configs/dat_tiny.yaml commit 797f187)
        self.backbone = DAT(
            img_size=img_size, patch_size=4, num_classes=1000,
            expansion=4, dim_stem=96, dims=[96, 192, 384, 768],
            depths=[2, 2, 6, 2], heads=[3, 6, 12, 24],
            window_sizes=[window_size] * 4,
            stage_spec=[['L', 'S'], ['L', 'S'], ['L', 'D', 'L', 'D', 'L', 'D'], ['L', 'D']],
            groups=[-1, -1, 3, 6], use_pes=[False, False, True, True],
            strides=[-1, -1, 1, 1], offset_range_factor=[-1, -1, 2, 2],
            drop_path_rate=0.2,
        )
        if pretrained_path:
            sd = torch.load(pretrained_path, map_location='cpu', weights_only=False)
            if isinstance(sd, dict) and 'model' in sd:
                sd = sd['model']
            # filtrar cls_head y tablas de posicion dependientes de window_size
            # (window 7→8 cambia relative_position_bias_table de 169→225 filas)
            skip = ('cls_head', 'relative_position_bias_table',
                    'relative_position_index', 'rpe_table', 'attn_mask')
            sd = {k: v for k, v in sd.items()
                  if not any(s in k for s in skip)}
            self.backbone.load_state_dict(sd, strict=False)
        self.hooks = FeatureHooks(self.backbone)
        self.out_channels = (96, 192, 384, 768)

    def forward(self, x):
        _ = self.backbone(x)  # hooks capturan (x, positions, refs) -> x
        feats = self.hooks.get()
        self.hooks.clear()
        return feats


class EffNetExtractor(nn.Module):
    """EfficientNet-BN via timm features_only (O3: B4)."""

    def __init__(self, model_name: str = 'efficientnet_b2', pretrained: bool = True):
        super().__init__()
        import timm
        # out_indices 1..4 -> strides 4,8,16,32 (saltea el stem stride 2)
        self.enc = timm.create_model(
            model_name, pretrained=pretrained,
            features_only=True, out_indices=(1, 2, 3, 4),
        )
        # canales stride 4,8,16,32 (out_indices 1..4)
        self.out_channels = tuple(self.enc.feature_info[i + 1]['num_chs'] for i in range(4))

    def forward(self, x):
        return self.enc(x)


class Segmenter(nn.Module):
    """Segmentador: Encoder (DAT | EfficientNet) + FPNHead.

    Args:
        encoder: 'dat_tiny' | 'efficientnet_b2'
        n_classes: 5 (bg, MA, HE, EX, SE) | 2 (bg vs lesion)
        fpn_channels: ancho del FPN
        dat_pretrained: path a pesos ImageNet del DAT (solo si encoder=dat_tiny)
    """

    def __init__(self, encoder: str = 'dat_tiny', n_classes: int = 5,
                 fpn_channels: int = 128, dat_pretrained: str = None,
                 decoder: str = 'fpn'):
        super().__init__()
        if encoder == 'dat_tiny':
            self.encoder = DATExtractor(pretrained_path=dat_pretrained)
        elif encoder.startswith('efficientnet_'):
            self.encoder = EffNetExtractor(model_name=encoder, pretrained=True)
        else:
            raise ValueError(f'encoder desconocido: {encoder}')
        head_cls = HRFPNHead if decoder == 'hrfpn' else FPNHead
        self.fpn = head_cls(in_channels=self.encoder.out_channels,
                            fpn_channels=fpn_channels, n_classes=n_classes)
        self.encoder_name = encoder

    def forward(self, x):
        feats = self.encoder(x)
        return self.fpn(feats)
