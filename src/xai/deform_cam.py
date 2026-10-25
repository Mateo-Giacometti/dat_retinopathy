"""Deform-CAM: explicabilidad nativa del DAT a partir de los offsets
deformables y los pesos de atencion (sin gradientes ni metodos post-hoc).

El DAT v1 expone en su forward (logits, positions, references); el parche
local de `DAttentionBaseline` (flag `debug`) agrega la atencion post-softmax.
Este modulo construye, por cada bloque deformable:

  variante `density`:    splatting bilineal de la masa de atencion de cada
                         punto muestreado (pos) sobre una grilla continua
                         -> mapa de "donde mira el modelo".
  variante `density_cam`: la densidad anterior modulada por un CAM clasico
                         sobre el ultimo feature map (GAP + cls_head),
                         -> version clase-discriminativa.

Uso:
    from src.xai.deform_cam import DeformCAM
    cam = DeformCAM(model, grid_size=128)
    maps, preds = cam.heatmaps(x, target_class=None)  # dict de variantes
"""
import torch
import torch.nn.functional as F

from src.models.vendor.dat.dat_blocks import DAttentionBaseline


def _find_d_blocks(model):
    """Devuelve los modulos DAttentionBaseline del backbone en orden de profundidad."""
    blocks = []
    for stage in model.backbone.stages:
        for attn in stage.attns:
            if isinstance(attn, DAttentionBaseline):
                blocks.append(attn)
    return blocks


def _hook_cls_norm(model):
    """Hook sobre cls_norm (salida pre-GAP): ultimo feature map [B, C, H, W]."""
    captured = {}

    def hook(module, inp, out):
        captured['fmap'] = out.detach()

    handle = model.backbone.cls_norm.register_forward_hook(hook)
    return captured, handle


@torch.no_grad()
def _splat(weights, pos, G):
    """Splatting bilineal: weights [B, S] depositados en pos [B, S, 2] ([-1,1]).

    Devuelve [B, G, G].
    """
    B, S = weights.shape
    coords = (pos + 1.0) / 2.0 * (G - 1.0)          # [B, S, 2] en [0, G-1]
    coords = coords.clamp(0.0, G - 1.0)             # offsets pueden exceder [-1,1]
    x0 = coords[:, :, 1].floor().long().clamp(0, G - 2)
    y0 = coords[:, :, 0].floor().long().clamp(0, G - 2)
    fx = coords[:, :, 1] - x0.float()
    fy = coords[:, :, 0] - y0.float()

    grid = weights.new_zeros(B, G, G)
    flat = grid.view(B, -1)

    flat.scatter_add_(1, y0 * G + x0, weights * (1 - fx) * (1 - fy))
    flat.scatter_add_(1, y0 * G + (x0 + 1), weights * fx * (1 - fy))
    flat.scatter_add_(1, (y0 + 1) * G + x0, weights * (1 - fx) * fy)
    flat.scatter_add_(1, (y0 + 1) * G + (x0 + 1), weights * fx * fy)
    return grid


class DeformCAM:
    """Genera mapas Deform-CAM (variantes `density` y `density_cam`)."""

    def __init__(self, model, grid_size: int = 128,
                 block_weights: tuple = (1.0, 2.0, 3.0, 4.0)):
        self.model = model
        self.device = next(model.parameters()).device
        self.G = grid_size
        self.blocks = _find_d_blocks(model)
        self.block_weights = block_weights
        assert len(self.blocks) == len(block_weights), \
            f'{len(self.blocks)} bloques D vs {len(block_weights)} pesos'

    def _run(self, x):
        for b in self.blocks:
            b.debug = True
        self.model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            logits, positions, references = self.model(x, return_offsets=True)
        for b in self.blocks:
            b.debug = False
        # positions viene anidada por etapa con None para bloques no-D:
        # aplanar conservando solo los bloques deformables (orden = self.blocks)
        flat_positions = [p for stage in positions for p in stage if p is not None]
        return logits, flat_positions, references

    def _block_density(self, attn, pos, B):
        """Densidad de un bloque: masa de atencion por punto muestreado.

        atencion: [B*h, Q, S] con S = Hk*Wk; pos: [B, g, Hk, Wk, 2] con g
        grupos. Cada muestra s usa una posicion distinta por grupo (los grupos
        se mezclan en canales via proj_k): repartimos la masa de atencion de
        la muestra s equitativamente entre sus g posiciones.
        """
        w = attn.view(B, -1, *attn.shape[1:]).mean(dim=1).sum(dim=1)  # [B, S]
        g = pos.shape[1]
        pos_flat = pos.flatten(1, 3)                                  # [B, g*S, 2]
        w_exp = (w / g).repeat(1, g)                                  # [B, g*S]
        return _splat(w_exp.float(), pos_flat.float(), self.G)

    @torch.no_grad()
    def heatmaps(self, x, target_class=None):
        """Genera los mapas para un batch.

        Returns:
            maps: dict {'density': [B, H, W], 'density_cam': [B, H, W]},
            preds: [B] clase predicha (o target_class si se pasa).
        """
        x = x.to(self.device)
        B = x.shape[0]
        logits, positions, _ = self._run(x)
        probs = F.softmax(logits, dim=1)
        if target_class is None:
            preds = torch.argmax(probs, dim=1).cpu()
        elif isinstance(target_class, int):
            preds = torch.full((B,), int(target_class), dtype=torch.long)
        else:
            preds = torch.as_tensor(target_class, dtype=torch.long).cpu()
            if preds.numel() == 1:
                preds = preds.expand(B)

        # ---- variante density: combinacion ponderada de bloques ----
        density = None
        for block, pos in zip(self.blocks, positions):
            attn = block._last_attn            # [B*h, Q, S]
            w = self.block_weights[self.blocks.index(block)]
            d = self._block_density(attn, pos, B)
            d = d / (d.amax(dim=(1, 2), keepdim=True) + 1e-8)   # normalizar por bloque
            density = d if density is None else density + w * d
        density = density / (density.amax(dim=(1, 2), keepdim=True) + 1e-8)
        maps = {'density': F.interpolate(density[:, None], size=x.shape[-2:],
                                         mode='bilinear', align_corners=False)[:, 0]}

        # ---- variante density_cam: densidad x CAM del ultimo feature map ----
        captured, handle = _hook_cls_norm(self.model)
        self.model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            self.model(x)
        fmap = captured['fmap'].float()                       # [B, C, H, W]
        handle.remove()

        w_head = self.model.backbone.cls_head.weight           # [5, C]
        cam = None
        for i in range(B):
            c = int(preds[i])
            cam_i = torch.relu((fmap[i] * w_head[c][:, None, None]).sum(0))  # [H, W]
            cam_i = F.interpolate(cam_i[None, None], size=(self.G, self.G),
                                  mode='bilinear', align_corners=False)[0, 0]
            cam_i = cam_i / (cam_i.amax() + 1e-8)
            cam = cam_i[None] if cam is None else torch.cat([cam, cam_i[None]])
        mod = density * cam
        mod = mod / (mod.amax(dim=(1, 2), keepdim=True) + 1e-8)
        maps['density_cam'] = F.interpolate(mod[:, None], size=x.shape[-2:],
                                            mode='bilinear', align_corners=False)[:, 0]
        return maps, preds

    def heatmap(self, x, target_class=None, variant='density_cam'):
        """Mapa para una sola imagen: [H, W] en CPU."""
        maps, preds = self.heatmaps(x, target_class=target_class)
        return maps[variant][0].cpu(), preds
