"""Deform-CAM v2: atención deformable clase-específica, rollout y campo de offsets.

Componentes (protocolo X1):
  A. gradient-weighted attention
  B. Deform-Rollout (propagación residual de densidades)
  C. offset field / Deformation Alignment Score
  D. mapa contrastivo (target - alternativa)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.vendor.dat.dat_blocks import DAttentionBaseline
from src.xai.deform_cam import _find_d_blocks, _splat


def _flatten_positions(positions):
    return [p for stage in positions for p in stage if p is not None]


class DeformCAMv2:
    def __init__(self, model, grid_size: int = 128, alpha: float = 0.5,
                 block_weights: tuple = (1.0, 2.0, 3.0, 4.0)):
        self.model = model
        self.device = next(model.parameters()).device
        self.G = grid_size
        self.alpha = alpha
        self.blocks = _find_d_blocks(model)
        self.block_weights = block_weights
        assert len(self.blocks) == len(block_weights)

    def _run(self, x, target_class=None, alt_class=None,
             contrast: bool = False):
        for b in self.blocks:
            b.debug = False
            b.debug_grad = True
        self.model.eval()
        with torch.enable_grad():
            logits, positions, _ = self.model(x, return_offsets=True)
            if target_class is None:
                target_class = int(logits.argmax(dim=1)[0])
            target_class = int(target_class)
            score = logits[0, target_class]
            attns = [b._last_attn for b in self.blocks]
            grads = torch.autograd.grad(
                score, attns, retain_graph=True, create_graph=False,
                allow_unused=True)
            if contrast:
                if alt_class is None:
                    p = F.softmax(logits, dim=1)[0]
                    order = torch.argsort(p, descending=True)
                    alt_class = int(order[1]) if int(order[0]) == target_class \
                        else int(order[0])
                else:
                    alt_class = int(alt_class)
                score_c = score - logits[0, alt_class]
                grads_c = torch.autograd.grad(
                    score_c, attns, retain_graph=True, create_graph=False,
                    allow_unused=True)
            else:
                alt_class = None
                grads_c = None
        for b in self.blocks:
            b.debug_grad = False
        return logits, positions, attns, grads, grads_c, target_class, alt_class

    @staticmethod
    def _weights(attn, grad, mode: str):
        B = 1
        h = attn.shape[0] // B
        a = attn.view(B, h, *attn.shape[1:])
        if grad is None:
            g = torch.zeros_like(a)
        else:
            g = grad.view_as(a)
        if mode == 'attn':
            w = a.mean(dim=1).sum(dim=1)
        elif mode == 'grad':
            w = g.clamp(min=0).mean(dim=1).sum(dim=1)
        elif mode == 'attn_grad':
            w = (a * g).clamp(min=0).mean(dim=1).sum(dim=1)
        else:
            raise ValueError(mode)
        return w

    def _density(self, w, pos, B):
        g = pos.shape[1]
        pos_flat = pos.flatten(1, 3)
        w_exp = (w / g).repeat(1, g)
        return _splat(w_exp.float(), pos_flat.float(), self.G)

    def _offset(self, attn, pos, ref, B):
        w = self._weights(attn, None, 'attn')
        disp = torch.norm(pos - ref, dim=-1)
        g = pos.shape[1]
        pos_flat = pos.flatten(1, 3)
        disp_flat = disp.flatten(1, 3)
        w_exp = (w / g).repeat(1, g)
        return _splat((w_exp * disp_flat).float(), pos_flat.float(), self.G)

    def _combine(self, densities, mode: str):
        if mode == 'uniform':
            out = sum(densities) / len(densities)
        elif mode == 'fixed':
            out = sum(w * d for w, d in zip(self.block_weights, densities))
        elif mode == 'rollout':
            out = densities[0]
            for d in densities[1:]:
                out = (1.0 - self.alpha) * out + self.alpha * d
        else:
            raise ValueError(mode)
        return out / (out.amax(dim=(1, 2), keepdim=True) + 1e-8)

    def _to_image(self, m, size):
        return F.interpolate(m[:, None], size=size, mode='bilinear',
                             align_corners=False)[:, 0]

    @torch.enable_grad()
    def heatmaps(self, x, target_class=None, alt_class=None,
                 contrast: bool = True, return_parts: bool = True):
        x = x.to(self.device)
        B = x.shape[0]
        if B != 1:
            raise ValueError('DeformCAMv2 implementado para batch=1')
        logits, positions, attns, grads, grads_c, target, alt = self._run(
            x, target_class, alt_class, contrast=contrast)
        flat_pos = _flatten_positions(positions)
        if len(flat_pos) != len(self.blocks):
            raise RuntimeError('posiciones deformables y bloques no coinciden')

        d_attn, d_grad, d_ag, d_off = [], [], [], []
        for b, pos, attn, grad in zip(self.blocks, flat_pos, attns, grads):
            d_attn.append(self._density(self._weights(attn, grad, 'attn'),
                                        pos, B))
            d_grad.append(self._density(self._weights(attn, grad, 'grad'),
                                        pos, B))
            d_ag.append(self._density(self._weights(attn, grad, 'attn_grad'),
                                      pos, B))
            d_off.append(self._offset(attn, pos, b._last_ref, B))

        maps = {}
        for name, dens in [('attn', d_attn), ('grad', d_grad),
                           ('attn_grad', d_ag), ('offset', d_off)]:
            maps[f'{name}_fixed'] = self._to_image(
                self._combine(dens, 'fixed'), x.shape[-2:])
            maps[f'{name}_uniform'] = self._to_image(
                self._combine(dens, 'uniform'), x.shape[-2:])
            maps[f'{name}_rollout'] = self._to_image(
                self._combine(dens, 'rollout'), x.shape[-2:])
        maps['density_v2'] = maps['attn_grad_rollout']
        maps['offset'] = maps['offset_fixed']
        comb = maps['density_v2'] + maps['offset']
        maps['density_v2_offset'] = comb / (comb.amax(dim=(1, 2), keepdim=True) + 1e-8)
        maps['contrast'] = None
        if contrast and grads_c is not None:
            d_c = []
            for b, pos, attn, grad in zip(self.blocks, flat_pos, attns, grads_c):
                d_c.append(self._density(
                    self._weights(attn, grad, 'attn_grad'), pos, B))
            maps['contrast'] = self._to_image(
                self._combine(d_c, 'rollout'), x.shape[-2:])
        return maps, int(target), alt
