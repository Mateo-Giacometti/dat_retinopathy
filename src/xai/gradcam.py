"""Metodos post-hoc de referencia para comparar contra Deform-CAM:

  - Grad-CAM++ (Chattopadhyay et al., 2018) sobre el ultimo feature map.
  - Integrated Gradients (Sundararajan et al., 2017) via Captum.

El feature map usado es la salida de `cls_norm` (pre-GAP) del backbone DAT.
"""
import torch
import torch.nn.functional as F


def _hook_cls_norm(model):
    captured = {}

    def hook(module, inp, out):
        captured['fmap'] = out

    handle = model.backbone.cls_norm.register_forward_hook(hook)
    return captured, handle


@torch.enable_grad()
def gradcam_plus_plus(model, x, target_class=None):
    """Grad-CAM++: [H, W] del batch (B=1 tipicamente).

    Formula (pooling por canal):
        alpha = grad^2 / (2*grad^2 + sum(A * grad^3))      # por canal, espacial
        w_c   = sum(alpha * relu(grad))                     # por canal
        cam   = relu(sum_c w_c * A_c)                       # mapa
    """
    x = x.clone().requires_grad_(True)
    captured, handle = _hook_cls_norm(model)
    model.eval()

    logits = model(x)
    if target_class is None:
        target_class = int(logits.argmax(dim=1)[0])
    score = logits[0, target_class]

    fmap = captured['fmap']                          # [1, C, H, W] (en grafo)
    grads = torch.autograd.grad(score, fmap)[0]      # [1, C, H, W]
    handle.remove()

    A = fmap[0]                                      # [C, H, W]
    G = grads[0]                                     # [C, H, W]
    grads2 = G * G
    grads3 = grads2 * G
    denom = 2 * grads2 + (A * grads3).sum(dim=(1, 2), keepdim=True) + 1e-8
    alpha = grads2 / denom                           # [C, H, W]
    w = (alpha * torch.relu(G)).sum(dim=(1, 2))      # [C]
    cam = torch.relu((w[:, None, None] * A).sum(dim=0))  # [H, W]

    cam = F.interpolate(cam[None, None], size=x.shape[-2:],
                        mode='bilinear', align_corners=False)[0, 0]
    cam = cam / (cam.amax() + 1e-8)
    return cam.detach().cpu(), target_class


@torch.enable_grad()
def hirescam(model, x, target_class=None):
    """HiResCAM: producto elemento a elemento entre gradiente y feature map."""
    x = x.clone().requires_grad_(True)
    captured, handle = _hook_cls_norm(model)
    model.eval()

    logits = model(x)
    if target_class is None:
        target_class = int(logits.argmax(dim=1)[0])
    score = logits[0, target_class]

    fmap = captured['fmap'][0]                        # [C, H, W]
    grads = torch.autograd.grad(score, captured['fmap'])[0][0]
    handle.remove()

    cam = torch.relu((grads * fmap).sum(dim=0))
    cam = F.interpolate(cam[None, None], size=x.shape[-2:],
                        mode='bilinear', align_corners=False)[0, 0]
    cam = cam / (cam.amax() + 1e-8)
    return cam.detach().cpu(), target_class


def integrated_gradients(model, x, target_class=None, steps: int = 50):
    """Integrated Gradients con baseline cero (imagen normalizada)."""
    from captum.attr import IntegratedGradients

    model.eval()
    if target_class is None:
        with torch.no_grad():
            target_class = int(model(x).argmax(dim=1)[0])

    ig = IntegratedGradients(model)
    # internal_batch_size=1: procesar cada paso de interpolacion secuencialmente
    # (por defecto Captum arma UN batch con los n_steps -> OOM en 512px)
    attr = ig.attribute(x.requires_grad_(True), target=target_class,
                        n_steps=steps, internal_batch_size=1)
    # atribucion [1, C, H, W] -> mapa de saliencia (norma sobre canales)
    sal = attr.abs().sum(dim=1)[0]                              # [H, W]
    sal = F.interpolate(sal[None, None], size=x.shape[-2:],
                        mode='bilinear', align_corners=False)[0, 0]
    sal = (sal - sal.min()) / (sal.amax() - sal.min() + 1e-8)
    return sal.detach().cpu(), target_class
