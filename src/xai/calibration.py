"""Calibracion post-hoc: Temperature Scaling + reliability diagram."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaling(nn.Module):
    def __init__(self, init: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(float(init)))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=1e-3)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    """Optimiza T sobre logits de validacion (LBFGS sobre NLL)."""
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()
    scaler = TemperatureScaling(1.0)
    opt = torch.optim.LBFGS([scaler.temperature], lr=0.1, max_iter=max_iter,
                            line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(scaler(logits_t), labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(scaler.temperature.detach().item())


def plot_reliability(metrics: dict):
    """Reliability diagram a partir de metrics con bin_acc/bin_conf/bin_count."""
    bin_acc = np.array(metrics['bin_acc'], dtype=float)
    bin_conf = np.array(metrics['bin_conf'], dtype=float)
    bin_count = np.array(metrics['bin_count'], dtype=float)
    n = int(bin_count.sum()) if bin_count.sum() else 1
    ece = metrics.get('ece', 0.0)

    fig, ax = plt.subplots(figsize=(5, 5))
    # diagonal perfecta
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfectamente calibrado')
    # barras: gap = |acc - conf| ponderado
    valid = ~np.isnan(bin_acc) & ~np.isnan(bin_conf)
    if valid.any():
        # scatter con tamaño proporcional al count
        sizes = 80 + 300 * bin_count[valid] / max(bin_count[valid].max(), 1)
        ax.scatter(bin_conf[valid], bin_acc[valid], s=sizes, c='#1f77b4', alpha=0.7,
                   edgecolors='white', linewidths=0.8, label='Bins (tamaño ∝ n)')
        for i in np.where(valid)[0]:
            ax.plot([bin_conf[i], bin_conf[i]], [bin_conf[i], bin_acc[i]],
                    color='#d62728', lw=1.2, alpha=0.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel('Confianza (max prob)'); ax.set_ylabel('Accuracy')
    ax.set_title(f'Reliability diagram — ECE {ece:.4f} (n={n})')
    ax.legend(fontsize=8)
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    return fig
