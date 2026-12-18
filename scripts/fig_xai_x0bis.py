"""Figuras de X0-bis: subconjuntos, por grado y target predicho vs verdadero.

IDRiD usa el grado por contenido (Enmienda 5); DDR, los reportes originales. Barras de
error: IC 95% bootstrap de los reportes. Escribe PNG y PDF.

Uso: python scripts/fig_xai_x0bis.py --out checkpoints/dat_tiny_512/xai_v2/figs
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / 'checkpoints/dat_tiny_512'
INK, INK2, GRID = '#191919', '#666666', '#e4e4e4'
# clave: (nombre, color, marcador). Orden y color fijos en todas las figuras.
M = {'density_cam': ('Deform-CAM', '#257de0', 'o'), 'gradcam++': ('Grad-CAM++', '#f47230', 's'),
     'hirescam': ('HiResCAM', '#00b894', '^'), 'ig': ('Integrated Gradients', '#f2a600', 'D')}
NAME = {'idrid': 'IDRiD', 'ddr': 'DDR'}
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID,
                     'axes.titlesize': 11, 'axes.titlelocation': 'left', 'pdf.fonttype': 42})


def load(d, f):
    return json.loads((B / d / f).read_text())


def point(ax, x, v, color, marker):
    ax.plot([x, x], [v['lo'], v['hi']], color=color, lw=2, solid_capstyle='butt', zorder=2,
            clip_on=False)
    ax.plot(x, v['mean'], marker, color=color, ms=6.5, mec='white', mew=.7, zorder=3,
            clip_on=False)


def style(ax, ticks, labels, ylabel=None):
    ax.set_xticks(range(len(ticks)), labels)
    ax.set_xlim(-.5, len(ticks) - .5)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, handles, title, out, name, ncol=4):
    fig.suptitle(title, x=.01, ha='left', fontsize=12.5, fontweight='bold')
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.004, .95), ncol=ncol,
               frameon=False, handletextpad=.4, columnspacing=1.6)
    fig.text(.01, .008, 'Media e IC 95% (bootstrap por imagen). Si la '
             'línea no se ve, el intervalo es menor que el punto.', color=INK2, fontsize=8.5)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=200)
    plt.close(fig)


def key(color, marker, label):
    return plt.Line2D([], [], color=color, marker=marker, ms=6.5, mec='white', mew=.7,
                      lw=2, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v2/figs')
    out = ROOT / ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    new, old = load('xai_v3_idrid', 'x0_bis_report.json'), load('xai_v2', 'x0_bis_report.json')
    gt = {'idrid': load('xai_v3_idrid', 'x0_gt_report.json')['summary']['idrid']['all'],
          'ddr': load('xai_v2', 'x0_gt_report.json')['summary']['ddr']['all']}
    all81 = load('xai_v2', 'x0_report.json')['summary']['idrid']  # no usa el grado
    bis = {'idrid': new, 'ddr': old}
    methods = [key(c, m, n) for n, c, m in M.values()]

    sets = {'idrid': [('Todas', all81), ('Con grado\nconfiable', new['summary']['idrid']['all']),
                      ('Acertadas', new['summary']['idrid']['correct'])],
            'ddr': [('Con grado', old['summary']['ddr']['all']),
                    ('Acertadas', old['summary']['ddr']['correct'])]}
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 7.2), sharey='row')
    for i, (k, lab) in enumerate((('pg', 'Pointing Game'), ('epg', 'Energy Pointing Game'))):
        for j, ds in enumerate(('idrid', 'ddr')):
            for x, (_, s) in enumerate(sets[ds]):
                for q, (m, (_, c, mk)) in enumerate(M.items()):
                    point(axs[i, j], x + (q - 1.5) * .16, s[m][k], c, mk)
            style(axs[i, j], sets[ds], [f"{n}\nn = {s['ig'][k]['n']}" for n, s in sets[ds]],
                  lab if j == 0 else None)
            axs[i, j].set_title(NAME[ds])
    fig.subplots_adjust(left=.075, right=.99, top=.855, bottom=.105, hspace=.42, wspace=.06)
    save(fig, methods, 'Localización de lesiones por subconjunto', out, 'x0_bis_subsets')

    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True,
                            gridspec_kw={'width_ratios': [3, 4]})
    for j, ds in enumerate(('idrid', 'ddr')):
        g = [(k, v) for k, v in sorted(bis[ds]['per_grade'][ds].items())]
        for x, (_, v) in enumerate(g):
            for q, (m, (_, c, mk)) in enumerate(M.items()):
                point(axs[j], x + (q - 1.5) * .16, v['methods'][m]['epg'], c, mk)
        style(axs[j], g, [f"Grado {k}\nn = {v['n']}" for k, v in g],
              'Energy Pointing Game' if j == 0 else None)
        axs[j].set_title(NAME[ds])
    fig.subplots_adjust(left=.075, right=.99, top=.78, bottom=.175, wspace=.06)
    save(fig, methods, 'Localización de lesiones por grado verdadero', out, 'x0_bis_per_grade')

    two = (('Grado predicho', '#257de0', 'o'), ('Grado verdadero', '#f47230', 's'))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    for j, ds in enumerate(('idrid', 'ddr')):
        pred = bis[ds]['summary'][ds]['all']
        for x, m in enumerate(M):
            assert pred[m]['pg']['n'] == gt[ds][m]['pg']['n']   # mismas fotos en el par
            for q, s in enumerate((pred, gt[ds])):
                point(axs[j], x + (q - .5) * .22, s[m]['pg'], *two[q][1:])
        style(axs[j], list(M), [n.replace(' ', '\n') for n, _, _ in M.values()],
              'Pointing Game' if j == 0 else None)
        axs[j].set_title(f"{NAME[ds]} (n = {pred['ig']['pg']['n']})")
    fig.subplots_adjust(left=.075, right=.99, top=.78, bottom=.175, wspace=.06)
    save(fig, [key(c, m, n) for n, c, m in two],
         'Localización al explicar el grado predicho o el verdadero', out, 'x0_bis_oracle')
    print('figuras ->', out)


if __name__ == '__main__':
    main()
