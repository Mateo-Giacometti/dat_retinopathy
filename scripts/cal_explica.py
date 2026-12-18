"""Que aprendio el calibrador Dirichlet del clasificador (analisis descriptivo, sin GPU).

El calibrador es una logistica multinomial sobre los logits: z' = W z + b. Sus columnas suman 0
(forma identificable), asi que se puede leer. Se separa:
  1) la parte de "temperatura" (un factor global s sobre la identidad centrada) y el resto;
  2) los log-odds calibrados entre grados (que evidencia usa para decidir entre dos grados);
  3) su efecto en EyePACS val (donde se ajusto: dentro de muestra), Messidor-2 y APTOS
     (fuera de muestra): confianza, probabilidad media por grado y decisiones que cambian.

Uso: python scripts/cal_explica.py --out docs/registro/calibrador_explicacion.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
K = 5


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def r(x, n=4):
    return np.round(np.asarray(x, float), n).tolist()


def efecto(z, y, W, b, T):
    p0, pt, pc = softmax(z), softmax(z / T), softmax(z @ W.T + b)
    a0, ac = p0.argmax(1), pc.argmax(1)
    nll = lambda p: float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())  # noqa: E731
    out = {'n': int(len(y)), 'frecuencia_por_grado': r(np.bincount(y, minlength=K) / len(y))}
    for k, p in (('sin_calibrar', p0), ('temperatura', pt), ('dirichlet', pc)):
        a = p.argmax(1)
        out[k] = {
            'NLL': round(nll(p), 4),
            'confianza_media_top1': round(float(p.max(1).mean()), 4),
            'accuracy': round(float((a == y).mean()), 4),
            'QWK_argmax': round(float(cohen_kappa_score(y, a, weights='quadratic')), 4),
            'prob_media_por_grado': r(p.mean(0)),  # comparar con frecuencia_por_grado
            'sensibilidad_por_grado': r([(a[y == c] == c).mean() if (y == c).any() else np.nan for c in range(K)]),
            'grado2_predicho_0': round(float((a[y == 2] == 0).mean()), 4),
            # probabilidad media que recibe cada grado (columnas) segun el grado real (filas)
            'prob_media_segun_grado_real': [r(p[y == c].mean(0)) if (y == c).any() else None for c in range(K)],
        }
    cambio = a0 != ac
    T_ = np.zeros((K, K), int)
    np.add.at(T_, (a0[cambio], ac[cambio]), 1)
    out['decisiones_que_cambian'] = {
        'n': int(cambio.sum()), 'fraccion': round(float(cambio.mean()), 4),
        'de_sin_calibrar_a_dirichlet': T_.tolist(),
        'pasan_a_acierto': int((cambio & (ac == y)).sum()),
        'pasan_a_error': int((cambio & (a0 == y)).sum()),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    c = np.load(ROOT / 'checkpoints/calibration/calibrators_eyepacs_val.npz')
    W, b, T = c['dirichlet_coef'], c['dirichlet_intercept'], float(c['temperature'])
    assert np.allclose(W.sum(0), 0, atol=1e-6) and abs(b.sum()) < 1e-6  # forma identificable
    C = np.eye(K) - 1 / K  # identidad centrada: lo que hace una temperatura
    s = float((W * C).sum() / (C * C).sum())
    R = W - s * C
    rep = {
        'W': r(W), 'b': r(b), 'temperatura_ajustada': round(T, 4),
        'factor_global_s': round(s, 4), 'equivale_a_temperatura': round(1 / s, 4),
        'fraccion_norma_W_explicada_por_s': round(float(1 - (R ** 2).sum() / (W ** 2).sum()), 4),
        'resto_R': r(R),
        # log-odds calibrado entre grados i y j: (W_i - W_j) . z + (b_i - b_j)
        'log_odds': {f'{i}_vs_{j}': {'coef_sobre_logits': r(W[i] - W[j]), 'sesgo': round(float(b[i] - b[j]), 4)}
                     for i, j in ((1, 0), (2, 0), (2, 1), (3, 2), (4, 3), (4, 2))},
    }
    for f in ('eyepacs_val', 'messidor2', 'aptos'):
        z = np.load(ROOT / f'data/logits/{f}.npz')
        rep[f] = efecto(z['logits'].astype(float), z['labels'].astype(int), W, b, T)
    rep['nota'] = ('EyePACS val es donde se ajusto el calibrador (dentro de muestra); '
                   'Messidor-2 y APTOS, fuera de muestra. Descriptivo: no decide nada.')
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: rep[k] for k in ('factor_global_s', 'equivale_a_temperatura',
                                          'fraccion_norma_W_explicada_por_s', 'log_odds')}, indent=1))
    np.set_printoptions(precision=3, suppress=True)
    print('R\n', np.array(rep['resto_R']))
    for f in ('eyepacs_val', 'messidor2', 'aptos'):
        e = rep[f]
        print('==', f, e['n'], 'frec', e['frecuencia_por_grado'])
        for k in ('sin_calibrar', 'temperatura', 'dirichlet'):
            x = e[k]
            print(f'  {k:13s} NLL {x["NLL"]} conf {x["confianza_media_top1"]} acc {x["accuracy"]} QWK {x["QWK_argmax"]}'
                  f' 2->0 {x["grado2_predicho_0"]}\n      prob media {x["prob_media_por_grado"]}\n      sens {x["sensibilidad_por_grado"]}')
        d = e['decisiones_que_cambian']
        print('  cambian', d['n'], d['fraccion'], 'a acierto', d['pasan_a_acierto'], 'a error', d['pasan_a_error'])
        print('  ', np.array(d['de_sin_calibrar_a_dirichlet']).tolist())


if __name__ == '__main__':
    main()
