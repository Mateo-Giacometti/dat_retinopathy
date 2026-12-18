import unittest

import numpy as np
from sklearn.metrics import cohen_kappa_score

from scripts.cls_fusion_cv import Ordinal, cv_probs, decide, multinomial, qwk


def datos(n=3000, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 3))
    s = X @ [1.5, -1.0, 0.0] + r.logistic(size=n)
    return X, np.digitize(s, [0.5, 1.5, 2.5, 4.0])


class Test(unittest.TestCase):
    def test_qwk_igual_a_sklearn(self):
        r = np.random.default_rng(1)
        y, h = r.integers(0, 5, 500), r.integers(0, 5, 500)
        self.assertAlmostEqual(qwk(y, h), cohen_kappa_score(y, h, weights='quadratic'), 10)
        w = r.integers(0, 4, 500)
        self.assertAlmostEqual(qwk(y, h, w.astype(float)), cohen_kappa_score(
            np.repeat(y, w), np.repeat(h, w), weights='quadratic'), 10)

    def test_ordinal_recupera_parametros(self):
        X, y = datos(20000)
        m = Ordinal().fit(X, y)
        np.testing.assert_allclose(m.th[4:], [1.5, -1.0, 0.0], atol=0.08)
        b = np.cumsum(np.r_[m.th[0], np.exp(m.th[1:4])])
        np.testing.assert_allclose(b, [0.5, 1.5, 2.5, 4.0], atol=0.12)
        np.testing.assert_allclose(m.predict_proba(X).sum(1), 1)

    def test_decision_minimiza_costo(self):
        self.assertEqual(decide(np.array([[.5, 0, 0, 0, .5], [.9, .1, 0, 0, 0]])).tolist(), [2, 0])

    def test_cv_sin_fuga(self):
        # etiquetas al azar, iguales dentro de cada paciente: fuera de muestra no debe haber senal
        r = np.random.default_rng(2)
        pac = np.repeat(np.arange(600), 2)
        y = np.repeat(r.integers(0, 5, 600), 2)
        X = np.repeat(r.normal(size=(600, 8)), 2, 0)
        for make in (multinomial, Ordinal):
            p = cv_probs(make, X, y, pac)
            np.testing.assert_allclose(p.sum(1), 1)
            self.assertLess(abs(qwk(y, decide(p))), 0.1)


if __name__ == '__main__':
    unittest.main()
