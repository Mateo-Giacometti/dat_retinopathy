"""python -m unittest tests.test_seg_v2"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src.data.seg_v2 import (PatchDatasetV2, crop_fov, elastic_deform, pack_masks,  # noqa: E501
                             to_target, unpack_masks)
from src.models.losses import DiceLoss
from src.seg_metrics import (aupr, bin_of, bin_to_prob, dice_at, fit_bins, image_hist,
                             per_image, predict)


class Recorte(unittest.TestCase):
    def test_fov_descentrado_rectangular(self):
        img = np.zeros((600, 1000, 3), 'uint8')
        cv2.circle(img, (700, 300), 200, (90, 90, 90), -1)
        img[5, 5] = 255  # ruido suelto: no debe agrandar la caja
        x0, y0, x1, y1 = crop_fov(img, pad_frac=0)
        for a, b in zip((x0, y0, x1, y1), (500, 100, 901, 501)):
            self.assertAlmostEqual(a, b, delta=3)

    def test_mascaras_ida_y_vuelta(self):
        m = np.random.default_rng(0).integers(0, 2, (4, 30, 40)).astype('uint8')
        p = pack_masks(m)
        self.assertTrue((unpack_masks(p) == m).all())
        ref = np.argmax(np.concatenate([(m.sum(0) == 0)[None], m]), 0)
        self.assertTrue((to_target(p) == ref).all())


class Metricas(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1)
        self.g = (r.random((3, 4, 64, 64)) < 0.1).astype('uint8')
        z = r.normal(-3, 2, self.g.shape) + 3 * self.g
        self.p = (1 / (1 + np.exp(-z))).astype('float32')
        self.H = np.stack([image_hist(
            torch.from_numpy(np.concatenate([p[:1], p])), torch.from_numpy(pack_masks(g))).numpy()
            for p, g in zip(self.p, self.g)])

    def test_aupr_igual_a_sklearn(self):
        for c in range(4):
            ref = average_precision_score(self.g[:, c].ravel(), self.p[:, c].ravel())
            self.assertAlmostEqual(aupr(self.H.sum(0))[c], ref, places=2)

    def test_dice_umbral_coincide_con_pixeles(self):
        b = fit_bins(self.H)
        d, _ = per_image(self.H, b)
        for c in range(4):
            m = (bin_of(self.p[:, c]) >= int(b[c])).numpy()
            g = self.g[:, c] > 0
            self.assertAlmostEqual(dice_at(self.H, b)[c], 2 * (m & g).sum() / (m.sum() + g.sum()))
            self.assertAlmostEqual(d[c], np.mean([2 * (x & y).sum() / (x.sum() + y.sum())
                                                  for x, y in zip(m, g)]))
            self.assertLess(abs((self.p[:, c] >= bin_to_prob(b[c])).mean() - m.mean()), 1e-3)

    def test_prediccion_perfecta_y_nula(self):
        g = torch.from_numpy(self.g[0]).float()
        m = torch.from_numpy(pack_masks(self.g[0]))
        H = image_hist(torch.cat([g[:1], g]), m).numpy()
        np.testing.assert_allclose(aupr(H), 1)
        H0 = image_hist(torch.zeros(5, 64, 64), m).numpy()
        np.testing.assert_allclose(aupr(H0), self.g[0].mean((1, 2)), rtol=1e-6)

    def test_ventana_cubre_toda_la_imagen(self):
        class Id(torch.nn.Module):  # logits = funcion puntual de la entrada
            def __init__(s):
                super().__init__()
                s.w = torch.nn.Parameter(torch.ones(1))

            def forward(s, x):
                return torch.cat([x, x[:, :2] * 2], 1) * s.w
        img = np.random.default_rng(0).integers(0, 255, (150, 211, 3)).astype('uint8')
        a = predict(Id(), img, patch=64, stride=40, tta=True)
        b = predict(Id(), img, patch=211, stride=211)
        self.assertEqual(a.shape, (5, 150, 211))
        self.assertLess(float((a - b).abs().max()), 2e-2)


    def test_ancho_comun_vuelve_a_la_resolucion_original(self):
        class Brillo(torch.nn.Module):  # clase 1 = zona clara
            def __init__(s):
                super().__init__()
                s.w = torch.nn.Parameter(torch.ones(1))

            def forward(s, x):
                z = x[:, :1] * s.w
                return torch.cat([-4 * z, 4 * z, z * 0 - 9, z * 0 - 9, z * 0 - 9], 1)
        for lado in (128, 400):  # achicando y agrandando
            img = np.zeros((200, 260, 3), 'uint8')
            cv2.circle(img, (180, 70), 30, (255, 255, 255), -1)
            p = predict(Brillo(), img, patch=64, stride=40, size=lado)
            self.assertEqual(p.shape, (5, 200, 260))
            self.assertLess(((p[1] > 0.5).cpu().numpy() != (img[..., 0] > 0)).mean(), 0.01)


class Parches(unittest.TestCase):
    def test_reproducible_distinto_por_epoca_y_fondo_completo(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cv2.imwrite(str(t / 'a.jpg'), np.random.default_rng(0).integers(0, 255, (300, 400, 3)))
            m = np.zeros((300, 400), 'uint8')
            m[100:110, 50:60] = 2
            cv2.imwrite(str(t / 'a.png'), m)
            it = [{'img': t / 'a.jpg', 'mask': t / 'a.png'}]
            d, e = PatchDatasetV2(it, 128, 8), PatchDatasetV2(it, 128, 8)
            self.assertTrue(torch.equal(d[3][0], e[3][0]))
            e.set_epoch(1)
            self.assertFalse(torch.equal(d[3][0], e[3][0]))
            x, y = d[0]
            self.assertEqual((x.shape, y.shape), ((3, 128, 128), (128, 128)))
            d.lesion_prob = 0
            r = np.random.default_rng(0)
            c = np.array([d.corner(r, 0, 300, 400, 128) for _ in range(4000)])
            self.assertEqual(c.min(0).tolist(), [0, 0])
            self.assertEqual(c.max(0).tolist(), [172, 272])

    def test_zoom_mantiene_imagen_y_mascara_alineadas(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            m = np.zeros((600, 800), 'uint8')
            cv2.circle(m, (400, 300), 40, 1, -1)
            cv2.imwrite(str(t / 'a.png'), m)
            cv2.imwrite(str(t / 'b.png'), cv2.merge([m * 255] * 3))
            it = [{'img': t / 'b.png', 'mask': t / 'a.png'}]
            area = {}
            for z in (0.5, 1.0, 2.0):
                d = PatchDatasetV2(it, 256, 8, lesion_prob=1,
                                   scale_aug={'prob': 1, 'min': z, 'max': z})
                a = []
                for k in range(8):
                    x, y = d[k]
                    self.assertEqual((x.shape, y.shape), ((3, 256, 256), (256, 256)))
                    v = x[0] > (x[0].min() + x[0].max()) / 2
                    if (y == 1).any():
                        self.assertLess(float((v != (y == 1)).float().mean()), 0.01)
                    a.append(int((y == 1).sum()))
                area[z] = max(a)
            self.assertAlmostEqual(area[2.0] / area[1.0], 4, delta=0.4)
            self.assertAlmostEqual(area[0.5] / area[1.0], 0.25, delta=0.03)

    def test_ancho_comun_iguala_el_tamano(self):
        with tempfile.TemporaryDirectory() as t:
            t, a = Path(t), []
            for k in (1, 2):  # la misma retina fotografiada a dos resoluciones
                m = np.zeros((400 * k, 500 * k), 'uint8')
                cv2.circle(m, (250 * k, 200 * k), 30 * k, 1, -1)
                cv2.imwrite(str(t / f'{k}.png'), m)
                cv2.imwrite(str(t / f'{k}i.png'), cv2.merge([m * 255] * 3))
                d = PatchDatasetV2([{'img': t / f'{k}i.png', 'mask': t / f'{k}.png'}],
                                   256, 8, lesion_prob=1, fov_size=750)
                a.append(max(int((d[i][1] == 1).sum()) for i in range(8)))
            self.assertAlmostEqual(a[0] / a[1], 1, delta=0.04)
            self.assertAlmostEqual(a[0] / (np.pi * 45 ** 2), 1, delta=0.05)


class Elastica(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        # parche del tamano real (512): ahi el desvio de 10 px estira ~6%
        self.img = rng.integers(0, 255, (512, 512, 3), dtype='uint8')
        self.m = np.zeros((512, 512), 'uint8')
        cv2.circle(self.m, (150, 160), 5, 1, -1)   # MA de ~10 px
        cv2.circle(self.m, (350, 330), 40, 2, -1)  # HE
        self.m[340:360, 340:360] |= 4              # EX superpuesto con HE

    def test_desvio_cero_no_cambia(self):
        i, m = elastic_deform(self.img, self.m, np.random.default_rng(1), 4, 0.0)
        self.assertTrue((i == self.img).all() and (m == self.m).all())

    def test_mascara_valida_y_lesiones_conservadas(self):
        i, m = elastic_deform(self.img, self.m, np.random.default_rng(1), 4, 10.0)
        self.assertEqual(i.shape, self.img.shape)
        self.assertEqual(i.dtype, self.img.dtype)
        self.assertTrue(set(np.unique(m)) <= set(np.unique(self.m)))  # sin bits inventados
        for b in (1, 2, 4):  # cada lesion sigue presente y con area parecida
            a0, a1 = int(((self.m & b) > 0).sum()), int(((m & b) > 0).sum())
            self.assertGreater(a1, 0.6 * a0)
            self.assertLess(a1, 1.6 * a0)

    def test_sin_configurar_no_cambia_el_muestreo(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cv2.imwrite(str(t / 'm.png'), self.m)
            cv2.imwrite(str(t / 'i.png'), self.img)
            it = [{'img': t / 'i.png', 'mask': t / 'm.png'}]
            a, b = PatchDatasetV2(it, 64, 4), PatchDatasetV2(it, 64, 4, elastic=None)
            c = PatchDatasetV2(it, 64, 4, elastic={'prob': 1.0, 'grid': 4, 'std': 10.0})
            self.assertTrue(all((a[k][0] == b[k][0]).all() for k in range(4)))
            self.assertFalse(all((a[k][0] == c[k][0]).all() for k in range(4)))


class Perdida(unittest.TestCase):
    def test_dice_solo_presentes(self):
        y = torch.zeros(2, 16, 16, dtype=torch.long)
        y[0, :4, :4] = 1  # clase 1 solo en el primer parche; 2, 3 y 4 ausentes
        z = torch.full((2, 5, 16, 16), -20.0)
        z.scatter_(1, y[:, None], 20.0)
        f = z.clone()
        f[1, :, :3, :3] = -20.0
        f[1, 2, :3, :3] = 20.0  # 9 pixeles de falsa alarma de una clase ausente
        old, new = DiceLoss(mode='multiclass'), DiceLoss(mode='multiclass', skip_absent=True)
        self.assertAlmostEqual(float(new(z, y)), 0, places=4)
        self.assertAlmostEqual(float(old(f, y)), 0.1 * 0.9, delta=0.005)  # 1 - 1/(1+9)
        self.assertLess(float(new(f, y)), 0.01)  # solo cuenta el fondo perdido


CLS = Path(__file__).resolve().parents[1] / 'checkpoints/dat_tiny_512/best.pt'
IMN = Path(__file__).resolve().parents[1] / 'checkpoints/pretrained/dat_tiny_in1k_224.pth'


@unittest.skipUnless(CLS.exists() and IMN.exists(), 'faltan los pesos del DAT')
class EncoderDAT(unittest.TestCase):
    """SD: el encoder del segmentador arranca del DAT del clasificador (BITACORA_SEG_V2.md)."""

    def test_carga_el_clasificador_completo(self):
        from src.models.segmenter import Segmenter
        m = Segmenter(encoder='dat_tiny', decoder='hrfpn', dat_pretrained=str(CLS), dat_img_size=512)
        own = m.encoder.backbone.state_dict()
        self.assertEqual(m.encoder.n_loaded, sum(1 for k in own if 'cls_head' not in k))
        sd = torch.load(CLS, map_location='cpu', weights_only=False)['model']
        for k in ('patch_proj.0.weight', 'stages.2.attns.1.rpe_table', 'stages.3.mlps.1.linear1.0.weight'):
            if k in own:
                self.assertTrue(torch.equal(own[k], sd['backbone.' + k]), k)
        self.assertTrue(torch.equal(own['patch_proj.0.weight'], sd['backbone.patch_proj.0.weight']))

    def test_imagenet_igual_que_antes(self):
        """ImageNet (224, ventana 7) a 256: los mismos 195 pesos que el criterio anterior por nombre."""
        from src.models.segmenter import DATExtractor
        self.assertEqual(DATExtractor(pretrained_path=str(IMN)).n_loaded, 195)

    def test_falla_si_no_carga(self):
        from src.models.segmenter import DATExtractor
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'otro.pt'
            torch.save({'model': {'x.weight': torch.zeros(1)}}, f)
            with self.assertRaises(RuntimeError):
                DATExtractor(pretrained_path=str(f))

    def test_salida_parche_512(self):
        from src.models.segmenter import Segmenter
        m = Segmenter(encoder='dat_tiny', decoder='hrfpn', dat_img_size=512).eval()
        with torch.no_grad():
            self.assertEqual(tuple(m(torch.zeros(1, 3, 512, 512)).shape), (1, 5, 512, 512))


if __name__ == '__main__':
    unittest.main()
