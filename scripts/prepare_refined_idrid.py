"""Integrar Refined IDRiD (disponible en Zenodo, sin solicitud).

Estado del release (Zenodo 17615903 + 18676805, verificado 2026-09-24):
  - Train: solo imagenes 1024 + mascaras de VASOS (unificadas train NO publicadas).
  - Test: imagenes 1024 + mascara UNIFICADA 12 clases por imagen.
  - Repo GitHub: solo codigo MATLAB, sin mascaras.

Decision de integracion (documentada):
  - NO se reemplaza el test (preserva comparabilidad del benchmark 0.43
    medido contra mascaras originales).
  - NO se extraen canales de vasos: verificacion por NCC (0.49) demostro que
    el crop ROI 1024 de Refined IDRiD NO alinea con nuestro crop full-res
    (aspect 1.27 vs 1.00) — importar vasos desalineados contaminaria el train.
  - Este script SOLO audita old-vs-new en test (evidencia documental de
    calidad de anotacion). Integracion total pendiente de: (a) publicacion de
    las unificadas de train, o (b) respuesta de autores.

Label IDs unificada (paper, Tabla 2): bg 0, retina 8, fovea 16, vessel 24,
OD 32, VH 4, EX 63, IRMA 96, HE 127, NV 166, CWS 191, MA 255.
Mapeo a nuestros canales: MA 255->0, HE 127->1, EX 63->2, CWS 191->3 (SE).

Cita: Chankhachon et al., Refined IDRiD, Data 11(2):30, 2026,
doi:10.3390/data11020030. Datos: Zenodo 10.5281/zenodo.17615903 (CC-BY 4.0).

Uso: python scripts/prepare_refined_idrid.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'data/refined_idrid')
SEG = os.path.join(ROOT, 'data/processed/seg_fullres/idrid')

# unificada -> nuestros canales [MA, HE, EX, SE]
UNIFIED2OURS = {255: 0, 127: 1, 63: 2, 191: 3}
VESSEL_ID = 24


def main():
    # Solo auditoria old-vs-new en test (ver docstring: sin reemplazo ni vasos).
    print('auditoria test (original vs refined):')
    # resumen agregado
    tot_old, tot_new, tot_inter = np.zeros(4, int), np.zeros(4, int), np.zeros(4, int)
    n = 0
    for f in sorted(os.listdir(os.path.join(SRC, 'test/Test/Labels'))):
        num = f.split('f')[0].split('_')[1]
        stem = f'IDRiD_{num}'
        u = cv2.imread(os.path.join(SRC, 'test/Test/Labels', f), cv2.IMREAD_UNCHANGED)
        p = os.path.join(SEG, 'test/masks', f'{stem}.npy')
        if not os.path.exists(p):
            continue
        ours = np.load(p)
        H, W = ours.shape[1], ours.shape[2]
        if u.shape[:2] != (H, W):
            u = cv2.resize(u, (W, H), interpolation=cv2.INTER_NEAREST)
        for uid, ch in UNIFIED2OURS.items():
            a, b = (u == uid), ours[ch] > 0
            tot_new[ch] += int(a.sum())
            tot_old[ch] += int(b.sum())
            tot_inter[ch] += int((a & b).sum())
        n += 1
    print(f'  agregado ({n} imgs) [MA,HE,EX,SE]:')
    print(f'    old   = {tot_old.tolist()}')
    print(f'    new   = {tot_new.tolist()}')
    print(f'    inter = {tot_inter.tolist()}')


if __name__ == '__main__':
    main()
