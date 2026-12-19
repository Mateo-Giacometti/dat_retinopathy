# Segmentación de lesiones de RD con DAT: literatura y plan (2026-12-18)

Contexto: el usuario fijó que la segmentación debe usar el DAT como backbone, que es el eje
de la tesis. Hasta hoy la segmentación v2 usa EfficientNet-B2 (ver §1). Este documento junta
literatura reciente, búsqueda del 18/12, no sistemática, y propone cómo seguir. No hay código
ni entrenamientos todavía.

## 1. Por qué la segmentación terminó con EfficientNet

- **v1, agosto de 2025 (S4 en `REGISTRO_EXPERIMENTOS.md`).**
  - El DAT-Tiny con FPN, en parches de 256, empató con EfficientNet-B2 en val: 0.3767 contra
    0.3765.
  - En test perdió: 0.35 contra 0.43 de Dice.
  - Inicializar el DAT desde el clasificador también empató con ImageNet: 0.379 contra 0.377
    (`PLAN_JOINT_DAT.md`).
  - Con eso se eligió EfficientNet como "comparador SOTA". La preferencia del usuario por el
    DAT quedó como "cumplida" porque el DAT se había evaluado.
- **v2, diciembre de 2026.** Arrancó desde el mejor modelo de la v1 para corregir el protocolo y
  las métricas. Cambió la receta: parches de 512, rama de alta resolución (HR-FPN), retina a
  2048 px, EMA, AUPR y CV por ojo. **El DAT nunca se volvió a probar con esa receta.**
- **Medido el 18/12 en la RTX 4060.** El DAT-Tiny con HR-FPN funciona con parches de 512
  (batch 2, bf16): 29.6 M de parámetros, 170 ms por paso, 2.5 GB de memoria pico. EfficientNet-B2
  da 80 ms y 1.6 GB.

## 2. Qué dice la literatura reciente

**Referencia principal: HRDecoder** (Ding et al., MICCAI 2024; arXiv 2411.03976). Es la
comparación más completa en IDRiD y DDR, con AUPR por lesión y varios backbones reproducidos con
el mismo protocolo (marcados con †):

| mAUPR (MA) | IDRiD | DDR |
|---|---|---|
| HRNetv2† (CNN de alta resolución) | 66.6 (44.0) | 46.1 (24.6) |
| Swin† (transformer) | 68.0 (43.5) | 47.5 (19.5) |
| SegFormer† (transformer) | 65.8 (37.6) | 41.9 (19.9) |
| Mask2Former† | 67.8 (42.5) | 47.4 (19.0) |
| ConvNeXt† | 69.9 (46.0) | 47.1 (15.9) |
| M2MRF† (Pattern Recognition 2023) | 67.2 (46.8) | 49.1 (27.9) |
| **HRDecoder** | **71.3** (49.2) | **49.3** (24.6) |

- **En DDR, los transformers puros rinden poco en MA** (Swin, SegFormer y Mask2Former entre 19
  y 20). Los métodos que suben MA son los que preservan alta resolución: HRNet, M2MRF y
  HRDecoder. Coincide con lo que vimos: el cuello está en MA y en el detalle fino.
- **Mecánica de HRDecoder** (no agrega parámetros entrenables):
  1. Al entrenar, agranda ×2 las features del encoder, recorta cajas al azar y suma una pérdida
     Dice auxiliar sobre esos recortes, con peso 0.1.
  2. Al predecir, promedia con peso 0.5 una rama de baja resolución y una de alta, decodificada
     por ventanas.
  3. Según el material suplementario, mejora con varios backbones. Código en
     github.com/CVIU-CSU/HRDecoder, basado en MMSegmentation.
- **Protocolo distinto al nuestro.** Redimensionan IDRiD a 1440×960 y DDR a 1024×1024, y lo
  agrandan ×2. No dicen si la AUPR es agrupada por píxel ni a qué resolución se evalúa. **Sus
  números no son comparables con los nuestros** (test del sistema: DDR 0.409, IDRiD 0.625) sin
  replicar el protocolo.

**Otras líneas encontradas**

- **Transformers para lesiones de RD:** Prior-guided attention fusion transformer (Sci Rep
  2024; según una revisión de Frontiers, mAUPR de 0.390 en DDR y 0.676 en IDRiD; no pude leer
  el artículo completo). También una U-Net en cascada con transformer (IJIST 2024).
- **Resolución de entrada:** Multi-Resolution Feature Stem (arXiv 2607.08679, 2026) agrega a una
  UNet++ una pirámide en la entrada, a 1024 y 512, sobre DDR. Reporta mAP de 0.399, con un costo
  1.27 veces mayor.
- **MA en particular:**
  - SegFormer con ventana deslizante y umbral por objeto (CMBBE, 2025).
  - WDT-MD (arXiv 2511.08987, 2025): un transformer de difusión que reconstruye un fondo "sano"
    y toma el residuo como mapa de MA.
- **Atención deformable en segmentación médica:**
  - BiADATU-Net (Skin Res. Technol. 2024): bloques DAT en el encoder de una U-Net, para piel.
  - HMDA (IEEE JBHI 2024): atención deformable multiescala.
  - D-LKA Net (WACV 2024).
  - El DAT original y DAT++ (arXiv 2309.01430) reportan segmentación en ADE20K, con un repo
    oficial basado en mmsegmentation (LeapLabTHU/DAT-Segmentation).
- **Semi-supervisado con fotos sin máscara:** SSMD-UNet (Sci Rep 2023) usa EyePACS sin
  etiquetar para mejorar la segmentación en IDRiD y FGADR. Tenemos EyePACS y ya usamos EMA, que
  es la pieza del *mean teacher*.
- **Supervisión débil desde el grado o CAM:** desde Gondal et al. (2017) localiza bien por foto
  y mal por lesión. Lo reciente (TWLR, arXiv 2512.13008; SAFE, arXiv 2603.03991) no da máscaras
  de calidad comparable. Viabilidad baja para segmentar, como ya habíamos estimado.

## 3. Plan propuesto (requiere aprobación; nada corrido)

Todos los pasos usan la receta v2 y la misma CV de 5 por ojo. Cada uno se escribe en la
bitácora antes de correrlo.

| Paso | Qué cambia | Pregunta | GPU estimada |
|---|---|---|---|
| **SD0** | Encoder DAT-Tiny (ImageNet) + HR-FPN; el resto igual a E2 | ¿El DAT alcanza a la CNN con la receta v2? | piloto de tasa de aprendizaje ~3 h + CV ~6–7 h |
| SD1 | SD0, pero el encoder arranca del DAT del clasificador | ¿Un solo backbone de fondo de ojo para las dos tareas? | CV ~6–7 h |
| SD2 | SD0 + rama convolucional de alta resolución (stride 2) hacia el decoder | ¿Se recupera MA, donde los transformers fallan? | CV ~7 h |
| SD3 | SD0 + entrenamiento y predicción al estilo HRDecoder (pérdida auxiliar en recortes agrandados y fusión de dos ramas) | Lo mismo que SD2, sin parámetros nuevos | CV ~7–8 h |
| Después | Semi-supervisado con EyePACS sin máscara (*mean teacher*) | ¿Las fotos sin máscara ayudan al DAT? | mayor; diseño aparte |

**Reglas, propuestas para fijar antes de correr:**

- **Superioridad:** si el IC 95% de la diferencia queda por encima de 0, el paso se considera
  mejor.
- **No inferioridad** de SD0 contra E2: margen de −0.02 en AUPR media, a acordar con el tutor.
  Si el IC entero queda por encima de −0.02, se puede decir que el DAT no es peor que la CNN.
- SD1 a SD3 se comparan contra SD0. Así se mide qué aporta cada cambio sobre el DAT.

**Decisión pendiente con el tutor, sobre el test.** Si el sistema final de segmentación pasa a
ser un DAT, hay que evaluarlo en test. Eso sería un segundo uso, porque el 18/12 ya se evaluó
el sistema con EfficientNet. Opciones:

- Aceptar un segundo uso, registrado como tal, con el DAT elegido solo por la CV.
- Dejar el sistema actual como final y reportar el DAT solo en la CV.

Dado que la tesis es sobre el DAT, la primera opción parece la natural. Conviene fijarla antes
de ver los resultados de SD0.

## Fuentes

- HRDecoder: https://arxiv.org/abs/2411.03976 · https://papers.miccai.org/miccai-2024/390-Paper4020.html
- M2MRF: https://arxiv.org/abs/2111.00193 · https://github.com/CVIU-CSU/M2MRF-Lesion-Segmentation
- Prior-guided attention fusion transformer: https://www.nature.com/articles/s41598-024-71650-6
- Multi-Resolution Feature Stem: https://arxiv.org/abs/2607.08679
- SegFormer para MA: https://doi.org/10.1080/21681163.2025.2593926
- WDT-MD: https://arxiv.org/abs/2511.08987
- DAT++: https://arxiv.org/abs/2309.01430 · https://github.com/LeapLabTHU/DAT-Segmentation
- BiADATU-Net: https://onlinelibrary.wiley.com/doi/10.1111/srt.13783
- HMDA: https://doi.org/10.1109/jbhi.2024.3469230
- D-LKA Net: https://openaccess.thecvf.com/content/WACV2024/papers/Azad_Beyond_Self-Attention_Deformable_Large_Kernel_Attention_for_Medical_Image_Segmentation_WACV_2024_paper.pdf
- SSMD-UNet: https://www.nature.com/articles/s41598-023-36311-0
- Gondal et al. 2017: https://arxiv.org/abs/1706.09634
- TWLR: https://arxiv.org/abs/2512.13008 · SAFE: https://arxiv.org/abs/2603.03991
- U-Net en cascada con transformer (IJIST 2024): https://onlinelibrary.wiley.com/doi/10.1002/ima.23163
