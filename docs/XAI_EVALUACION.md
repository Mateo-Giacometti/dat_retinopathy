# Evaluación XAI — resultados X0/X1

> Protocolo pre-registrado: `docs/XAI_PROTOCOLO.md`.
> Este documento se completa **después** de correr cada fase. No se borran resultados negativos.

## Estado

- [ ] X0 — mapas cacheados
- [ ] X0 — métricas y sanity checks
- [ ] X0 — análisis y figuras
- [ ] X1 — etapa A/B/C
- [ ] X1 — gate
- [ ] X1 — etapa D/E/F
- [ ] Revisión humana

## 1. Setup

| Item | Valor |
|---|---|
| Checkpoint | `checkpoints/dat_tiny_512/best.pt` |
| Segmentador (X1-F) | `checkpoints/seg_abl_A2/best.pt` |
| Git hash de ejecución | pendiente |
| Entorno | `dat-ret` (torch 2.13) |
| GPU | RTX 4060 8 GB |
| Seeds | mapas 42; bootstrap 2026 |

## 2. X0 — baseline

### 2.1 Cobertura de datos

| Dataset | Imágenes | Con máscara ALL | RD≥1 | Correctamente clasificadas |
|---|---:|---:|---:|---:|
| IDRiD | 81 | 81 | 57 | pendiente |
| DDR test | 225 | 225 | — | — |

### 2.2 Resultados principales

| Método | Dataset | n | EPG ↑ | Deletion AUC ↓ | Insertion AUC ↑ | ROAD ↓ | PG ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| density | IDRiD | | | | | | |
| density_cam | IDRiD | | | | | | |
| gradcam++ | IDRiD | | | | | | |
| hirescam | IDRiD | | | | | | |
| ig | IDRiD | | | | | | |
| density | DDR | | | | | | |
| density_cam | DDR | | | | | | |
| gradcam++ | DDR | | | | | | |
| hirescam | DDR | | | | | | |
| ig | DDR | | | | | | |

### 2.3 Resultados por lesión

| Método | Lesión | EPG ↑ | Dice@10% ↑ | Coverage@10% ↑ |
|---|---|---:|---:|---:|
| | MA/HE/EX/SE | | | |

### 2.4 Sanity y estabilidad

| Método | Sanity Spearman (trained vs random) ↓ | Flip Spearman ↑ | Ruido Spearman ↑ | JPEG Spearman ↑ | Runtime (s/img) ↓ |
|---|---:|---:|---:|---:|---:|
| density_cam | | | | | |
| gradcam++ | | | | | |
| ig | | | | | |

### 2.5 Lectura

- Pendiente.

## 3. X1 — Deform-CAM v2

### 3.1 Ablación

| Run | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ | PG ↑ | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| X1-0 density_cam | | | | | | |
| X1-A + gradient | | | | | | |
| X1-B + rollout | | | | | | |
| X1-C + offset | | | | | | |
| X1-D + contrastivo | | | | | | |
| X1-E + multi-escala | | | | | | |
| X1-F + consistencia | | | | | | |

### 3.2 DAS (offset field)

| Dataset | DAS_energy ↑ | DAS_ratio ↑ | DAS_MA ↑ | n |
|---|---:|---:|---:|---:|
| IDRiD | | | | |
| DDR | | | | |

### 3.3 Consistencia con segmentador

| Dataset | IoU top-10% ↑ | Energy overlap ↑ | Discrepancia ↓ |
|---|---:|---:|---:|
| IDRiD | | | |
| DDR | | | |

### 3.4 Decisión del gate

- Pendiente.

## 4. Conclusiones

- Pendiente.

## 5. Limitaciones y resultados negativos

- Pendiente.

## 6. Reproducibilidad

```bash
# Se completa con los comandos exactos ejecutados.
```
