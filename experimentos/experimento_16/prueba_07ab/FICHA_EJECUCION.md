# Ficha de ejecución / Run sheet — Forja 16, prueba 7 AB

16–17/11/2026 · Revisión / review: 02/01/2027 · Adri y Ayo · CC0, en la medida permitida por la ley / to the extent permitted by law.

Referencia común / Shared reference: [entorno Z6](../../ENTORNO_Z6.md). Los datos de la ejecución prevalecen / run records take precedence.

| Campo / Field | Dato y alcance / Data and scope |
|---|---|
| Campaña / Run ID | `20261116T215553299151Z-63739a7a`, RUN_START seq 2: 2026-11-16T21:59:39.998547Z. |
| Fuente asociada / Associated source | [Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py](../../../forja/historico/forja16/prueba_07ab/Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py), SHA-256 `16a1731770ce66f6002836d3c530eb9b1d2051bbfa182e28c268ea5fedb16542`. Nombre en el comando de lanzamiento, huella de la fuente ejecutada no acreditada / launch names it, executed-source hash not established. |
| Modelo base / Base model | Dolphin 3.0 Llama 3.1 8B FP32, 8.030.277.632 parámetros, 291 tensores; hash maestro registrado / reported master hash `3a123c479091b3dc820c7be937c925aa33557d163cfbefc474eb5bbffdc56d03`; config SHA-256 `8af985b2586079c73d6db18963415c09f5ad2ede36b0622d5e33d707d740afe3`. |
| Cimiento / Foundation | SHA-256 `9ae0288461948eb205fffade6429f98ad222d82448ad31c37c7390c239ccafc2`, 193.858 bytes; no se acredita identidad con la copia pública anonimizada / identity with public anonymized copy unestablished. |
| Hardware y arranque / Hardware and launch | Z6: 48 núcleos físicos/96 lógicos, RAM total 187,578125 GiB según Acogida; `taskset -c 0-45 numactl --interleave=all`, entorno `eunoia_qwen35_venv`. Fuente declara 46 hilos por defecto sobre ese hardware y 1 interop ([línea](../../../forja/historico/forja16/prueba_07ab/Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py#L2580)); efectivos y frecuencia no medidos aquí / actual threads and clock unverified. |
| Software / Software | Acogida detecta torch, transformers, datasets y psutil; versiones exactas desconocidas / detected; exact versions unknown. |
| Geometría / Geometry | 4 bloques ordenados de 13.312 posiciones físicas; activos 13.233/13.178/13.202/13.136; padding 79/134/110/176. Total 52.749 activos, 499 padding / four ordered blocks, 13,312 physical positions each, 52,749 active, 499 padding. |
| Batch y actualización / Batch and update | Fuente asociada: batch 1, acumulación 1, clipping off, weight decay 0 ([configuración](../../../forja/historico/forja16/prueba_07ab/Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py#L4081-L4088)); log declara actualizador directo FP32, 291 LR individuales, m/v/eps ausentes, 4 updates/época, LR inicial 0.001. |
| LR real / Recorded LR | min/mediana/max U1: 0.000721995 / 0.001 / 0.001121176; U20: 0.000771549 / 0.001434537 / 0.002447378. No equivale al LR escalar de referencia / not the scalar reference LR. |
| Semilla / Seed | Semilla de entrenamiento no localizada explícitamente / training seed not explicitly located. |
| Memoria pendiente / Pending memory | OFF; sin archivo FP64, 4.074 muestras sombra declaradas (seq 3) / no FP64 file, 4,074 declared shadow samples (seq 3). |
| Cobertura / Coverage | 5 épocas completas y 20 updates aplicados (30 épocas/120 updates previstos); 481 eventos / completed epochs and applied updates, planned 30/120. |

## Fallo o límite observado / Observed failure or limit

La campaña queda sin terminación documentada después del checkpoint 20 (seq 477): E6 inicia (seq 478), y el último evento (seq 481) es `BLOQUE_LOSS_PRE` U21/B1, loss 1,99796855; el U17/B1 anterior registró 2,02168107 (seq 399). No se acredita aplicación U21, motivo de interrupción, ni fallo numérico. No interpretar la falta de registro como una causa. Cinco checkpoints de modelo declarados, sin optimizer.pt; no se acredita reanudación exacta. / The record ends after checkpoint 20 and E6 start, with pre-update loss U21/B1 of 1.99796855 versus U17/B1 2.02168107. U21 application, termination cause and numerical failure are not established. Five model checkpoints declared, no optimizer.pt; exact resumption unverified.

Comparación descriptiva, no resultado causal / Descriptive comparison, no causal result:

| Medida / Measure | Primer cierre / First epoch | Último cierre / Final epoch |
|---|---:|---:|
| Loss pre-update B4 | 2.00594640 (U4, seq 73) | 1.87158608 (U20, seq 452) |
| Media de los 4 testigos internos / Mean four internal witnesses | 3.091183 | 2.868836 |

Testigos seq 77 / 456. Los testigos internos pertenecen al Cimiento y no se miden necesariamente en el mismo estado que loss pre-update. / Internal witnesses come from the Foundation and need not be measured in the same model state as pre-update loss.

GPQA final checkpoint 20: 53/198 vs base 49/198; 13 ganadas y 9 perdidas, McNemar p=0.52347 según informe terminal (no se aportan predicciones individuales). No acredita mejora general ni causalidad de la configuración. / Terminal report, individual predictions unavailable; no demonstrated general improvement or configuration causality.

## Evidencia / Evidence

- [Inventario y reconstrucción / Inventory and reconstruction](README.md). [Archivo auxiliar o original](Forja16_Prueba7AB_registros_auxiliares.tar.gz) contiene `logsterminalygpqaForja16_prueba7ab` (líneas / lines 1–2, 27–50, 61–110, 115–146; SHA-256 `3c0e82486696e89c44ef6122422cf45b4e65b1d81ff07bc1068bfcc219878dea`) y `acogida(10).json`.
- Eventos / Events: [eventos parte 01](forja16_eventos_p01.jsonl.gz), [parte 02](forja16_eventos_p02.jsonl.gz), 481 registros, archivo original `forja16_eventos(4).jsonl`, SHA-256 `2a40af1936c473da0022baf4e741fff25df1039b85657b08bbfa3f2865368b3e`; eventos de referencia / reference events seq 2, 3, 73, 77, 399, 452, 456, 477–481.
- Huellas de fuente, registro terminal y eventos reconstruidos contrastadas con inventarios públicos; revisión de registros, sin ejecutar fuente ni reproducir campaña. / Source, terminal log and reconstructed event hashes checked against public inventories; no source execution or campaign rerun.
