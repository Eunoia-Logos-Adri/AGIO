# Ficha de ejecución / Run sheet — Forja 16, prueba 6

15–16/11/2026 · Revisión / review: 02/01/2027 · Adri y Ayo · CC0, en la medida permitida por la ley / to the extent permitted by law.

Referencia común / Shared reference: [entorno Z6](../../ENTORNO_Z6.md). Los datos de la ejecución prevalecen / run records take precedence.

| Campo / Field | Dato y alcance / Data and scope |
|---|---|
| Campaña / Run ID | `20261115T203006097077Z-d68ed2f4`, RUN_START seq 2: 2026-11-15T20:33:52.843158Z. |
| Fuente asociada / Associated source | [Forja16_AGIO_Prueba6_REVISION_v13.py](../../../forja/historico/forja16/prueba_06/Forja16_AGIO_Prueba6_REVISION_v13.py), SHA-256 `acca19340995fdd0d39381124e00c040101d0da6c9a7e542265f795d0d55b0f7`. Nombre en el comando de lanzamiento, huella de la fuente ejecutada no acreditada / launch names it, executed-source hash not established. |
| Modelo base / Base model | Dolphin 3.0 Llama 3.1 8B FP32, 8.030.277.632 parámetros, 291 tensores; hash maestro registrado / reported master hash `3a123c479091b3dc820c7be937c925aa33557d163cfbefc474eb5bbffdc56d03`; config SHA-256 `8af985b2586079c73d6db18963415c09f5ad2ede36b0622d5e33d707d740afe3`. |
| Cimiento / Foundation | SHA-256 `9ae0288461948eb205fffade6429f98ad222d82448ad31c37c7390c239ccafc2`, 193.858 bytes; no se acredita identidad con la copia pública anonimizada / identity with public anonymized copy unestablished. |
| Hardware y arranque / Hardware and launch | Z6: 48 núcleos físicos/96 lógicos, RAM total 187,578125 GiB según Acogida; `taskset -c 0-45 numactl --interleave=all`, entorno `eunoia_qwen35_venv`. Fuente declara 46 hilos por defecto sobre ese hardware y 1 interop ([línea](../../../forja/historico/forja16/prueba_06/Forja16_AGIO_Prueba6_REVISION_v13.py#L2515)); efectivos y frecuencia no medidos aquí / actual threads and clock unverified. |
| Software / Software | Acogida detecta torch, transformers, datasets y psutil; versiones exactas desconocidas / detected; exact versions unknown. |
| Geometría / Geometry | 4 bloques ordenados de 13.312 posiciones físicas; activos 13.233/13.178/13.202/13.136; padding 79/134/110/176. Total 52.749 activos, 499 padding / four ordered blocks, 13,312 physical positions each, 52,749 active, 499 padding. |
| Batch y actualización / Batch and update | Fuente asociada: batch 1, acumulación 1, clipping off, weight decay 0 ([configuración](../../../forja/historico/forja16/prueba_06/Forja16_AGIO_Prueba6_REVISION_v13.py#L3894-L3901)); log declara actualizador directo FP32, 291 LR individuales, m/v/eps ausentes, 4 updates/época, LR inicial 0.001. |
| LR real / Recorded LR | min/mediana/max U1: 0.000721995 / 0.001 / 0.001121176; U60: 0.000760144 / 0.001731374 / 0.019590563. No equivale al LR escalar de referencia / not the scalar reference LR. |
| Semilla / Seed | Semilla de entrenamiento no localizada explícitamente / training seed not explicitly located. |
| Memoria pendiente / Pending memory | APLICAR, 64.242.221.056 bytes lógicos FP64; no equivale a RAM física ocupada. Sync por época, no reanudación exacta (seq 3, 1266) / 64,242,221,056 logical FP64 bytes, not actual resident RAM. Epoch synchronization, no exact resumption. |
| Cobertura / Coverage | 15 épocas completas y 60 updates aplicados (30 épocas/120 updates previstos); 1269 eventos / completed epochs and applied updates, planned 30/120. |

## Fallo o límite observado / Observed failure or limit

A U60/B4 consta loss 1,63723695 frente a U56/B4 1,65979934 (seq 1242/1158). Al final, sincronización del residuo U60 (seq 1266), checkpoint 60 (1267), `CHECKPOINT_ARCHIVO_FALLO` de checkpoint-32 por KeyboardInterrupt con original conservado (1268), y `INTERRUPCION_MANUAL` (1269, 2026-11-16 14:21:56 UTC). Es fallo de archivo interrumpido, no demostración de colapso del modelo. Siete archivados y quince checkpoints declarados; actual estado no reanudable exacto. / Last homologous B4 losses above; residue synced and cp60 recorded, cp32 archival interrupted by KeyboardInterrupt with original retained, then manual termination. Archival failure, not proof of model collapse. Seven archives and 15 checkpoints declared, exact resume unverified.

Comparación descriptiva, no resultado causal / Descriptive comparison, no causal result:

| Medida / Measure | Primer cierre / First epoch | Último cierre / Final epoch |
|---|---:|---:|
| Loss pre-update B4 | 2.00594640 (U4, seq 61) | 1.63723695 (U60, seq 1242) |
| Media de los 4 testigos internos / Mean four internal witnesses | 3.091183 | 2.495936 |

Testigos seq 65 / 1246. Los testigos internos pertenecen al Cimiento y no se miden necesariamente en el mismo estado que loss pre-update. / Internal witnesses come from the Foundation and need not be measured in the same model state as pre-update loss.

GPQA final checkpoint 60: 58/198 vs base 49/198; 19 ganadas y 10 perdidas, McNemar p=0.13605 según informe terminal (no se aportan predicciones individuales). No acredita mejora general ni causalidad de la configuración. / Terminal report, individual predictions unavailable; no demonstrated general improvement or configuration causality.

## Evidencia / Evidence

- [Inventario y reconstrucción / Inventory and reconstruction](README.md). [Archivo auxiliar o original](Forja16_Prueba6_registros_auxiliares.tar.gz) contiene `logsygpqaforja16_prueba6.txt` (líneas / lines 1, 25–48, 59–108, 113–144; SHA-256 `5534d827f1e74ef562e8ad725fb53363f37710614b1226915d1e39a04fd03295`) y `acogida(9).json`.
- Eventos / Events: [partes gzip e inventario](README.md#eventos--events), [parte final](forja16_eventos_1158-1269.jsonl.gz), 1269 registros, archivo original `forja16_eventos(3).jsonl`, SHA-256 `6b5b3ac808e09dfe609bc387544d119f56ac08cd7a673c10728fd203ffef2ce0`; eventos de referencia / reference events seq 2, 3, 61, 65, 1158, 1212, 1242, 1246, 1266–1269.
- Huellas de fuente, registro terminal y eventos reconstruidos contrastadas con inventarios públicos; revisión de registros, sin ejecutar fuente ni reproducir campaña. / Source, terminal log and reconstructed event hashes checked against public inventories; no source execution or campaign rerun.
