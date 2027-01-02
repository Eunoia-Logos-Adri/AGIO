# Ficha de ejecución / Run sheet — Forja 16, prueba 4

15/11/2026 · Revisión / review: 02/01/2027 · Adri y Ayo · CC0, en la medida permitida por la ley / to the extent permitted by law.

Referencia común / Shared reference: [entorno Z6](../../ENTORNO_Z6.md). Los datos de la ejecución prevalecen / run records take precedence.

| Campo / Field | Dato y alcance / Data and scope |
|---|---|
| Campaña / Run ID | `20261115T115810517083Z-31873678`, RUN_START seq 2: 2026-11-15T12:01:56.228308Z. |
| Fuente asociada / Associated source | [Forja16_AGIO_Prueba4_REVISION_v11.py](../../../forja/historico/forja16/prueba_04/Forja16_AGIO_Prueba4_REVISION_v11.py), SHA-256 `5d8a112879116a716df5180977e361c39fffdbde40eace6aa7fc2302f29ef577`. Nombre en el comando de lanzamiento, huella de la fuente ejecutada no acreditada / launch names it, executed-source hash not established. |
| Modelo base / Base model | Dolphin 3.0 Llama 3.1 8B FP32, 8.030.277.632 parámetros, 291 tensores; hash maestro registrado / reported master hash `3a123c479091b3dc820c7be937c925aa33557d163cfbefc474eb5bbffdc56d03`; config SHA-256 `8af985b2586079c73d6db18963415c09f5ad2ede36b0622d5e33d707d740afe3`. |
| Cimiento / Foundation | SHA-256 `9ae0288461948eb205fffade6429f98ad222d82448ad31c37c7390c239ccafc2`, 193.858 bytes; no se acredita identidad con la copia pública anonimizada / identity with public anonymized copy unestablished. |
| Hardware y arranque / Hardware and launch | Z6: 48 núcleos físicos/96 lógicos, RAM total 187,578125 GiB según Acogida; `taskset -c 0-45 numactl --interleave=all`, entorno `eunoia_qwen35_venv`. Fuente declara 46 hilos por defecto sobre ese hardware y 1 interop ([línea](../../../forja/historico/forja16/prueba_04/Forja16_AGIO_Prueba4_REVISION_v11.py#L2431)); efectivos y frecuencia no medidos aquí / actual threads and clock unverified. |
| Software / Software | Acogida detecta torch, transformers, datasets y psutil; versiones exactas desconocidas / detected; exact versions unknown. |
| Geometría / Geometry | 4 bloques ordenados de 13.312 posiciones físicas; activos 13.233/13.178/13.202/13.136; padding 79/134/110/176. Total 52.749 activos, 499 padding / four ordered blocks, 13,312 physical positions each, 52,749 active, 499 padding. |
| Batch y actualización / Batch and update | Fuente asociada: batch 1, acumulación 1, clipping off, weight decay 0 ([configuración](../../../forja/historico/forja16/prueba_04/Forja16_AGIO_Prueba4_REVISION_v11.py#L3727-L3734)); log declara actualizador directo FP32, 291 LR individuales, m/v/eps ausentes, 4 updates/época, LR inicial 0.001. |
| LR real / Recorded LR | min/mediana/max U1: 0.001 / 0.001 / 0.001; U16: 0.001024214 / 0.001366446 / 0.002219483. No equivale al LR escalar de referencia / not the scalar reference LR. |
| Semilla / Seed | No localizada semilla de entrenamiento; `torch.manual_seed(2026)` en el pequeño ensayo sintético de la fuente (L1514–1517), no evidencia de semilla de la campaña / training seed unknown; synthetic test seed is not the run seed. |
| Memoria pendiente / Pending memory | APLICAR, 64.242.221.056 bytes lógicos FP64, no RAM residente; sync por época, no reanudación exacta (seq 3, 280) / logical FP64 bytes, not resident RAM; epoch synchronization, no exact resumption. |
| Cobertura / Coverage | 4 épocas completas y 16 updates aplicados (30 épocas/120 updates previstos); 283 eventos / completed epochs and applied updates, planned 30/120. |

## Fallo o límite observado / Observed failure or limit

El registro acredita último U16/B4 (seq 256), sincronización del residuo (280), checkpoint 16 (281), inicio E5 (282) e interrupción manual U16 (283, 2026-11-15 16:32:45 UTC). No se acredita U17 ni causa numérica de la interrupción. Cuatro checkpoints declarados; estado del controlador no reanudable exacto. / Last applied U16/B4, residue sync, checkpoint16, E5 start and manual interruption at U16. No U17 or numerical cause established. Four declared checkpoints; state not exact-resumable.

Comparación descriptiva, no resultado causal / Descriptive comparison, no causal result:

| Medida / Measure | Primer cierre / First epoch | Último cierre / Final epoch |
|---|---:|---:|
| Loss pre-update B4 | 1.99730492 (U4, seq 44) | 1.88779283 (U16, seq 256) |
| Media de los 4 testigos internos / Mean four internal witnesses | 3.066218 | 2.887354 |

Testigos seq 48 / 260. Los testigos internos pertenecen al Cimiento y no se miden necesariamente en el mismo estado que loss pre-update. / Internal witnesses come from the Foundation and need not be measured in the same model state as pre-update loss.

GPQA final checkpoint 16: 52/198 vs base 49/198; 13 ganadas y 10 perdidas, McNemar p=0.67764 según informe terminal (no se aportan predicciones individuales). No acredita mejora general ni causalidad de la configuración. / Terminal report, individual predictions unavailable; no demonstrated general improvement or configuration causality.

## Evidencia / Evidence

- [Inventario y reconstrucción / Inventory and reconstruction](README.md). [Archivo auxiliar o original](parAyoinfo_forja16_prueba4.tar.gz) contiene `logsterminaforja16prueba4.txt` (líneas / lines 1, 25–48, 59–108, 113–144; SHA-256 `e46495780259ea37843b9fa87a77ba13a6aff5baa30bde7a7dd4c9ef5333b0ce`) y `acogida.json`.
- Eventos / Events: [comprimido original](parAyoinfo_forja16_prueba4.tar.gz), miembro / member `parAyoinfo_forja16_prueba4/forja16_eventos.jsonl`, 283 registros, archivo original `forja16_eventos.jsonl`, SHA-256 `90cb5e42f98b6bd2fc53cda2a02e55968ebf89287cc29bf4fae5d680e887e37d`; eventos de referencia / reference events seq 2, 3, 44, 48, 256, 260, 280–283.
- Huellas de fuente, registro terminal y eventos reconstruidos contrastadas con inventarios públicos; revisión de registros, sin ejecutar fuente ni reproducir campaña. / Source, terminal log and reconstructed event hashes checked against public inventories; no source execution or campaign rerun.
