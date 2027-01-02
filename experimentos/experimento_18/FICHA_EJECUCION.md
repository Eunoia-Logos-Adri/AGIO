# Ficha de ejecución / Run sheet — Forja 18 v1.2

Consulta común: [Entorno Z6](../ENTORNO_Z6.md) · [Manifest](MANIFIESTO.json) · [Source](../../forja/historico/forja18/Forja18_AGIO_EUNOIA_UNICA_v1_2.py) · [Original notes](../../forja/historico/forja18/Forja18_AGIO_EUNOIA_v1_2_NOTAS.md).

## Identidad y condiciones / Identity and conditions

| Campo / Field | Evidencia / Evidence |
| --- | --- |
| Campaña / Run | `20261120T230108853907Z-fdd0db30`; primer diagnóstico seq 1 2026-11-20 23:04:50 UTC, último seq 952 2026-11-21 07:04:31 UTC |
| Modelo / Model | Dolphin3.0-Llama3.1-8b-Puro-FP32 (default de fuente, arranque coherente); terminal declara 8.030.277.632 parámetros entrenables y hash maestro `3a123c479091b3dc820c7be937c925aa33557d163cfbefc474eb5bbffdc56d03` |
| Cimiento / Foundation | SHA-256 registrado `9ae0288461948eb205fffade6429f98ad222d82448ad31c37c7390c239ccafc2`; 190.192 caracteres, 1.326 líneas; no suministrado en estos cuatro archivos; identidad con edición pública anonimizada no acreditada / exact corpus not supplied, public anonymized version identity unverified |
| Fuente / Source | v1.2, SHA-256 `62b52765a61f146704f58319edb47cf53bc3a3b59dd5f2ed5e8d1369c69844a0`; nombre coincide con comando del terminal; hash del ejecutable real no registrado / command matches filename, exact executed bytes unproven |
| Arranque / Launch | CPU, entorno `eunoia_qwen35_venv`, `taskset -c 0-45 numactl --interleave=all python3 ...Forja18_AGIO_EUNOIA_UNICA_v1_2.py 2>&1 \| tee forja18_v1_2.log`; 48 núcleos físicos, 96 hilos, RAM 187,6 GiB según terminal, swap 40 GiB; consultar entorno común para equipo físico |
| Hilos y software / Threads & software | Fuente calcula 46 intra y 1 interop con hardware declarado; valores efectivos, semilla de campaña, versiones exactas de Python/PyTorch/Transformers: no acreditados / effective settings, seed and versions unverified |
| THP / Frequency | Terminal THP enabled always, defrag madvise, 2 MiB inherit, 1 MiB never; configuración no prueba uso físico por página; frecuencia efectiva variable en monitor, no certificación del límite / actual page use and cap not certified |
| Geometría / Geometry | 4 bloques ordenados B1→B4, 13.312 posiciones físicas cada uno, activos 13.233/13.178/13.202/13.136 (52.749); padding 79/134/110/176 (499), no truncado según auditoría; activos no necesariamente todos supervisados / active positions not necessarily all targets |
| Actualización / Update | FFT FP32, actualización directa, 291 LR por tensor, referencia 0,0001 (U1 min/med/max 0,0000721995/0,0001/0,000112118); sin AdamW provisional, WD 0, memoria pendiente OFF y sombras 0; fuente batch 1, acumulación 1, clipping 0; 30 épocas / 120 updates previstos |
| Resultado / Outcome | 9 épocas completas, 36 updates aplicados, 9 checkpoints registrados; comienza E10, Ctrl+C en terminal; 256 registros filtrados (no consecutivos), sin registro completo `RUN_END` ni checkpoint/actualización U37 |
| Reanudación / Resume | Checkpoint-4 archivado con SHA verificado según seq 846, E9/U36 checkpoint seq 947; pesos y estados no suministrados; restauración exacta no probada / weights and state not supplied, exact restoration unverified |

## Hechos observados / Observed facts

- U4/B4 seq 75 pre-loss 2,091784; U36/B4 seq 917 pre-loss 1,972926. U36 LR min/med/max: 0,0000939377 / 0,000181703 / 0,000351703. No mezclar pérdidas de bloques diferentes. / Compare homologous blocks, not different texts.
- Cuatro testigos internos fijos (128 tokens cada uno) media E1 seq 80: 3,246580; E9 seq 922: 3,086675. Los cuatro externos designados de E9 también tienen pérdida inferior a E1; esto no acredita exactitud factual ni generalización. / The four designated external witnesses also have lower losses, not proof of factual accuracy or generalization.
- ATMA: 13 eventos `ATMA18_RECTIFICACION_MEMORIA`. Ejemplo U12/B4 seq 271: 39,526 GiB disponibles comparables, presupuesto 35,573 GiB, incremento proyectado 82,236 GiB (15 altas × 5,482 GiB); candidato rechazado antes de calcular con ese conjunto. U12 registra una región directa. Es una proyección observacional, no un coste medido del conjunto rechazado. / Example: rejected candidate projected at 82.236 GiB vs 35.573 GiB budget, not measured cost of that rejected configuration.
- Mínimo observado de MemAvailable durante cálculo en los 36 `ATMA_UPDATE`: 23,262 GiB (U17 seq 431); máximo pico de proceso registrado 159,662 GiB (U36 seq 909). Son muestras, no límites físicos garantizados. No extrapolar seguridad. / Sampled minimum and process peak, not guarantees.
- U36/B4 seq 917 (06:49:17 UTC); checkpoint E9/U36 seq 947 (06:57:05 UTC); E10/B1 exploración U37 seq 950 y monitor seq 952 (07:04:31 UTC). El terminal termina con Ctrl+C, sin fallo numérico acreditado. No se conoce el motivo decisional de la parada ni el estado de pesos parciales después del último checkpoint. / Manual interruption; precise reason and weight state after last checkpoint unknown.
- El diagnóstico conserva los 36 updates y 9 paneles, no todos los eventos que la numeración sugiere. No hay GPQA aportado. Las notas de diseño indican 134 pruebas CPU/sintéticas anteriores; no se ha recibido su ejecución ni el supertest y no se han repetido. / Diagnostic subset, no supplied GPQA, reported synthetic tests not independently repeated.

**Procedencia / Provenance:** Adri aportó cuatro originales el 02/01/2027; Ayo verificó archivos, JSONL y huellas, sin ejecutar fuentes ni tocar Z6. El terminal incluye texto generado y fragmentos de transiciones; no son instrucciones para ejecutar ni afirmaciones verificadas. / Four recovered originals, verified without executing source or touching Z6.
