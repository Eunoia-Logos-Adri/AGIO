# Ficha de ejecución / Run sheet — Forja 17 v1.2

**Registro histórico, no una repetición / Historical record, not a rerun.** [Originales / Originals](README.md) · [Entorno Z6 / Shared Z6 environment](../ENTORNO_Z6.md)

| Campo / Field | Dato observado / Recorded value |
|---|---|
| Run ID | `20261118T224653684925Z-70be8a0f` |
| Fechas UTC / Dates | RUN_START 2026-11-18 22:50:36; RUN_END 2026-11-20 00:26:00 |
| Modelo / Model | Dolphin3.0-Llama3.1-8b-Puro-FP32; 8.030.277.632 parámetros, 291 tensores / parameters, tensors |
| Base SHA-256 maestro / master | `3a123c479091b3dc820c7be937c925aa33557d163cfbefc474eb5bbffdc56d03` |
| Cimiento SHA-256 | `9ae0288461948eb205fffade6429f98ad222d82448ad31c37c7390c239ccafc2`; identidad con edición pública anonimizada no acreditada / public anonymized copy identity not established |
| Tokens activos por bloque / Active tokens per block | 13233 / 13178 / 13202 / 13136; 52.749 activos, 499 padding total |
| Longitud física / Physical length | 13.312 posiciones por bloque / positions per block |
| Inicialización / Initialization | Desde base, LR referencia 0.0001; elección LR por tensor / base-model start, per-tensor LR |
| Memoria pendiente / Pending memory | OFF; sin fichero FP64, cero muestras sombra / no FP64 file, zero shadow samples |
| Entorno / Environment | Z6; CPU-only, afinidad 0–45 e interleave=all en comando registrado, THP 2 MiB / recorded command affinity, NUMA interleave |
| Final | 30 épocas, 120 updates; RUN_END seq 2968, checkpoint-120; restauración exacta pendiente / 30 epochs, 120 updates, exact restoration pending |
| Semilla, versiones exactas, frecuencia real / Seed, exact versions, actual frequency | No acreditadas en material examinado / not established in inspected material |

Fuentes: eventos seq 2, 3, 5, 7 y 2968; [log](forja17Eunoia_v1_2.log); [manifiesto](MANIFIESTO.json). Versiones históricas fuente: código principal SHA-256 `bf753b18e297e2baec4a67d6352d579fcb1ccceda72efca1343977947be77d45`, núcleo `35c0af5eda78c8fa58abde257927afcba651d0941a2a9da549a1a4e1cac86b24`. No hash de código ejecutado localizado. 

## Hechos negativos y resultados / Negative findings and results

- La forja terminó el recorrido de 30 épocas. El archivo registra 120 updates, 30 cierres, 30 paneles de pérdidas testigo y 23 traslados de checkpoint. La pérdida media pre-update E1 2,04894 → E30 1,76115 no demuestra generalización.
- Se contrastó el diagnóstico del arbitraje LR: 29 fronteras, 8.439 decisiones; en la primera no figura `lr_original_constructor` y se excluyen esos 291 casos del contraste. En las restantes, 486 propuestas BAJAR se convierten en 317 MANTENER y 169 SUBIR, ninguna BAJAR, comparando `CONSTRUCTOR16.reglas_por_tensor.lr_original_constructor` con `CAMINO_PROPUESTA_EPOCA.decisiones.lr_anterior/lr_propuesto` por época y tensor (tolerancia relativa 1e-12). No demuestra qué habría ocurrido aceptándolas. En E4/U16, seq 367, ATMA declara fin de exploración con campeona [0], tras nueve abstenciones de seguridad registradas en toda la campaña; no demuestra que las ampliaciones fueran seguras.
- GPQA reportado al checkpoint 120: base 49/198; checkpoint 55/198, +17 aciertos recuperados y −11 perdidos, McNemar p=0,34493. Comparación observacional del informe, no reevaluación; datos de preguntas individuales no entregados en esta tanda.

- Forge completed all 30 epochs: 120 updates, 30 epoch-end records, 30 witness-loss panels and 23 checkpoint transfers recorded. Mean pre-update loss E1 2.04894 → E30 1.76115 does not establish generalization.
- LR-arbitration diagnosis cross-checked: 29 boundaries, 8,439 decisions. The first boundary has no `lr_original_constructor`, excluding its 291 cases from the comparison. In remaining boundaries, 486 proposed decreases become 317 holds and 169 increases, zero decreases, comparing constructor-original LR with Camino previous and proposed LR by epoch and tensor (relative tolerance 1e-12). This does not establish the outcome had decreases been applied. ATMA ends exploration at E4/U16 seq 367 with champion [0]; nine safety abstentions recorded in the whole run, not proof that the rejected expansions were safe.
- Reported GPQA at checkpoint 120: base 49/198, checkpoint 55/198, 17 gained and 11 lost, McNemar p=0.34493. Report comparison, not a rerun; individual question data not supplied in this batch.

[Auditoría histórica y límites / Historical audit and limits](Forja17_AUDITORIA_PROFUNDA_ZONA_PICHI_2026-11-20.md), [plan de reparación candidato / candidate repair plan](planes_forja18/Forja18_Regalo_Zona_Pichi_y_Reparacion_LR_Acuerdo_2026-11-20.md), [GPQA](logygpqaforja17%281%29.txt#L9732-L9738).
