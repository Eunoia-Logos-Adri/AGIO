# Ficha de ejecución / Run sheet — Forja 16, prueba 7C2

17–18 noviembre / November 2026 · Recuperación / recovery: 01/01/2027 · Adri y Ayo · CC0, en la medida permitida por la ley / to the extent permitted by law.

Referencia común / Shared reference: [entorno Z6](../../ENTORNO_Z6.md). Los datos del registro prevalecen frente a esa referencia / run records take precedence.

| Campo / Field | Dato y alcance / Data and scope |
|---|---|
| Campaña / Run ID | `20261117T175813289717Z-78341011` |
| Fuente asociada / Associated source | [v16](../../../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py), SHA-256 `1b7db095263549020427f7654bd96a94d78aee2ce6d9c60cfb18b7eb1dc91643`. La línea de arranque la nombra, sin huella de la fuente ejecutada / launch names it, executed-source hash not established. |
| Modelo base / Base model | Dolphin 3.0 Llama 3.1 8B FP32; checksum maestro registrado / recorded master checksum: `3a123c479091b3dc820c7be937c925aa33557d163cfbefc474eb5bbffdc56d03`. |
| Cimiento / Foundation | SHA-256 `9ae0288461948eb205fffade6429f98ad222d82448ad31c37c7390c239ccafc2`. No se acredita identidad con la copia pública anonimizada / identity with the public anonymized copy is not established. |
| Hardware y arranque / Hardware and launch | Z6; log: 48 núcleos físicos/96 lógicos, RAM total declarada 187,6 GB; comando `taskset -c 0-45 numactl --interleave=all` y entorno `eunoia_qwen35_venv`. Frecuencia efectiva y versiones exactas de dependencias no acreditadas aquí / actual frequency and exact dependency versions not established here. |
| Geometría / Geometry | 4 bloques ordenados de / ordered blocks of 13,312 posiciones físicas / physical positions each. Activos / active: 13,233; 13,178; 13,202; 13,136. Total 52,749 activos / active, 499 padding. |
| Batch y actualización / Batch and update | Fuente asociada / associated source: batch 1, acumulación / accumulation 1, clipping off, weight decay 0. Log: cuatro updates por época / four updates per epoch; actualizador directo FP32, 291 tensores únicos con LR individual, sin estados m/v / unique tensors with individual LR, no m/v states. Initial LR 0.001. |
| Semilla / Seed | No localizada explícitamente en fuente ni log revisados; no asumir valor por defecto / not found explicitly in reviewed source or log; do not assume a default. |
| Memoria pendiente / Pending memory | OFF, sin archivo FP64, 1,819,312 muestras sombra declaradas / OFF, no FP64 file, declared shadow samples. |
| Alcance / Coverage | 24 épocas terminadas, 96 updates; Ctrl+C tras U96 / 24 completed epochs, 96 updates, manual termination. |

## Fallo o límite observado / Observed failure or limit

| Frontera / Boundary | Loss terminal (par registrado / logged pair) | Testigos internos, 4 fragmentos de 128 tokens / Internal witnesses, four 128-token passages |
|---|---|---|
| E21 / U84 | 1.5791 / 1.6136 | 2.794745, 1.848753, 2.508106, 2.616523 |
| E22 / U88 | 1.6085 / 1.7609 | 14.740177, 14.747169, 14.633156, 14.978330 |
| E23 / U92 | 11.8072 / 9.4392 | 9.214798, 9.550729, 9.224031, 9.207575 |

Desde el cierre E22 se observan respuestas generadas degradadas; E23–E24 muestran repetición extrema. Es la frontera observada, no necesariamente el inicio exacto de la regresión ni una causa identificada. Los testigos internos pertenecen al Cimiento, no son una medida de generalización independiente; el loss terminal y los testigos no se miden necesariamente en el mismo estado.

Degraded generated responses appear at E22 closure; E23–E24 show extreme repetition. This is the observed boundary, not necessarily the exact onset of the regression or an identified cause. Internal witnesses are from the Foundation, not an independent generalization measure; terminal loss and witnesses are not necessarily measured in the same model state.

## Evidencia / Evidence

- [Manifiesto y reconstrucción / Manifest and reconstruction](README.md). `logsterminal` dentro del [archivo auxiliar / auxiliary archive](Forja16_Prueba7C2_registros_auxiliares.tar.gz), líneas / lines 1, 25–43, 59–108, 128–143; SHA-256 original `79d3d971f022e63786c0381d409fd382b8c5e5c30c95f3fa673bae45771665ad`.
- [Parte 07 de eventos / Event part 07](forja16_eventos_p07.jsonl.gz), líneas originales / original lines 2067–2405, SHA-256 comprimido / compressed `273afca8a6df3847abdee9ea909b5b0f93eb3c2febf56b065a02ac506cc5a659`. Eventos `TESTIGOS_LOSS` seq 2180 (E21), 2290 (E22), 2401 (E23); `EPOCH_END` seq 2179, 2289, 2400.
- Registro original aportado por Adri y contrastado por Ayo. La ficha facilita encontrar evidencia, no promete reproducir la trayectoria. / Original record provided by Adri, checked by Ayo. This sheet helps locate evidence; it does not promise reproduction of the trajectory.
