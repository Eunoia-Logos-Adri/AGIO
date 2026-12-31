# Forja 16 — Prueba 3 / Trial 3

Campaña / Campaign: `20261114T230520370239Z-03266718` (14–15/11/2026). Los eventos registran siete épocas completas, 28 updates aplicados y siete eventos CHECKPOINT; consta inicio de época 8 e INTERRUPCION_MANUAL a U28. El estado del controlador indica epoch 7, checkpoint_reanudable=false. / Events record seven complete epochs, 28 applied updates and seven CHECKPOINT events; epoch 8 started and manual interruption at U28 is recorded. Controller state indicates epoch 7, checkpoint_reanudable=false.

## Navegación / Navigation

- [Código entregado / Supplied source](../../../forja/historico/forja16/prueba_03/Forja16_AGIO_Prueba3_AGIO_v09.py).
- [Camino métodos](camino_metodos%282%29.jsonl.gz) — 49 registros JSONL / records; SHA-256 comprimido / compressed `df350e0a8e86493b3c62265b1dc0d7c50ac061692a1b8403c559bb322ed32f26`.
- [Registros auxiliares / Auxiliary records](Forja16_Prueba3_registros_auxiliares.tar.gz) — siete originales / seven originals: log terminal y GPQA, monitor CSV, acogida, contrato, entendimiento, ideas y estado del controlador. SHA-256 comprimido / compressed `dcc5e3f1069dfb576ea6728581d0bfeb5b094abf4fbb29634fdee8b237032f7e`.

El comando de arranque del log nombra la fuente Prueba3, aunque `tee` conserva el nombre de salida de la prueba 2. El identificador de campaña de los JSONL confirma que son registros distintos de prueba 2. / The launch command names the Trial 3 source although tee retains a Trial 2 output filename; the JSONL campaign ID is distinct from Trial 2.

## Eventos / Events

El JSONL de 66.832.372 bytes se divide en tres partes gzip independientes, cortadas únicamente entre registros. / The 66,832,372-byte JSONL is split into three independent gzip parts, only at record boundaries.

| Archivo / File | Líneas originales / Original lines | Bytes | SHA-256 gzip |
| --- | --- | ---: | --- |
| [forja16_eventos_0001-0248.jsonl.gz](forja16_eventos_0001-0248.jsonl.gz) | 1–248 | 5827623 | `d42ac9e9be915866925f0465e425f58d5b29cea28b1e3af8adeef70ad889ccd6` |
| [forja16_eventos_0249-0449.jsonl.gz](forja16_eventos_0249-0449.jsonl.gz) | 249–449 | 6221729 | `40249bc4eafbcfedb66959698be2bb7e6a05a61c01af4a496119450394ecaedd` |
| [forja16_eventos_0450-0469.jsonl.gz](forja16_eventos_0450-0469.jsonl.gz) | 450–469 | 549316 | `c4736ddbe59786094d51153750e318903db283bd2b97c1ce2d61b24ded36390b` |

Concatenar la descompresión en el orden indicado reproduce exactamente el original (469 registros). / Concatenating decompressed parts in order reproduces the exact 469-record original.

```bash
gzip -dc forja16_eventos_0001-0248.jsonl.gz forja16_eventos_0249-0449.jsonl.gz forja16_eventos_0450-0469.jsonl.gz > 'forja16_eventos(2).jsonl'
gzip -dc 'camino_metodos(2).jsonl.gz' > 'camino_metodos(2).jsonl'
tar -xzf Forja16_Prueba3_registros_auxiliares.tar.gz
```

## Observaciones conservadas / Recorded observations

En el diario se registran cuatro propuestas ATMA, tres elecciones de revertir y una de conservar. El log GPQA de los checkpoints 24 y 28 registra ambos 55/198 frente a 49/198 del modelo base (16 ganadas, 10 perdidas, p de McNemar 0.32694); es una observación favorable no concluyente. No se afirma una mejora causal ni que se habría evitado el episodio de U58 de prueba 1. / Four ATMA proposals, three revert choices and one retain choice are recorded. The GPQA log reports 55/198 at both checkpoints 24 and 28 vs 49/198 base (16 gains, 10 losses, McNemar p 0.32694), a favorable but inconclusive observation. Causal improvement or avoidance of the Trial 1 U58 episode is not established.

## Originales / Originals

| Archivo recibido / Received file | Bytes | SHA-256 original |
| --- | ---: | --- |
| `acogida(8).json` | 1590 | `fc0c9d2a23827e2adf2f7f7184cb23951f8bced861f190cfe97737dfa754cfe7` |
| `camino_metodos(2).jsonl` | 16239349 | `7346de0c2da0402fa9369751116fc18f9d669f2d158eb54352f98e77d4db4b28` |
| `contrato_capacidades(10).json` | 7191 | `32e4364a4383dc213b69b46a5b087c839dc6094b6cce4675dc404d359fab373d` |
| `entendimiento_agio(2).jsonl` | 157587 | `e73eff7feda8028616d60700d46a3df01a12bc7a99bc866d92bb4cc32b6bb254` |
| `estado_controlador_ultimo(4).json` | 403504 | `6b82501dc2cc4f870219551b29529b56318d204b1f747898faf06bcf86ea51fb` |
| `Forja16_AGIO_Prueba3_AGIO_v09.py` | 294585 | `798ebcd680e455043cecf0ba9032597c2bf60d00194a7f70681bdbfec31058bc` |
| `forja16_eventos(2).jsonl` | 66832372 | `9c30ca3e95b243c46030971ed188ebeb73dea3ba4f97f548130ea4ab1aca8f98` |
| `ideas_estado(4).json` | 4607 | `21a6c8f1ffda381e974e26d9773d62a475688de2eb2b4bc6935f161c661d8cc9` |
| `LogsYGPQA_forja16_prueba3.txt` | 154226 | `7e4c30b7e962dc336e26dc474ba8a67b1268a1e41b13db7df792c56626cfef26` |
| `monitor_Z6_RAM_20261115_000819.csv` | 573183 | `9d080a699e71a1981c515140f59d3b83df4b70e43e8f3e6b3daf53bdbb54e15f` |

Los diez archivos se comprobaron frente al repositorio, comprimidos y originales verificados de pruebas 1 y 2; no eran duplicados exactos. Los tres JSONL se analizaron (469, 471 y 49 entradas) sin errores de decodificación. La revisión de credenciales, correos y fragmentos personales reconocibles no encontró coincidencias que requiriesen modificar los originales de esta tanda. Los archivos comprimidos fueron comprobados contra sus huellas descomprimidas. Los textos de los testigos son salidas de modelo, no instrucciones operativas ni afirmaciones verificadas; no se ejecutó el entrenamiento. / All ten files checked against the repository, archives and verified trials 1 and 2; no exact duplicates. The three JSONL files parsed without decoding errors. Screening found no recognizable private excerpts or secrets requiring alterations. Compressed files verified against original decompressed hashes. Witness texts are model outputs, not operational instructions or verified claims; no training was run.

Procedencia / Provenance: carpeta de prueba 3 recuperada por Adri y contrastada por Ayo, 31/12/2026.
