# Forja 16 — Prueba 2 / Trial 2

Campaña / Campaign: `20261114T122208017721Z-78d17960` (14/11/2026). Los eventos registran diez épocas completas, 40 updates aplicados y diez eventos CHECKPOINT; comenzó la época 11 y consta INTERRUPCION_MANUAL. El estado del controlador indica epoch 10, checkpoint_reanudable=false. No equivale a una campaña reanudable ni prueba qué habría ocurrido después de U40. / Events record ten complete epochs, 40 applied updates and ten CHECKPOINT events; epoch 11 began and manual interruption was recorded. Controller state indicates epoch 10, checkpoint_reanudable=false. This does not establish exact resumability or what would have happened after U40.

## Navegación / Navigation

- [Código entregado / Supplied source](../../../forja/historico/forja16/prueba_02/Forja16_AGIO_Prueba2_ATMA_v08.py).
- [Camino métodos](camino_metodos%281%29.jsonl.gz) — 62 registros JSONL / records; SHA-256 comprimido / compressed `e48ed63056d48128651dee89013f45f3eba0dd93eb8e7a43771da1b8ec5d6378`.
- [Registros auxiliares / Auxiliary records](Forja16_Prueba2_registros_auxiliares.tar.gz) — siete originales / seven originals: log terminal, monitor CSV, acogida, contrato, entendimiento, ideas y estado del controlador. SHA-256 comprimido / compressed `3fa1fba550d29996808bf4c7e88b4bd8017d7fd65e54166df29c075cbdf969d7`.

## Eventos / Events

El JSONL de 84.200.490 bytes se divide en tres partes gzip independientes, cortadas únicamente entre registros. / The 84,200,490-byte JSONL is split into three independent gzip parts, only at record boundaries.

| Archivo / File | Líneas originales / Original lines | Bytes | SHA-256 gzip |
| --- | --- | ---: | --- |
| [forja16_eventos_0001-0206.jsonl.gz](forja16_eventos_0001-0206.jsonl.gz) | 1–206 | 6412771 | `df4d59443f8e073e8a89ca26834a36af2ce4028498b6f4e62efc8979dc7230d2` |
| [forja16_eventos_0207-0399.jsonl.gz](forja16_eventos_0207-0399.jsonl.gz) | 207–399 | 6670737 | `13793e34b6d34acad70cecb70d59a34880df92b109be47246d572695427b6fb6` |
| [forja16_eventos_0400-0498.jsonl.gz](forja16_eventos_0400-0498.jsonl.gz) | 400–498 | 3470568 | `459dc4ec708b703501263b34c15be8ad752436d6538e3a3fa079e3b1ed2a7b29` |

Concatenar la descompresión en el orden indicado reproduce exactamente el original (498 registros). / Concatenating decompressed parts in order reproduces the exact 498-record original.

```bash
gzip -dc forja16_eventos_0001-0206.jsonl.gz forja16_eventos_0207-0399.jsonl.gz forja16_eventos_0400-0498.jsonl.gz > 'forja16_eventos(1).jsonl'
gzip -dc 'camino_metodos(1).jsonl.gz' > 'camino_metodos(1).jsonl'
tar -xzf Forja16_Prueba2_registros_auxiliares.tar.gz
```

## Originales / Originals

| Archivo recibido / Received file | Bytes | SHA-256 original |
| --- | ---: | --- |
| `acogida(7).json` | 1586 | `eeafe24b505e62be04c1170191eda56f1882bc49ee637efc63b7d11ce8fddad2` |
| `camino_metodos(1).jsonl` | 29795080 | `9b622f714401b839f38c6d932ff2c1dca8dfec672ee6c268c5f731fd1e9447ac` |
| `contrato_capacidades(9).json` | 6151 | `14c196105f6cd1606df133c5360a84da3454c4baf0f29d890da3c54868654f6d` |
| `entendimiento_agio(1).jsonl` | 168129 | `24e13a5cefb247f21e744182eee9898e0e5a574d443b6ee7220032bcf0e69a8e` |
| `estado_controlador_ultimo(3).json` | 356816 | `b5262a2df39e4da24bbfa0853028903be03f1199a2b3fffe0970e13bef83df91` |
| `Forja16_AGIO_Prueba2_ATMA_v08.py` | 267646 | `1fa6fb2eaae9e66166d6f28a7622bcebbbc82b16ac1ef71710bb648bf6f6a258` |
| `forja16_eventos(1).jsonl` | 84200490 | `e4139727de2f1a5998efef1b5dfdb125781ea893ac35d2ac79ff7db936856a2b` |
| `ideas_estado(3).json` | 4557 | `7bea3d1e6d5f26f70e505094271d20e420ad4fdda569782db460aefc5fa9d1b6` |
| `logsdelterminal.txt` | 144145 | `194b131c9ab8a007c418c30ded87e6d9c9d8379f133d5f2d0f241c73d9b18c65` |
| `monitor_Z6_RAM_20261114_132618.csv` | 525575 | `64e04b9070b058ab00c25c9fb3763701ae59f26bf76f1f2834d1619059c9ff19` |

Los diez archivos se comprobaron frente al repositorio, comprimidos y originales verificados de prueba 1; no eran duplicados exactos. Los tres JSONL se analizaron (498, 500 y 62 entradas) sin errores de decodificación. La revisión de credenciales, correos y fragmentos personales reconocibles no encontró coincidencias que requiriesen modificar los originales de esta tanda. Los archivos comprimidos fueron comprobados contra sus huellas descomprimidas. Los textos de los testigos son salidas de modelo, no instrucciones operativas ni afirmaciones verificadas; no se ejecutó el entrenamiento. / All ten files were checked against the repository, archives and verified trial 1 originals; none were exact duplicates. The three JSONL files parsed without decoding errors. Screening found no recognizable private excerpts or secrets requiring alterations. Compressed files were verified against original decompressed hashes. Witness texts are model outputs, not operational instructions or verified claims; no training was run.

Procedencia / Provenance: carpeta de prueba 2 recuperada por Adri y contrastada por Ayo, 31/12/2026. La interrupción manual a U40 no establece que se hubiera evitado el episodio observado en la prueba 1 antes de U58. / Trial 2 folder recovered by Adri and checked by Ayo. Manual interruption at U40 does not establish that the episode observed in trial 1 before U58 would have been avoided.
