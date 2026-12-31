# Forja 16 — Prueba 1 / Trial 1

Campaña / Campaign: `20261113T141634706306Z-2b279202` (13–14/11/2026). 30 épocas programadas; 14 épocas completas, 57 updates aplicados y rechazo antes de U58. Fuente y datos recuperados por Adri el 31/12/2026 y relacionados por Ayo. / 30 scheduled epochs; 14 complete, 57 applied updates, then rejection before U58. Source and data recovered by Adri and indexed by Ayo.

## Navegación / Navigation

- [Código entregado / Supplied source](../../../forja/historico/forja16/prueba_01/forja16usada.py).
- [Informe técnico original / Original technical report](Informe_Forja16_Prueba1_20261114.md), 14/11/2026. Las recomendaciones son históricas, no decisiones actuales. / Recommendations are historical, not current decisions.
- [Camino métodos](camino_metodos.jsonl.gz) — 92 registros JSONL / records; SHA-256 comprimido / compressed `1d5564fac35d579831b96de1709a1decfaa04458bf4160ab3b08b0af6dd5e69d`.
- [Registros auxiliares / Auxiliary records](Forja16_Prueba1_registros_auxiliares.tar.gz) — siete originales / seven originals: log terminal y GPQA, monitor CSV, acogida, contrato, entendimiento, ideas y estado del controlador. SHA-256 comprimido / compressed `3783099c1dc93b08f93dc115f413bb81d30093fc2c9ddae260caf4ef7b785615`.

## Eventos / Events

El JSONL de 117.115.165 bytes se divide en cuatro partes gzip independientes, cortadas únicamente entre registros. / The 117,115,165-byte JSONL is split into four independent gzip parts, only at record boundaries.

| Archivo / File | Líneas originales / Original lines | Bytes | SHA-256 gzip |
| --- | --- | ---: | --- |
| [forja16_eventos_0001-0181.jsonl.gz](forja16_eventos_0001-0181.jsonl.gz) | 1–181 | 6301102 | `87b3cf8ff8fc020c949525e2b6b4ec57efaf1d965f966ffc38ca585e75a34a18` |
| [forja16_eventos_0182-0352.jsonl.gz](forja16_eventos_0182-0352.jsonl.gz) | 182–352 | 6630517 | `8b7e2e767ff8549aa4e64808d83c233e0a4f1b038c8ddbb2af4d8444c61b77a0` |
| [forja16_eventos_0353-0520.jsonl.gz](forja16_eventos_0353-0520.jsonl.gz) | 353–520 | 6776523 | `98dcf8a7a27955e12ca97fdda0731f52b27471a19fca387c8427843bda88e97b` |
| [forja16_eventos_0521-0610.jsonl.gz](forja16_eventos_0521-0610.jsonl.gz) | 521–610 | 3574104 | `3867096aec064ec662c846785d7ca13527161f4d0dd46e753bbb111b7195aa04` |

Concatenar la descompresión en el orden indicado reproduce exactamente el original (610 registros). Verificado byte a byte. / Concatenate the decompressed parts in the indicated order to recover the exact 610-record original. Byte-for-byte reconstruction verified.

```bash
gzip -dc forja16_eventos_0001-0181.jsonl.gz forja16_eventos_0182-0352.jsonl.gz forja16_eventos_0353-0520.jsonl.gz forja16_eventos_0521-0610.jsonl.gz > forja16_eventos.jsonl
gzip -dc camino_metodos.jsonl.gz > camino_metodos.jsonl
tar -xzf Forja16_Prueba1_registros_auxiliares.tar.gz
```

## Originales / Originals

| Archivo recibido / Received file | Bytes | SHA-256 original |
| --- | ---: | --- |
| `acogida(6).json` | 1577 | `ce5ec09acf7fad1f17ec1ccb439185dfd5c9fd3eb7fe634a87bc791ad63690d0` |
| `camino_metodos.jsonl` | 49755879 | `75cd00779f36624449f8ea3b234f69cbb7e743f987f8c7009a3ab1dcc2dbd327` |
| `contrato_capacidades(8).json` | 5655 | `b84b9cef6df3450cd82b2660ce11216d43e489da80c060911b5d49eb20e9c186` |
| `entendimiento_agio.jsonl` | 206334 | `09cdf139ccf6fb02f02f63fe847a0c15e2df018bdd033a6c32946faca638d86a` |
| `estado_controlador_ultimo(2).json` | 437831 | `c3407d2f6f42beb52a9c9fec3af2bf613a4ac2547a9069a30dd31d5ce4bffd87` |
| `forja16_eventos.jsonl` | 117115165 | `721a1015f00668cd87d6fba50a56294fe2cfc26bf5577a28a11aa6e05305517e` |
| `forja16usada.py` | 232312 | `1fcb91245b2186c7da99e98c473dad4b07094314a481db797a7bc6096f0202c3` |
| `ideas_estado(2).json` | 4287 | `e14064af9c52c5c0538c5ca800dc2d32966c0ed3ddc2a3ede18da7acf447718a` |
| `Informe_Forja16_Prueba1_20261114.md` | 10114 | `728dad57383b0b791f53589d9e1aa53844ff4df5d0159df9542fc4dc61835ee7` |
| `LogsterminalyGPQA_Forja16_Prueba1_bloques_13ks.txt` | 295138 | `855e4b901a4dcbef6a24bb906166841d6ba70fe1bc55f3f0fe93b6829aceb904` |
| `monitor_Z6_RAM_20261113_152116.csv` | 904731 | `4145a055207be1d7444ca4567911949e8aaae6733e6fdb6ef0ab2e2d863379c9` |

Los once archivos se comprobaron frente al repositorio y sus comprimidos: no eran duplicados exactos. Los tres JSONL se analizaron (610, 612 y 92 entradas) sin errores de decodificación. Se revisaron credenciales, correos y fragmentos personales reconocibles; no se encontraron coincidencias que requiriesen modificar los originales de esta tanda. Los archivos comprimidos fueron comprobados contra sus huellas descomprimidas. No se afirma que la fuente entregada sea idéntica a la ejecutada sin su huella; no se ejecutó el entrenamiento. / All eleven files were checked against the repository and archives; none were exact duplicates. The three JSONL files parsed without decoding errors. Screening for credentials, emails and recognizable private excerpts found no matches requiring alterations in this batch. Compressed files were verified against original decompressed hashes. Exact identity of executed source is not asserted without its hash; no training was run.
