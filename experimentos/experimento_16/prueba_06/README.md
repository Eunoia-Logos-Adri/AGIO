# Forja 16 — Prueba 6 / Trial 6

[Ficha de ejecución / Run sheet](FICHA_EJECUCION.md): condiciones, campos desconocidos y frontera observada / conditions, unknown fields and observed boundary.

Campaña / Campaign: `20261115T203006097077Z-d68ed2f4` (15–16/11/2026). Los eventos registran quince épocas completas, 60 updates aplicados y 15 eventos CHECKPOINT; consta INTERRUPCION_MANUAL a U60. El estado del controlador indica epoch 15, checkpoint_reanudable=false. Siete eventos CHECKPOINT_ARCHIVADO y un CHECKPOINT_ARCHIVO_FALLO relativo a checkpoint-32 con original_conservado=true; no equivalen a reanudación exacta ni a verificar los pesos. / Events record 15 complete epochs, 60 applied updates and 15 CHECKPOINT events; manual interruption at U60. Controller state indicates epoch 15, checkpoint_reanudable=false. Seven archive events and one archive failure for checkpoint-32 with original retained; not proof of exact resumption or weight verification.

## Navegación / Navigation

- [Código entregado / Supplied source](../../../forja/historico/forja16/prueba_06/Forja16_AGIO_Prueba6_REVISION_v13.py).
- [Diferencias de prueba 5 v12 a prueba 6 v13 / Diff from Trial 5 v12 to Trial 6 v13](../../../forja/historico/forja16/prueba_06/CAMBIOS_Forja16_Prueba5_a_Prueba6.diff). Acredita una diferencia documental entre versiones identificadas, no ejecución física de prueba 5. Adri recuerda que quizá no se llevó al Z6; queda sin confirmar. / Documents changes between named versions, not a physical Trial 5 run; Adri recalls it may not have reached the Z6, unconfirmed.
- [Camino métodos](camino_metodos%283%29.jsonl.gz) — 116 registros JSONL / records; SHA-256 comprimido / compressed `4a266c5839a1d369ee0fba9745e814ac3f81a2e512a7a8ba16259521f27ffda4`.
- [Registros auxiliares / Auxiliary records](Forja16_Prueba6_registros_auxiliares.tar.gz) — seis originales / six originals: log terminal y GPQA, monitor CSV, acogida, contrato, entendimiento y estado del controlador. SHA-256 comprimido / compressed `74e7bdb907a0ed638406577216ed7b701a5576e3ab084471f1b892e75221ed30`.
- Planes, no resultados / Plans, not results: [P7 Memoria pendiente](../planes/FORJA16_P7_PLAN_MEMORIA_PENDIENTE_v1.txt) y / and [P8 Exploración LR](../planes/FORJA16_P8_PLAN_EXPLORACION_LR_v4.txt), documentos fechados 16/11/2026. Estos archivos llegaron en la misma carpeta; se conservan aparte por su alcance. / Supplied in the same folder and preserved separately by scope.

## Eventos / Events

El JSONL de 146.831.097 bytes se divide en cinco partes gzip independientes, cortadas únicamente entre registros. / The 146,831,097-byte JSONL is split into five independent gzip parts, only at record boundaries.

| Archivo / File | Líneas originales / Original lines | Bytes | SHA-256 gzip |
| --- | --- | ---: | --- |
| [forja16_eventos_0001-0316.jsonl.gz](forja16_eventos_0001-0316.jsonl.gz) | 1–316 | 6055298 | `3a0967de40fa0295de1472085c2cb0f65cd4a18560fb27132c81f5fce2a8bd4f` |
| [forja16_eventos_0317-0565.jsonl.gz](forja16_eventos_0317-0565.jsonl.gz) | 317–565 | 6260257 | `1d13f3820c6fb39e6b1b9eb16784194a8f5943c85fcd8ce5b0c9995b4f99547c` |
| [forja16_eventos_0566-0848.jsonl.gz](forja16_eventos_0566-0848.jsonl.gz) | 566–848 | 6512779 | `51618b3b9d74ec3a50d94f75f1289cf59bb5e5d43c3260a7f34c47d8d70c3212` |
| [forja16_eventos_0849-1157.jsonl.gz](forja16_eventos_0849-1157.jsonl.gz) | 849–1157 | 6465144 | `764e2d37e67f18224b4258cd5c056be2f2e046af63aabfdbaafc330ab4c1773b` |
| [forja16_eventos_1158-1269.jsonl.gz](forja16_eventos_1158-1269.jsonl.gz) | 1158–1269 | 3135312 | `1bc56719d7ac2b1effdc17aefd310a634dc16d4e863a4b491973866efd08a9d1` |

Concatenar la descompresión en el orden indicado reproduce exactamente el original (1269 registros), verificado por SHA-256. / Concatenating decompressed parts in order reproduces the exact 1269-record original, verified by hash.

```bash
gzip -dc forja16_eventos_0001-0316.jsonl.gz forja16_eventos_0317-0565.jsonl.gz forja16_eventos_0566-0848.jsonl.gz forja16_eventos_0849-1157.jsonl.gz forja16_eventos_1158-1269.jsonl.gz > 'forja16_eventos(3).jsonl'
gzip -dc 'camino_metodos(3).jsonl.gz' > 'camino_metodos(3).jsonl'
tar -xzf Forja16_Prueba6_registros_auxiliares.tar.gz
# ideas_estado(5).json ya está conservado, con otro nombre, en el archivo de prueba 3:
tar -xOf ../prueba_03/Forja16_Prueba3_registros_auxiliares.tar.gz 'ideas_estado(4).json' > 'ideas_estado(5).json'
```

La última instrucción requiere descargar también el [comprimido de prueba 3](../prueba_03/Forja16_Prueba3_registros_auxiliares.tar.gz). Su miembro tiene la misma huella que el recibido para prueba 6; se evita duplicarlo. / The last command requires the linked Trial 3 archive; its member has the same hash as the Trial 6 file, avoiding duplication.

## Observaciones conservadas / Recorded observations

El diario acredita U58 y U60 aplicados en esta campaña, no un contrafactual del paso abortado en prueba 1. GPQA checkpoint 60: 58/198 frente a 49/198 base (19 ganadas, 10 perdidas, p McNemar 0.13605), observación favorable no concluyente. / U58 and U60 were applied in this campaign, not a counterfactual of the aborted Trial 1 step. GPQA checkpoint 60 reports 58/198 vs 49/198 base (19 gains, 10 losses, McNemar p 0.13605), favorable but inconclusive.

## Originales / Originals

| Archivo recibido / Received file | Bytes | SHA-256 original |
| --- | ---: | --- |
| `acogida(9).json` | 1585 | `c2aafac34a8088dc6e3781f9fdaedd6e14c3afb61bb2c00d7bbc532b50f94d69` |
| `CAMBIOS_Forja16_Prueba5_a_Prueba6.diff` | 45821 | `8fb3007e62c218eaa81c968d3cbf821a7f0d12098549b4a7e218237283854acd` |
| `camino_metodos(3).jsonl` | 56394845 | `33972e027976852c005b4a50a35421cd013ecaa281873f432a755cd9407cd94d` |
| `contrato_capacidades(20270101-090111).json` | 8148 | `ce5395c9c7c8c1360acfb348772959c87ec5cd3ca485473cb63e43462b150203` |
| `entendimiento_agio(3).jsonl` | 698320 | `fc23c1e4f56d2bdeaa95d5b49934fe32e59d46a6c73320c536a54bd5c5f00d68` |
| `estado_controlador_ultimo(5).json` | 442205 | `075ad083dda8940c51a7f2e34cd3e9d0b8af3c72a5de601d98ea155b5b3c7dd9` |
| `Forja16_AGIO_Prueba6_REVISION_v13.py` | 349462 | `acca19340995fdd0d39381124e00c040101d0da6c9a7e542265f795d0d55b0f7` |
| `forja16_eventos(3).jsonl` | 146831097 | `6b5b3ac808e09dfe609bc387544d119f56ac08cd7a673c10728fd203ffef2ce0` |
| `FORJA16_P7_PLAN_MEMORIA_PENDIENTE_v1.txt` | 19727 | `abd5839562174594f84b623eae81108f48e223e0beff291ab1eddedf931dc718` |
| `FORJA16_P8_PLAN_EXPLORACION_LR_v4.txt` | 44358 | `260a372b9365e21925a30408743289b934fae8a29ecf3b04103a146eed91839a` |
| `ideas_estado(5).json` | 4607 | `21a6c8f1ffda381e974e26d9773d62a475688de2eb2b4bc6935f161c661d8cc9` |
| `logsygpqaforja16_prueba6.txt` | 314731 | `5534d827f1e74ef562e8ad725fb53363f37710614b1226915d1e39a04fd03295` |
| `monitor_Z6_RAM_20261115_213052.csv` | 1176555 | `66ebacff8d45dc7474734526ffb8fc85b3d9836f1e283666c5b275d57d57c398` |

Los 13 archivos se comprobaron frente al repositorio, comprimidos y pruebas anteriores; 12 aportan contenidos nuevos y uno coincide con el estado de ideas de prueba 3 y 4. Los tres JSONL se analizaron (1269, 1757 y 116 entradas) sin errores de decodificación. La revisión de credenciales, correos y fragmentos personales reconocibles no encontró coincidencias que requiriesen modificar los originales de esta tanda. Los archivos comprimidos fueron contrastados con sus huellas descomprimidas. Los textos de los testigos son salidas de modelo, no instrucciones operativas ni afirmaciones verificadas; no se ejecutó el entrenamiento. / All 13 files checked against the repository, archives and prior trials; 12 add new content and one matches the earlier ideas state. The three JSONL files parsed without errors. Screening found no recognizable private excerpts or secrets requiring alterations. Compressed files verified against original decompressed hashes. Witness texts are model outputs, not operational instructions or verified claims; no training was run.

Procedencia / Provenance: carpeta de prueba 6 recuperada por Adri y contrastada por Ayo, 01/01/2027.
