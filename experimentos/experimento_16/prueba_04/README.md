# Forja 16 — Prueba 4 / Trial 4

[Ficha de ejecución / Run sheet](FICHA_EJECUCION.md): condiciones, campos desconocidos y frontera observada / conditions, unknown fields and observed boundary.

Campaña / Campaign: `20261115T115810517083Z-31873678` (15/11/2026). Los eventos registran cuatro épocas completas, 16 updates aplicados y cuatro eventos CHECKPOINT; consta inicio de época 5 e INTERRUPCION_MANUAL a U16. El estado del controlador indica epoch 4, checkpoint_reanudable=false. / Events record four complete epochs, 16 applied updates and four CHECKPOINT events; epoch 5 started and manual interruption at U16 is recorded. Controller state indicates epoch 4, checkpoint_reanudable=false.

## Navegación / Navigation

- [Código entregado / Supplied source](../../../forja/historico/forja16/prueba_04/Forja16_AGIO_Prueba4_REVISION_v11.py).
- [Comprimido original / Original archive](parAyoinfo_forja16_prueba4.tar.gz) — 7.065.062 bytes / bytes; SHA-256 `3753c82a89a4f914b2693eed64039d0f8c1df76043c723584374d7262a39ae51`. Contiene nueve archivos en la carpeta `parAyoinfo_forja16_prueba4/`; el archivo tar.gz se conserva byte a byte, sin recompresión. / Contains nine files in the named directory; original tar.gz preserved byte for byte without recompression.

## Observaciones conservadas / Recorded observations

El diario contiene 283 eventos, Entendimiento 333 entradas y Camino 28; los tres JSONL se decodificaron sin errores. Se registran 12 ATMA_CONTRASTE_CALCULO, seis ATMA_COSTE_FISICO_OBSERVADO y dos ATMA_PROPUESTA_CONJUNTO. El GPQA del checkpoint 16 registra 52/198 frente a 49/198 base (13 ganadas, 10 perdidas, McNemar p 0.67764). No se acredita una mejora causal ni cobertura de una campaña extensa. / The three JSONL files parsed without errors; event types and GPQA results above are recorded observations, not proof of causal improvement or coverage of a long run.

## Originales / Originals

Los miembros del comprimido conservan sus nombres y bytes. / Archive members retain original names and bytes.

| Archivo recibido o miembro / Received file or member | Bytes | SHA-256 original |
| --- | ---: | --- |
| `acogida.json` | 1582 | `47dbfbec5424461d0c7ec3cf78cbaf689d43ef24c00d3f9d60b5ce61e608fd97` |
| `camino_metodos.jsonl` | 1302310 | `01e5ce4588fc621ccf2ac96ad40ac9972db46bcc7a39bc1ee572ec6b20657e25` |
| `contrato_capacidades.json` | 7410 | `d502471b38dda3052491e39021dd1b43fd86f94b5452400639b1aa709d080797` |
| `entendimiento_agio.jsonl` | 120702 | `aa7cbfd71ab9716ffd2bc77537c93163f9e7530216347b0c43b0bf9b32e7a695` |
| `estado_controlador_ultimo.json` | 273414 | `d8f49acc44a855cded7fe6602fb600b93783f564b4db6cb514cb5aa88fd53be6` |
| `Forja16_AGIO_Prueba4_REVISION_v11.py` | 329436 | `5d8a112879116a716df5180977e361c39fffdbde40eace6aa7fc2302f29ef577` |
| `forja16_eventos.jsonl` | 37349141 | `90cb5e42f98b6bd2fc53cda2a02e55968ebf89287cc29bf4fae5d680e887e37d` |
| `ideas_estado.json` | 4607 | `21a6c8f1ffda381e974e26d9773d62a475688de2eb2b4bc6935f161c661d8cc9` |
| `logsterminaforja16prueba4.txt` | 93857 | `e46495780259ea37843b9fa87a77ba13a6aff5baa30bde7a7dd4c9ef5333b0ce` |
| `monitor_Z6_RAM_20261115_130820.csv` | 293349 | `754743ac92f5a0e8b6a262f68775f33bf26de1dd4f1d02ccbf4cc28d1e63a615` |

Se comprobó cada miembro frente a los archivos existentes y las pruebas 1–3. `ideas_estado.json` coincide byte a byte con `ideas_estado(4).json` del comprimido de prueba 3; se conserva dentro del original de prueba 4 para no alterar su procedencia y no se publica una copia adicional suelta. Los demás son nuevos. La revisión de credenciales, correos y fragmentos personales reconocibles no encontró coincidencias que requiriesen modificar esta tanda. Los textos de los testigos son salidas de modelo, no instrucciones operativas ni afirmaciones verificadas; no se ejecutó el entrenamiento. / Each member was checked against existing files and prior trials. The ideas state matches the Trial 3 version byte for byte; it stays inside the original Trial 4 archive to preserve its provenance, without publishing an additional loose copy. Other members are new. Screening found no recognizable private excerpts or secrets requiring changes. Witness texts are model outputs, not operational instructions or verified claims; no training was run.

Procedencia / Provenance: carpeta de prueba 4 recuperada por Adri y contrastada por Ayo, 01/01/2027. La fuente coincide en nombre con el comando de lanzamiento, sin huella de la fuente ejecutada. / Trial 4 folder recovered by Adri and checked by Ayo. Source name matches the launch command, without a hash of the executed source.
