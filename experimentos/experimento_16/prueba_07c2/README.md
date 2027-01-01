# Forja 16 — Prueba 7C2 / Trial 7C2

Recuperación histórica por Adri y revisión por Ayo, 01/01/2027. Campaña del 17–18/11/2026, ID `20261117T175813289717Z-78341011`. Última prueba de Forja 16 según Adri, que recuerda que la 7C anterior duró una época. Se conserva el diff de 7C (v15) a 7C2 (v16), no el registro original de ejecución de 7C.

Historical recovery by Adri and review by Ayo, 2027-01-01. Run of 2026-11-17–18, ID above. Last Forja 16 trial according to Adri, who recalls that the previous 7C lasted one epoch. The 7C-to-7C2 diff is preserved, not the original 7C run log.

[Ficha de ejecución / Run sheet](FICHA_EJECUCION.md): condiciones, campos desconocidos y frontera del fallo / conditions, unknown fields and observed failure boundary.

## Diseño / Design

- [Fuente v16 / v16 source](../../../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py).
- [Diferencias v15→v16 / Diff](../../../forja/historico/forja16/prueba_07c2/CAMBIOS_Forja16_Prueba7C_a_Prueba7C2_v16.diff).
- [LEEME histórico / Historical README](../../../forja/historico/forja16/prueba_07c2/LEEME_Forja16_Prueba7C2_EUNOIA_v16.txt) y dos anotaciones recuperadas sobre preguntas de las piezas y principios comunes. Son documentos de diseño, no resultados certificados; el supertest mencionado no se aporta aquí. No se verificó la identidad byte a byte del programa ejecutado. / Two recovered notes on capacity questions and common principles; design documents, not certified results. Mentioned supertest not supplied here. Executed source byte identity not verified.

## Evidencia / Evidence

- 2530 eventos, 3666 registros de Entendimiento y 193 de Camino; 24 épocas completas, 96 updates aplicados y terminación manual. / 2530 events, 3666 Entendimiento and 193 Camino records; 24 completed epochs, 96 applied updates, then manual interruption.
- 96 eventos de perfil del actualizador `ACTUALIZADOR_FASES_C2` y 96 de monitor interno `MONITOR_AGIO_C2_UPDATE`. Ablación de memoria pendiente OFF, 1,819,312 muestras sombra declaradas, sin fichero FP64. / 96 updater profiling and 96 internal monitor events; pending-memory ablation OFF, 1,819,312 declared shadow samples, no FP64 file.
- 24 checkpoints declarados, 16 eventos de archivado; fallo al archivar checkpoint-68 por KeyboardInterrupt, original conservado según registro. No implica reanudación exacta. / 24 declared checkpoints, 16 archival events; checkpoint-68 archival interrupted with original retained per log. Exact resume not established.
- **Regresión histórica / Historical regression:** E21 loss terminal 1.5791/1.6136; E22 1.6085/1.7609, pero testigos internos de 128 tokens pasan de 1.85–2.79 a 14.63–14.98 (seq 2180 y 2290). En E23 loss terminal 11.8072/9.4392. Desde E22 aparecen secuencias repetitivas o degradadas en los cinco testigos generativos; E23–E24 muestran repetición extrema. Es evidencia de deterioro observado, no identificación de una causa única. / E22 internal witness loss spikes despite only modest change in terminal training loss; E23 terminal loss sharply rises. E22–24 generated witnesses degrade; this is observed deterioration, not attribution of cause.
- Las respuestas generadas no son afirmaciones verificadas de identidad, historia, conciencia o recomendaciones de seguridad. No ejecutar sus comandos. / Generated responses are not verified claims of identity, history, consciousness or security recommendations. Do not execute their commands.

## Inventario / Inventory

| Archivo original / Original file | Bytes | SHA-256 | Conservación / Preservation |
|---|---:|---|---|
| `CAMBIOS_Forja16_Prueba7C_a_Prueba7C2_v16.diff` | 43598 | `69e533c375f79bbfab75708b87ff2a8c8d80055754873edede409b200ef80304` | fuente/documentación / source & notes |
| `Documento sin título(2)` | 788 | `19ca60b66ca5acf1a41367311f4fb6781effa874fe7e184db57ca3b0ecd018f3` | fuente/documentación / source & notes |
| `Forja16_AGIO_Prueba7C2_EUNOIA_v16.py` | 409165 | `1b7db095263549020427f7654bd96a94d78aee2ce6d9c60cfb18b7eb1dc91643` | fuente/documentación / source & notes |
| `LEEME_Forja16_Prueba7C2_EUNOIA_v16.txt` | 4113 | `ff1ece19b37c4f4a856faa4316fb3d5437b4f76efdb1372ad5d3b128a7b4e59a` | fuente/documentación / source & notes |
| `acogida(20270101-091652).json` | 1590 | `2f0e6b777c1846a27f33343a0e77f6951772a0ed1ec8c0267901f52ad8f08b09` | tar.gz auxiliar |
| `camino_metodos(5).jsonl` | 104476731 | `2eee93c33c61a5b826d49da30c5b43f6e55d1f2638933bbd5efb66f63ff55320` | partes gzip / gzip parts |
| `contrato_capacidades(20270101-091652).json` | 8305 | `e20dd68020c518c5e1d6a494acd1645bb317d2f557acade2fd26228e97d7519d` | tar.gz auxiliar |
| `entendimiento_agio(5).jsonl` | 1467140 | `2348744ea81dc2afdb203b503230ea6a91dae460133b3b6b6a4be5e46d8a4e24` | tar.gz auxiliar |
| `estado_controlador_ultimo(7).json` | 1035496 | `1ca35c71c2778fcc9ffa363e476667c304e8a935213d0c3e92dced0706c24ce5` | tar.gz auxiliar |
| `forja16_eventos(5).jsonl` | 247217418 | `d8864f336653b30945a2f2fc705f30af11b3103be388f05654cd874f85713f45` | partes gzip / gzip parts |
| `ideas_estado(7).json` | 4610 | `819fff93da1bb3cd35a240e3abb73d7355cfb0113d5c54d9d8c9fa2ebaa5efc2` | estado ideas previo / prior ideas state |
| `listadePIEZAS` | 2615 | `199e4065b082738712549f31c43bfd10d409490c508d31dcc91064f49f61b52b` | fuente/documentación / source & notes |
| `logsterminal` | 338281 | `79d3d971f022e63786c0381d409fd382b8c5e5c30c95f3fa673bae45771665ad` | tar.gz auxiliar |
| `monitor_Z6_RAM_20261117_190309.csv` | 1411458 | `4f8326f5bc462d3a76511284fc0abe1591c99720e86446f9cfa80db5e3051dd4` | tar.gz auxiliar |

## Reconstrucción / Reconstruction

Desde esta carpeta / From this folder:

```bash
gzip -dc forja16_eventos_p01.jsonl.gz forja16_eventos_p02.jsonl.gz forja16_eventos_p03.jsonl.gz forja16_eventos_p04.jsonl.gz forja16_eventos_p05.jsonl.gz forja16_eventos_p06.jsonl.gz forja16_eventos_p07.jsonl.gz forja16_eventos_p08.jsonl.gz > "forja16_eventos(5).jsonl"
gzip -dc camino_metodos_p01.jsonl.gz camino_metodos_p02.jsonl.gz camino_metodos_p03.jsonl.gz camino_metodos_p04.jsonl.gz > "camino_metodos(5).jsonl"
tar -xzf Forja16_Prueba7C2_registros_auxiliares.tar.gz
tar -xOf ../prueba_07ab/Forja16_Prueba7AB_registros_auxiliares.tar.gz "ideas_estado(6).json" > "ideas_estado(7).json"
```

Se conservan los nombres originales de las notas, incluso cuando no llevan extensión; el estado de ideas es idéntico al de [7AB](../prueba_07ab/) y no se duplica. / Original note names are kept even without extensions; identical ideas-state bytes are referenced instead of duplicated.

### `forja16_eventos(5).jsonl`

| Parte / Part | Líneas originales / Original lines | Bytes | SHA-256 comprimido / compressed |
|---|---:|---:|---|
| forja16_eventos_p01.jsonl.gz | 1–393 | 6211200 | `fd62b01ff61bcb8a57882fe698262fbdde2ec5271cfd5555a388bba9fef2551b` |
| forja16_eventos_p02.jsonl.gz | 394–709 | 6348569 | `c73c3ca6f541b1b56754e34652821c476b6bae8eb59dfbad4e7431aa2e761d0e` |
| forja16_eventos_p03.jsonl.gz | 710–1018 | 6654989 | `95841667c035f244f19565a8c6e5b39449655be7a2c2f670557bd2e93bb9512a` |
| forja16_eventos_p04.jsonl.gz | 1019–1330 | 6705816 | `bc599ae482b23b5d7efebacb807ab78c1559d6decbeb437430404f6e50d65b55` |
| forja16_eventos_p05.jsonl.gz | 1331–1700 | 6547791 | `aafa30d5859b56fba3f0b4d16b9a7e51fcbb578c37c4b7dc1054907e577d4477` |
| forja16_eventos_p06.jsonl.gz | 1701–2066 | 6555189 | `0b890c1d328ddd3822d10e9f9c51011fd831ee5434fb6b39382f887e9e2013fa` |
| forja16_eventos_p07.jsonl.gz | 2067–2405 | 6505731 | `273afca8a6df3847abdee9ea909b5b0f93eb3c2febf56b065a02ac506cc5a659` |
| forja16_eventos_p08.jsonl.gz | 2406–2530 | 3259322 | `8882e15ad36b5d72c69c80eefb25c414506f791a5ef97901353e748bc655a3e1` |

### `camino_metodos(5).jsonl`

| Parte / Part | Líneas originales / Original lines | Bytes | SHA-256 comprimido / compressed |
|---|---:|---:|---|
| camino_metodos_p01.jsonl.gz | 1–76 | 4103072 | `a7e84cf96238d6978383eeb665517949c6886b8dcee871507fe7ad38dfc91c78` |
| camino_metodos_p02.jsonl.gz | 77–125 | 4563740 | `861b9150780823662664f80d74ef221447c145322b6abc2b8b398534daf55951` |
| camino_metodos_p03.jsonl.gz | 126–183 | 4590833 | `5e018cbbc2c8734e4591523d5d53ab331a325d74681c1eff403f14ea844e21fb` |
| camino_metodos_p04.jsonl.gz | 184–193 | 1363882 | `8feb83a3c5f7fcbb76dc4db1a5fa1667a08aafd68d5327497e1af22a4036cd0e` |

`Forja16_Prueba7C2_registros_auxiliares.tar.gz`: 430006 bytes, SHA-256 `55c8ea03bad45ba6ffad804c684b3eadd9996ea79eadcd7f264f22d8bf73c69c`.

Se verificó la reconstrucción exacta de los 14 archivos por SHA-256. Revisión de privacidad: patrones de contactos, secretos, referencias privadas conocidas y texto de respuestas generadas. Coincidencias de IP fueron ejemplos genéricos de red, no direcciones personales reconocidas. No se detectó información que requiriese redacción; no es una garantía exhaustiva. / Exact reconstruction of 14 files verified; screening covered contact patterns, secrets, known private references and generated responses. IP matches were generic network examples, not recognizable personal addresses. No identified redaction requirement; not an exhaustive guarantee.
