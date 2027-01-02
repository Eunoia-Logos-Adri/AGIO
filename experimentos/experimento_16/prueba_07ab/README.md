# Forja 16 — Prueba 7 AB / Trial 7 AB

[Ficha de ejecución / Run sheet](FICHA_EJECUCION.md): condiciones, campos desconocidos y frontera observada / conditions, unknown fields and observed boundary.

Recuperación histórica por Adri y revisión por Ayo, 01/01/2027. Campaña del 16–17/11/2026, identificador `20261116T215553299151Z-63739a7a`. Penúltima prueba de la Forja 16 según recuerda Adri; queda una prueba 7c posterior. Fuente asociada: [v14 Observatorio](../../../forja/historico/forja16/prueba_07ab/Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py). No se acredita identidad byte a byte del programa ejecutado durante la campaña.

Historical recovery by Adri and review by Ayo, 2027-01-01. Run of 2026-11-16–17, ID as above. Penultimate Forja 16 trial according to Adri's recollection, followed by 7c. The linked v14 source is associated with the trial, not proven byte-identical to the executed program.

## Evidencia / Evidence

- 481 eventos, 705 registros de Entendimiento y 36 de Camino; 20 updates aplicados y cinco épocas completas. El registro termina después del inicio de E6, en pérdida previa al update 21; no acredita aplicación de U21 ni la causa de la terminación. / 481 events, 705 Entendimiento records, 36 Camino records; 20 applied updates and five completed epochs. Log ends at pre-update loss for U21 after E6 starts; neither application nor termination cause is established.
- `P7AB_ABLACION_MEMORIA_PENDIENTE`: modo OFF, archivo FP64 no creado, 4074 muestras sombra declaradas. Es evidencia de configuración observada, no prueba causal de un efecto. / OFF, no FP64 file created, 4074 declared shadow samples; observed configuration, not causal evidence.
- Cinco checkpoints declarados (4, 8, 12, 16, 20); anotación de guardar modelo solamente, sin optimizer.pt. No implica reanudación exacta. / Five declared checkpoints, model only, no optimizer.pt; exact resumption not established.
- GPQA, según informe terminal (no se aportan predicciones individuales): base 49/198; checkpoints 4, 8, 12, 16 y 20: 52, 51, 50, 53 y 53/198 respectivamente. Para cp20, 13 ganadas, 9 perdidas, McNemar p=0.52347. No demuestra una mejora general ni causalidad de la ablación. / Terminal report only (individual predictions not supplied); no demonstrated general improvement or ablation causality.
- Los textos generados son observaciones del modelo, no afirmaciones verificadas de identidad, historia, conciencia o recomendaciones de seguridad. No ejecutar comandos de las respuestas. / Generated texts are observations, not verified claims of identity, history, consciousness or security recommendations. Do not execute commands in responses.

## Inventario original / Original inventory

| Archivo / File | Bytes | SHA-256 | Conservación / Preservation |
|---|---:|---|---|
| `FORJA16_P8_PLAN_EXPLORACION_LR_v4(1).txt` | 44358 | `260a372b9365e21925a30408743289b934fae8a29ecf3b04103a146eed91839a` | plan P8 ya disponible / existing P8 plan |
| `Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py` | 364265 | `16a1731770ce66f6002836d3c530eb9b1d2051bbfa182e28c268ea5fedb16542` | fuente / source |
| `acogida(10).json` | 1594 | `70641f8f2f37c300d741b52bc64583fe484000c74fb4db4acd4bb16d773d6542` | tar.gz auxiliar |
| `camino_metodos(4).jsonl` | 6309309 | `219f32c69a98ae4e35103366dd3d42d06dad4c5576b959849404e2cbae56fff6` | gzip |
| `contrato_capacidades(20270101-090912).json` | 8315 | `373a6b4f81bbc3bfc3f49287abaf85991a8092cd9d668e0eb27a76373f27292a` | tar.gz auxiliar |
| `entendimiento_agio(4).jsonl` | 281028 | `25efdbb7cd8a32c512f39655a0a021f88eba8e2842154d351d82484f211a6eaf` | tar.gz auxiliar |
| `estado_controlador_ultimo(6).json` | 379136 | `449ba10ea34a11e0785b5ca39f9c86cbb7ade909fbac83e1539282b48beb8aae` | tar.gz auxiliar |
| `forja16_eventos(4).jsonl` | 48994436 | `2a40af1936c473da0022baf4e741fff25df1039b85657b08bbfa3f2865368b3e` | partes gzip / gzip parts |
| `ideas_estado(6).json` | 4610 | `819fff93da1bb3cd35a240e3abb73d7355cfb0113d5c54d9d8c9fa2ebaa5efc2` | tar.gz auxiliar |
| `logsterminalygpqaForja16_prueba7ab` | 110427 | `3c0e82486696e89c44ef6122422cf45b4e65b1d81ff07bc1068bfcc219878dea` | tar.gz auxiliar |
| `monitor_Z6_RAM_20261116_230725.csv` | 337311 | `ad639adce04d56fd125171eedb56ab5f85144bf1d00f3213843c050d68c75915` | tar.gz auxiliar |

## Reconstrucción / Reconstruction

Dentro de esta carpeta, en un directorio de trabajo separado / Within this folder, use a separate working directory:

```bash
gzip -dc forja16_eventos_p01.jsonl.gz forja16_eventos_p02.jsonl.gz > "forja16_eventos(4).jsonl"
gzip -dc camino_metodos.jsonl.gz > "camino_metodos(4).jsonl"
tar -xzf Forja16_Prueba7AB_registros_auxiliares.tar.gz
cp "../planes/FORJA16_P8_PLAN_EXPLORACION_LR_v4.txt" "FORJA16_P8_PLAN_EXPLORACION_LR_v4(1).txt"
```

El plan P8 es idéntico al [ya publicado](../planes/FORJA16_P8_PLAN_EXPLORACION_LR_v4.txt); se conserva una sola copia y se registra el nombre de esta entrega. No se atribuye una ejecución a ese plan. / Identical to the existing plan; one copy retained, incoming name recorded. No execution attributed.

| Parte gzip / gzip part | Líneas originales / Original lines | Bytes | SHA-256 comprimido / compressed |
|---|---:|---:|---|
| forja16_eventos_p01.jsonl.gz | 1–359 | 6170251 | `62aeaff2f21e7f7bbd7ce9c1726a205638ac9ea88b8d4d9fa7e172c4aa21a957` |
| forja16_eventos_p02.jsonl.gz | 360–481 | 3095080 | `a8dbe4c286a5aa8c87d41687df3d4ed2225736db88f771c7bdd518f8f188b0df` |

- `camino_metodos.jsonl.gz`: 697079 bytes, SHA-256 `372439607301ac893cf4fd27f9717a56992790d59f858fd61c4491c1a78401fb`.

- `Forja16_Prueba7AB_registros_auxiliares.tar.gz`: 130924 bytes, SHA-256 `9c536baaf06fb401ecee1f66baa5dc5c216813ecda08f2b8526188675e16cf1a`.

Se verificó la reconstrucción exacta de cada original (incluido el plan ya existente) por SHA-256. Revisión de privacidad: búsqueda de patrones de credenciales, contactos y referencias privadas conocidas, y revisión de las respuestas generadas; no se detectaron coincidencias reconocibles que requiriesen redacción. No constituye garantía exhaustiva. / Exact reconstruction verified by SHA-256. Privacy screening covered credential/contact patterns, known private references and generated responses; no recognizable match requiring redaction was found. Not an exhaustive guarantee.
