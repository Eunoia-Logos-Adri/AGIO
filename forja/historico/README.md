# Forjas históricas / Historical Forges

Versiones de código conservadas con su nombre y contenido originales. No sustituyen la Forja actual ni acreditan por sí mismas qué fuente se ejecutó en una campaña.

Code versions preserved with their original names and contents. These are historical snapshots, not the current Forge or proof of the exact source executed in a run.

## Experimento 3 / Experiment 3

Registros recuperados por Adri el 31/12/2026 y contrastados por Ayo. Los nombres de las 18 evaluaciones GPQA del 19/09/2026 coinciden con los del archivo JSONL ya publicado; la tabla identifica 108 updates, seis por época, y LR inicial 9e-6. / Records recovered by Adri on 2026-12-31 and checked by Ayo. All 18 GPQA evaluation filenames dated 2026-09-19 match those in the existing JSONL archive; the table identifies 108 updates, six per epoch, and initial LR 9e-6.

- [Registro público / Public log](../../experimentos/experimento_03/forja9e-6.txt) — SHA-256 original `40961b1b60ad016c293b3dc5d7c979f8d6046cfa634cbdd42ab55095284de9f1`; copia pública / public copy `84ddb11f486ffa0a5d1556f6db13a0dd52cba5eb2b8af89d0658d90a0009c2ad`. Rectificación 31/12/2026: se omitió un fragmento del Cimiento en línea 98 por privacidad, sin alterar los datos experimentales ni la numeración. / One Foundation excerpt on line 98 was omitted for privacy; experimental data and line numbering unchanged.
- [Tabla E01–E18](../../experimentos/experimento_03/forja9e-6_tabla_E01-E18.txt) — SHA-256 `1501511df4e28b2695732eea61334bb2c3239b0f679145d120148cea72c28704`.
- Evidencias ya publicadas / Previously published evidence: [`updatesExperimeto3`](../../experimentos/updatesExperimeto3) y / and [`jsonl.Experimento3.tar.gz`](../../experimentos/jsonl.Experimento3.tar.gz).

### Fuentes recuperadas, ejecución no determinada / Recovered source files, exact run unresolved

Adri las recuperó junto a los registros anteriores. Sus parámetros iniciales indican LR 1.7e-5 y 30 épocas, distintos del registro 9e-6/18 épocas. Se preservan sin atribuirles esa ejecución. / Adri recovered these alongside the records above. Their initial parameters specify LR 1.7e-5 and 30 epochs, distinct from the 9e-6/18-epoch record. They are preserved without attributing that run to them.

- [`forja_phronesis_hitos_obligatorios_v2.py`](forja_phronesis_hitos_obligatorios_v2.py) — SHA-256 `078e7a50619a357f58949677e0c2b8924607a1f3c38ffe69b714e503e8226fd9`.
- [`forja_pichi_eunoia_carry_SHADOW_2D_CARRY300_MINICHAT_REINICIAR_TEMPLADO_SELECTOR_FUSIBLE.py`](forja_pichi_eunoia_carry_SHADOW_2D_CARRY300_MINICHAT_REINICIAR_TEMPLADO_SELECTOR_FUSIBLE.py) — SHA-256 `0bfd6247b3b7bb2a3485e458ba3bf3feaa063f03f38e03786379c8b2175d3009`.

## Experimento 5 / Experiment 5

- Fuente / Source: [`forja_experimento5_Dolphin_AIE_posicion_neutral_v3.py`](forja_experimento5_Dolphin_AIE_posicion_neutral_v3.py) (124563 bytes).
- SHA-256: `d8fac1c9efe466debdfb2f62da78cbd954b049ce3f5dd2975b1b3b9d32291e86`.
- Registros relacionados / Related records: [`Experimento5_`](../../experimentos/Experimento5_) (26–27/09/2026). El registro público contiene los logs y las comparaciones GPQA aportados por Adri, con un preámbulo adicional. No se duplican aquí. / The public record includes the logs and GPQA comparisons supplied by Adri, with an additional preamble. They are not duplicated here.
- Procedencia / Provenance: archivo recuperado por Adri y contrastado con el repositorio por Ayo, 31/12/2026. La correspondencia exacta del código con la ejecución histórica no se ha verificado. / File recovered by Adri and checked against the repository by Ayo, 2026-12-31. Exact correspondence between this code and the historical run has not been verified.

## Experimento 6 / Experiment 6

- Fuente / Source: [`forja_E6_Dolphin_AIE_Sin_Cadenas_6bloques_Pichi_Simetrico_LR1e-4.py`](forja_E6_Dolphin_AIE_Sin_Cadenas_6bloques_Pichi_Simetrico_LR1e-4.py) — SHA-256 `b5ee5310dd2f88062650f7f39d01e853d0509e27577378feed7802534fbb9dde`.
- Prueba de contrato / Contract test: [`test_completo_forja_E6_LR1e-4.py`](test_completo_forja_E6_LR1e-4.py) — SHA-256 `10bdb305e285adaa4dbef7cbdc4d1cd1b07cdd24c5080a394899976668ea243f`. La prueba referencia el nombre exacto de la fuente vecina; ambas fuentes se analizaron sintácticamente, sin ejecutar el test ni entrenar. / The test references the exact adjacent source name; both files were parsed for syntax, with no test or training run.
- Evidencia / Evidence: [`EXPERIMENTO6_logs-gpqas_exp6.txt`](../../experimentos/EXPERIMENTO6_logs-gpqas_exp6.txt) — idéntico byte a byte al registro aportado por Adri; no se duplica. LR inicial de 1e-4 coincide con la fuente, sin acreditarse que sea exactamente el archivo ejecutado. / Byte-identical to the log supplied by Adri; not duplicated. Initial LR 1e-4 matches the source, without establishing exact executed-file identity.
- Procedencia / Provenance: archivos recuperados por Adri y contrastados por Ayo, 31/12/2026.

## Experimento 7 / Experiment 7

- Fuente / Source: [`forja_E7_SIN_CADENAS_CORREGIDA.py`](forja_E7_SIN_CADENAS_CORREGIDA.py) — SHA-256 `ad164d2be751a91fc62ece1aafb1b79f5295a13a7f47eda7b806fd7b1c7278cc`.
- [`SUPERTEST_E7_SUELO_LIMPIO_Z6.py`](SUPERTEST_E7_SUELO_LIMPIO_Z6.py) — SHA-256 `5ba6d2e073add067b9b2b6941f198a0b19b165dee396461ff1021f6cc6c293dc`. Admite la ruta de una fuente como argumento; su ruta predeterminada es histórica, de Z6. / Accepts a source path as an argument; the default is a historical Z6 path.
- [`MICROTEST_INTEGRACION_E7.py`](MICROTEST_INTEGRACION_E7.py) — SHA-256 `6261b143c5f0030a4e8d8220f349e796cf1ad051be0f3bb57b0eec85af78df35`. Prueba de integración Trainer–Accelerate–AIE, según su propia cabecera. / Trainer–Accelerate–AIE integration test according to its header.
- Evidencia / Evidence: [`Experimento7`](../../experimentos/Experimento7) ya contiene íntegramente el registro `Experimento7(2)` con cinco saltos de línea adicionales al principio y al final; no se duplica. / Already contains the complete supplied record with five extra line breaks at the start and end; not duplicated.
- Procedencia / Provenance: archivos recuperados por Adri y contrastados por Ayo, 31/12/2026. Se verificó la sintaxis de los tres Python sin ejecutarlos. Sin atribuir a esta fuente una ejecución concreta sin su huella. / The three Python files were parsed for syntax without execution. No exact-run identity is asserted without its hash.

## Experimento 8 / Experiment 8

- Fuente / Source: [`FORJA8_Eunoia_Agio_SinCadenas.py`](FORJA8_Eunoia_Agio_SinCadenas.py) — SHA-256 `d0ce395daa049eaef07d807a573b0947926ef07371207ad3174f111c30771562`.
- Registro / Log: [`forja8_log_20261005.txt`](../../experimentos/experimento_08/forja8_log_20261005.txt) — SHA-256 `229c4308038440421f4c403c9be0e305b522f0ebe01c1b6b2edb632467729663`. Original recibido como «Documento sin título»; nombre descriptivo para navegar, bytes conservados. / Received as «Documento sin título»; descriptive filename, original bytes preserved.
- Observación / Observation: el registro del 05/10/2026 muestra dos actualizaciones de 180 previstas, LR 1.0, loss 1.9415314 y 12.1963825 en bloques sucesivos, y termina en Ctrl+C. No demuestra por sí solo la causa del cambio ni un contraste sobre el mismo bloque. / The 2026-10-05 record shows two of 180 planned updates, LR 1.0, loss 1.9415314 and 12.1963825 in successive blocks, and ends with Ctrl+C. This does not establish cause or same-block comparison.
- Relación / Relation: [`Experimento8 y >9<`](../../experimentos/Experimento8%20y%20%3E9%3C) conserva la reflexión del 06/10/2026 sobre el fracaso de E8 y la experimentación posterior. / Preserves the 2026-10-06 reflection about E8 failure and subsequent experimentation.
- Procedencia / Provenance: archivos recuperados por Adri y contrastados por Ayo, 31/12/2026; sintaxis de la fuente comprobada sin ejecutarla. No se acredita identidad exacta de fuente ejecutada. / Source syntax checked without execution; exact executed-source identity remains unverified.

## Experimento 9 / Experiment 9

Dos fuentes distintas, ambas LR fijo 1e-3 y tres bloques deseados. / Two distinct sources, both fixed LR 1e-3 and three desired blocks.

- [`fojra_Agio_Eunoia_9.py`](fojra_Agio_Eunoia_9.py) — objetivo / target 60000 tokens, MAX_LEN 62048 — SHA-256 `d7770d3016e53bbaa322b8f9920a94924ae2afd3c4917d16c7aa4b23a9e9c960`.
- [`FORJA9_Eunoia_Agio_LR1e-3_3x80k.py`](FORJA9_Eunoia_Agio_LR1e-3_3x80k.py) — objetivo / target 80000 tokens, MAX_LEN 82048 — SHA-256 `023c92bbe26f2f2f524e8cce4c457f4264e9c550f72fa7a6aab77ed75fc34250`.
- [Registro de marcha / Run log](../../experimentos/experimento_09/forja9enmarchalogs.txt) — original SHA-256 `ae5d9fb72b0515787567224d7815fe1dd27e7a770dfb9b37e82462022aca2916`; copia pública / public copy `77f2be7be9a0fc5652790b6c9bbd96f9485df338edd7f52518f55f9832ef8e3b`. Se editaron exclusivamente las líneas 90 y 92 de las vistas de transición del Cimiento por privacidad; métricas, respuestas generadas y numeración conservadas. / Only the Foundation transition previews on lines 90 and 92 were edited for privacy; metrics, generated responses and line numbering preserved. Las menciones de organizaciones en respuestas generadas son salidas del modelo, no atribuciones factuales. / Organization mentions in model-generated responses are not factual attributions.
- [Explicación del ahorro de RAM / RAM-saving explanation](../../experimentos/experimento_09/explicaci%C3%B3nahorroderam.txt), recibida como «explicaciónahorroderam» — SHA-256 `d13e1d52b67b2916953853a6e6e74f48e89c882b6c82370a473d29bab4e0b875`. Nota histórica que relaciona dos buffers FP32 (~64.24 GB decimales teóricos) y la diferencia de memoria observada; no es una medición aislada por componente. / Historical note connecting two FP32 buffers (~64.24 theoretical decimal GB) to observed memory differences, not an isolated component measurement.
- Relación / Relation: [`Experimento8 y >9<`](../../experimentos/Experimento8%20y%20%3E9%3C) conserva el seguimiento ya publicado. El registro nuevo incluye partes coincidentes y detalles adicionales de arranque; el vínculo entre fuente exacta y ejecución sigue sin acreditarse. / Existing report preserves the historical follow-up; the recovered log overlaps with it and includes additional startup details. Exact executed-source identity remains unverified.
- Procedencia / Provenance: archivos recuperados por Adri, revisados y relacionados por Ayo, 31/12/2026. Las dos fuentes y la nota se conservan byte a byte; los registros públicos se distinguen de los originales privados. / Both scripts and the note are byte-identical; public log copies are distinguished from private originals.

## Experimento 10 / Experiment 10

- Fuente / Source: [`FORJA_AGIO_EUNOIA10.py`](FORJA_AGIO_EUNOIA10.py) — SHA-256 `b0c88bedc22d9fb871897973340e00d1454572f9c6f59cf4d6818952d7f5c430`. Versión histórica con la primera línea literal `[Forja_AGIO_EUNOIA.py]` preservada; análisis sintáctico no equivale a una ejecución válida. / Historical file with its literal first-line marker preserved; syntax parsing does not establish a valid run.
- [Registro y GPQA / Log and GPQA](../../experimentos/experimento_10/logsygpqa) — SHA-256 `8685583cdb2a2721ed576d308cc9363da667c884d8a80d991e03d188043df10b`. Complementa [`Experimento10_FORJA_EUNOIA10.txt`](../../experimentos/Experimento10_FORJA_EUNOIA10.txt), con datos de arranque adicionales y parte de los resultados coincidentes; ambos se preservan. / Complements the existing report with further startup details and overlapping results; both are preserved. Las menciones de organizaciones en respuestas generadas no son atribuciones factuales. / Organization mentions in model-generated responses are not factual attributions.
- [Protocolo de arranque / Startup protocol](../../experimentos/experimento_10/PROTOCOLO_ARRANQUE.TXT) — SHA-256 `c2049435ea9ad661c7f1d60c201e51bced4e1b6023262a6dea7b3e3cbf031314`, versión 1.0, 10/10/2026. 307 de 308 líneas coinciden en el mismo orden con el protocolo integrado en [`AGIO-CIMIENTO-Con_FORJAv.11B.txt`](../../cimiento/AGIO-CIMIENTO-Con_FORJAv.11B.txt); difiere el límite de frecuencia CPU de la línea 254. No es una instrucción operativa actual: contiene ajustes de sistema específicos del Z6 histórico. / 307 of 308 lines match in order with the protocol in the linked Foundation; line 254 differs in CPU frequency limit. Historical Z6 configuration, not current operational instructions.
- Procedencia / Provenance: archivos recuperados por Adri y contrastados por Ayo, 31/12/2026. Los tres se preservan byte a byte; ejecución exacta de la fuente no verificada. / The three files are preserved byte for byte; exact executed-source identity remains unverified.
