# Forjas históricas / Historical Forges

Versiones de código conservadas con su nombre y contenido originales. No sustituyen la Forja actual ni acreditan por sí mismas qué fuente se ejecutó en una campaña.

Code versions preserved with their original names and contents. These are historical snapshots, not the current Forge or proof of the exact source executed in a run.

## Cómo leer este índice / How to read this index

- **Fuente / Source:** el archivo Python conserva una versión histórica. La presencia de una fuente no demuestra que fuese el código exacto ejecutado.
- **Registro / Run record:** conserva logs, métricas, resultados o una descripción aportada por Adri. Un registro puede no incluir una huella del código utilizado.
- **Contraste / Check:** indica qué coincidió entre archivos, tamaños, nombres, hashes o reconstrucciones. No sustituye ejecutar el código ni repetir la campaña.
- **Abierto / Open:** señala una identidad, cronología, huella o ejecución que aún no puede determinarse. La duda se conserva en vez de atribuir hechos sin evidencia.

Para comparar campañas, conserva primero el identificador de prueba y la fecha, revisa el hash del archivo y consulta el registro asociado. No mezcles pruebas de Forja 16 ni atribuyas resultados de un archivo a otro solo por su nombre.

Before comparing campaigns, preserve the trial identifier and date, review the file hash, and consult the linked run record. Do not mix the Forja 16 trials or attribute a result to a file merely from its name.

[Ficha común del Z6 / Shared Z6 environment](../../experimentos/ENTORNO_Z6.md): hardware, condiciones históricas y campos mínimos de cada campaña. Los registros de cada prueba prevalecen. / Hardware, historical conditions and minimum per-run fields. Individual run records take precedence.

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

## Experimento 12 / Experiment 12

- Fuente / Source: [`FORJA_AGIO_EUNOIA12_MAZO_PICHI.py`](FORJA_AGIO_EUNOIA12_MAZO_PICHI.py) — SHA-256 `21d292c23b56867971aaef09b33e87faa5f1864d074a1fc1158c5c2b10c5ad50`. Fuente histórica con Mazo-Pichi a partir de la tercera época según su cabecera; sintaxis comprobada sin ejecución. / Historical source with Mazo-Pichi from epoch 3 according to its header; syntax parsed without execution.
- [Apuntes Q4 y auditoría, líneas 1–216 / Q4 and audit notes, lines 1–216](../../experimentos/experimento_12/apuntes_Q4_y_auditoria_fragmento_001-216.txt) — SHA-256 `639de270cf9013cf3457023e84bb0beed7dbb1eb8078af09991d81781fe2f44a`. El documento «Documento sin título(1)» (SHA-256 `3dc5bc23b256804436af6c8e99b1bf0a2b0538dc46bb0579f0f0e5b2287d25c5`, 5065 líneas) se recupera íntegramente concatenando este fragmento con las líneas 1541–6389 de [`Exp12forja12`](../../experimentos/Exp12forja12#L1541-L6389). Reconstrucción verificada byte a byte; no se duplican las 4849 líneas ya públicas. / The original document can be recovered by concatenating this fragment with lines 1541–6389 of the linked record. Byte-for-byte reconstruction verified; 4849 already-public lines are not duplicated.
- [Apuntes GPQA control / GPQA control notes](../../experimentos/experimento_12/apuntes_GPQA_control.txt), recibidos como «Documento sin título 2» — SHA-256 `9964fb8d1d8f048baa832269f1e491829683d4f0f84680b9ef9043925133afe2`. Comandos, código y apuntes de evaluación; documento de trabajo, no un programa ejecutable único ni un informe validado. / Commands, code and evaluation notes; working document, not a single runnable program or a validated report.
- Procedencia / Provenance: archivos recuperados por Adri y contrastados por Ayo, 31/12/2026. Los apuntes incluyen borradores y fragmentos de conversaciones usados para retomar el trabajo después de la jornada laboral; las hipótesis no son mediciones. La pregunta de Marco Aurelio conserva una fecha históricamente incorrecta como parte del estímulo original, no como afirmación factual. / Notes include drafts and conversation fragments used to resume work after a shift; hypotheses are not measurements. The Marcus Aurelius question preserves a historically incorrect date as part of the original stimulus, not as factual history.

## Transición Forja 12 → 13b: El Encuentro / Forge 12 to 13b transition: The Encounter

- Fuente / Source: [`FORJA12_BASE_EL_ENCUENTRO_67168_PULSO_PICHI_Z6.py`](FORJA12_BASE_EL_ENCUENTRO_67168_PULSO_PICHI_Z6.py) — SHA-256 `a776739d6d6e8e1ac9dd7e1c008d021b7c3c0044bd2c9b84a842447fbcc46f31`. Declara como base [`FORJA_AGIO_EUNOIA12_MAZO_PICHI.py`](FORJA_AGIO_EUNOIA12_MAZO_PICHI.py) y cambia las etiquetas de pérdida a la respuesta generada, dejando el Cimiento de contexto. / Declares the linked Forge 12 as its base and changes loss labels to generated responses, with the Foundation as context.
- [Telemetría pública / Public telemetry](../../experimentos/experimento_13/forja13b_encuentro_67168_telemetria.txt), recibida como «logs(4)» — SHA-256 original `e112649f84387f8d0bbdb83a9b9d18462eca963391242f1044f33bc07208dc4d`; copia pública / public copy `2b00e1e3bd5cd15900b900a6d0c55b6d572c45bb28426f8fd98e412d79a9699f`. El registro nombra la ejecución `forja13b_encuentro_67168.log`. Hay cuatro updates completos de E1; después se registra una generación de E2/B1 y Ctrl+C. La fuente archivada declara MAX_LEN=67168, pero el registro muestra 70240 posiciones físicas: no se acredita la identidad exacta de la fuente ejecutada. / The log names the run `forja13b_encuentro_67168.log`; four full E1 updates and an E2/B1 generation before Ctrl+C. Archived source declares MAX_LEN=67168 while the log records 70240 physical positions; exact executed-source identity is unresolved.
- Privacidad / Privacy: las respuestas largas de los cinco encuentros (líneas 151–157, 171–246, 259–629, 639–743, 764–808) se omiten porque pueden reproducir el Cimiento no anonimizado. Se verificó que cada línea fuera de estos intervalos permanece idéntica, con numeración de líneas conservada; incluye longitudes, tiempos, pérdidas, gradientes, GAP, GPQA y observaciones Q1–Q3. El original privado permanece intacto. / Five long response bodies are omitted to avoid republishing unredacted Foundation material; all other lines and line numbering are preserved. Private original unchanged.
- Relación / Relation: [`ExpForja13`](../../experimentos/ExpForja13). Los archivos nuevos fueron recuperados por Adri y contrastados por Ayo, 31/12/2026; no se ejecutó el código. / Recovered by Adri and checked by Ayo, 2026-12-31; no code execution.

## Experimento 13: Pulso, Q4 y controlador / Experiment 13: Pulse, Q4 and controller

- [`Forja_13.py`](Forja_13.py) — SHA-256 `6d1baf9202e73e67aaf658f7dc970f51e1285c7b4ab872586ebb8b25446fb29c`. El comando recuperado la nombra como fuente de arranque, sin huella de la ejecutada. / The recovered launch command names this source, without a hash of the executed file.
- [`FORJA_AGIO_EUNOIA13_Q4_PULSO_SUPERINTELIGENTE.py`](FORJA_AGIO_EUNOIA13_Q4_PULSO_SUPERINTELIGENTE.py) — SHA-256 `cc4d95f9fc72d821eb23ceaa15bcc6c424ecbadf8e020af3bb7e03cfb73db299`. Fuente distinta; ambas se conservaron y se analizaron sintácticamente sin ejecutarlas. / Distinct source; both preserved and syntax-parsed without execution.
- [Comando de arranque recuperado / Recovered launch command](../../experimentos/experimento_13/forja13_arranque_fragmento_001.txt) — SHA-256 `2107230748374ab9aa44bd1c0d64d314e41052f3cdb4c627c4c8a7cc4beaff93`. Para reconstruir `logsygpqaforja13` (SHA-256 `59a38b380bbba5090987aa1a4cd72339ef3288f55d7cce40be5874cb15424658`), concatenar este fragmento, las líneas 34–1524 de [`ExpForja13`](../../experimentos/ExpForja13#L34-L1524), y un salto LF final. Verificado byte a byte; no se duplican 1491 líneas. / To reconstruct the original, concatenate this fragment, lines 34–1524 of the linked report, and one final LF; byte-for-byte reconstruction verified. El encabezado histórico de ese informe dice 28/OCT/2025; las rutas GPQA del registro llevan fecha 2026-10-29. No se corrige la cronología sin evidencia adicional. / Historical heading and GPQA path dates disagree; chronology left unresolved.
- [Panel retrospectivo de época 7 de Forja 12](../../experimentos/experimento_13/PULSO_PANEL_MUESTRA_EPOCA7_DATOS_FORJA12.json) — SHA-256 `e4c80972d63a47f500a1a3a61677e2f368d5619da2a47f827ea261ac7f0f1de1`. Ejemplo observacional derivado de datos históricos, no ejecución de Forja 13 ni decisión Q4. / Retrospective observational example, not a Forge 13 run or Q4 decision.
- [Notas y validación Pulso](../../experimentos/experimento_13/PULSO_SUPERINTELIGENTE_FORJA13_NOTAS_Y_VALIDACION.md) — SHA-256 `b840dd2748f11c763d4d7a75ad3c799aca19e4102f6648db1adb03c40e12228e`. El informe describe la opción B (SHA `17b90b9469b13ac409a5f67bf28b4e50d995c44c375edecdee6d00824a55e7f8`); **no coincide** con la huella de la fuente «Superinteligente» recuperada aquí. No se atribuyen sus pruebas a esa fuente. / The report describes option B, whose stated hash does not match the recovered Superinteligente source; its validation is not attributed to the recovered file.
- Procedencia / Provenance: archivos recuperados por Adri y contrastados por Ayo, 31/12/2026. Se conservan las versiones, los límites del contraste histórico y la distinción entre mediciones, simulaciones y propuestas. / Versions and the distinction between measurements, simulations and proposals are preserved.

## Experimento 14 / Experiment 14

Los tres originales recuperados están contenidos, byte a byte, en [`expforja14conjson_.tar.gz`](../../experimentos/expforja14conjson_.tar.gz); no se duplican. / All three recovered originals are contained byte for byte in the linked archive, not duplicated.

| Archivo dentro del comprimido / Archive member | SHA-256 |
| --- | --- |
| `expforja14/Forja_14_Controlador_Eunoia_AGIO(1).py` | `2cb2dc352560fea61fa902e01fa82d459507731f4af36b0a76b501fc374cb5c0` |
| `expforja14/forja14_eventos.jsonl` | `560458dd7b2f45394b6818b049edc92bc9985a889e0105de004c108b3884fa38` |
| `expforja14/logsforja14` | `9925019196e962146e09fd25ecba82c1c68b02df0e942491bba5286ffa97aa1d` |

## Experimento 15 / Experiment 15

Los tres originales recuperados están contenidos, byte a byte, en [`expforja15yjsonl.tar.gz`](../../experimentos/expforja15yjsonl.tar.gz). Los dos nombres recibidos con sufijo `(1)` corresponden a los miembros sin dicho sufijo. / All three originals are contained byte for byte in the linked archive. The two received names with suffix `(1)` match the members without it.

| Archivo dentro del comprimido / Archive member | SHA-256 |
| --- | --- |
| `expforja15yjsonl/Forja_15_Controlador_Eunoia_Pulso_AGIO.py` | `f1371e9a52057f9d2bebc44b9d7f25acfc4a2eeea45fcf8b7d5e72bff0db9a71` |
| `expforja15yjsonl/forja15_eventos.jsonl` | `a7c106c29904c6e690f30501be4e125a06536c770ec49d90544c5c400a501804` |
| `expforja15yjsonl/logsyGPQA_forja15.txt` | `81557d257c1b58f8cec7c70c0f5ac03ad9d1544313b2df7f3bf90a52d79c2be9` |

Procedencia / Provenance: seis archivos recuperados por Adri y contrastados con los dos comprimidos por Ayo, 31/12/2026. Coinciden los 55.313.427 bytes descomprimidos; no se modificaron los archivos existentes ni se ejecutaron las fuentes. / Six files recovered by Adri and checked against both archives by Ayo, 2026-12-31. All 55,313,427 uncompressed bytes match; no existing files were changed or source files executed.

## Forja 16 — Prueba 1 / Trial 1

- [Fuente histórica / Historical source](forja16/prueba_01/forja16usada.py) — SHA-256 `1fcb91245b2186c7da99e98c473dad4b07094314a481db797a7bc6096f0202c3`.
- [Índice y registros de prueba 1 / Trial 1 index and records](../../experimentos/experimento_16/prueba_01/) (13–14/11/2026). Once originales, 14 épocas completas, 57 updates aplicados y rechazo antes de U58. El informe, registros por capacidades y monitor RAM se conservan; los registros grandes se comprimen en partes verificadas para recuperar los bytes exactos. / Eleven originals, 14 complete epochs, 57 applied updates and rejection before U58. Report, capability records and RAM monitor preserved; large logs compressed in verifiable parts for exact byte recovery.
- Procedencia / Provenance: carpeta de prueba 1 recuperada por Adri y contrastada por Ayo el 31/12/2026. No mezclar con otras pruebas de Forja 16. / Trial 1 folder recovered by Adri and checked by Ayo. Do not mix with other Forge 16 trials.

## Forja 16 — Prueba 2 / Trial 2

- [Fuente histórica / Historical source](forja16/prueba_02/Forja16_AGIO_Prueba2_ATMA_v08.py) — SHA-256 `1fa6fb2eaae9e66166d6f28a7622bcebbbc82b16ac1ef71710bb648bf6f6a258`.
- [Índice y registros de prueba 2 / Trial 2 index and records](../../experimentos/experimento_16/prueba_02/) (14/11/2026). Diez originales, 10 épocas completas, 40 updates aplicados y posterior interrupción manual. Los registros grandes se conservan en gzip y tar.gz con reconstrucción exacta verificada. / Ten originals, ten completed epochs, 40 applied updates and subsequent manual interruption. Large records are preserved in gzip and tar.gz with verified exact reconstruction.
- Procedencia / Provenance: carpeta de prueba 2 recuperada por Adri y contrastada por Ayo, 31/12/2026. No mezclar con prueba 1; distinto identificador de campaña y diferente alcance observado. / Trial 2 folder recovered by Adri and checked by Ayo. Distinct campaign identity and observed coverage; do not mix with trial 1.

## Forja 16 — Prueba 3 / Trial 3

- [Fuente histórica / Historical source](forja16/prueba_03/Forja16_AGIO_Prueba3_AGIO_v09.py) — SHA-256 `798ebcd680e455043cecf0ba9032597c2bf60d00194a7f70681bdbfec31058bc`.
- [Índice y registros de prueba 3 / Trial 3 index and records](../../experimentos/experimento_16/prueba_03/) (14–15/11/2026). Diez originales, siete épocas completas, 28 updates aplicados y posterior interrupción manual. Los registros de GPQA y ATMA se conservan; archivos grandes en gzip y tar.gz con reconstrucción exacta verificada. / Ten originals, seven completed epochs, 28 applied updates and subsequent manual interruption. GPQA and ATMA records preserved; large files compressed with verified exact reconstruction.
- Procedencia / Provenance: carpeta de prueba 3 recuperada por Adri y contrastada por Ayo, 31/12/2026. Identificador distinto de pruebas 1 y 2, aunque el comando de lanzamiento conserva un nombre de salida de prueba 2. / Trial 3 folder recovered by Adri and checked by Ayo. Distinct campaign identity, even though its launch command retains a Trial 2 output filename.

## Forja 16 — Prueba 4 / Trial 4

- [Fuente histórica / Historical source](forja16/prueba_04/Forja16_AGIO_Prueba4_REVISION_v11.py) — SHA-256 `5d8a112879116a716df5180977e361c39fffdbde40eace6aa7fc2302f29ef577`.
- [Índice y registros de prueba 4 / Trial 4 index and records](../../experimentos/experimento_16/prueba_04/) (15/11/2026). Cuatro épocas completas, 16 updates aplicados y posterior interrupción manual. El comprimido original con nueve registros se conserva íntegro y verificado, con el inventario de sus miembros. / Four completed epochs, 16 applied updates and subsequent manual interruption. Original archive with nine records preserved and verified, with member inventory.
- Procedencia / Provenance: carpeta de prueba 4 recuperada por Adri y contrastada por Ayo, 01/01/2027. Identificador de campaña distinto de las pruebas anteriores. / Trial 4 folder recovered by Adri and checked by Ayo. Distinct campaign identity.

## Forja 16 — Prueba 5 a 6 / Trial 5 to 6

- [Diferencias documentadas / Documented diff](forja16/prueba_06/CAMBIOS_Forja16_Prueba5_a_Prueba6.diff) de v12 a v13 — SHA-256 `8fb3007e62c218eaa81c968d3cbf821a7f0d12098549b4a7e218237283854acd`. Adri recuerda que la prueba 5 quizá no llegó al Z6; sin registro de ejecución aportado, queda abierta esa cuestión. / Adri recalls Trial 5 may not have reached the Z6; no run evidence supplied, question remains open.

## Forja 16 — Prueba 6 / Trial 6

- [Fuente histórica / Historical source](forja16/prueba_06/Forja16_AGIO_Prueba6_REVISION_v13.py) — SHA-256 `acca19340995fdd0d39381124e00c040101d0da6c9a7e542265f795d0d55b0f7`.
- [Índice y registros de prueba 6 / Trial 6 index and records](../../experimentos/experimento_16/prueba_06/) (15–16/11/2026). Quince épocas completas, 60 updates aplicados y posterior interrupción manual. Grandes registros comprimidos con reconstrucción exacta verificada, estado de ideas ya existente enlazado. / Fifteen completed epochs, 60 applied updates and subsequent manual interruption. Large files compressed with verified exact reconstruction; existing ideas state linked.
- [Planes de investigación posteriores / Subsequent research plans](../../experimentos/experimento_16/planes/): P7 Memoria pendiente v1 y P8 Exploración LR v4 (16/11/2026). Documentos de propuesta, sin atribuirles ejecuciones físicas. / Proposal documents, no physical runs attributed to them.
- Procedencia / Provenance: carpeta de prueba 6 recuperada por Adri y contrastada por Ayo, 01/01/2027. / Trial 6 folder recovered by Adri and checked by Ayo.

## Forja 16 — Prueba 7 AB / Trial 7 AB

- [Fuente histórica / Historical source](forja16/prueba_07ab/Forja16_AGIO_Prueba7AB_OBSERVATORIO_v14.py) — SHA-256 `16a1731770ce66f6002836d3c530eb9b1d2051bbfa182e28c268ea5fedb16542`.
- [Índice y registros / Index and records](../../experimentos/experimento_16/prueba_07ab/) (16–17/11/2026). Cinco épocas completas, 20 updates aplicados; empieza E6 sin aplicación acreditada de U21. Ablación de memoria pendiente OFF y observatorio v14. Los originales se reconstruyen exactamente; el plan P8 idéntico se enlaza sin duplicarlo. / Five completed epochs, 20 applied updates; E6 starts without confirmed application of U21. Pending-memory ablation OFF and v14 observatory. Exact reconstruction; identical P8 plan linked without duplication.
- Procedencia / Provenance: carpeta de prueba 7 AB recuperada por Adri y contrastada por Ayo, 01/01/2027. Penúltima según Adri, seguido de prueba 7c. / Trial 7 AB folder recovered by Adri and checked by Ayo, penultimate according to Adri, followed by trial 7c.

## Forja 16 — Prueba 7C y 7C2 / Trials 7C and 7C2

- [Diferencias documentadas / Documented diff](forja16/prueba_07c2/CAMBIOS_Forja16_Prueba7C_a_Prueba7C2_v16.diff) v15→v16. Adri recuerda que 7C duró una época; no se aporta su registro de ejecución. / Adri recalls 7C lasted one epoch; run log not supplied.
- [Fuente v16 / Historical source](forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py) — SHA-256 `1b7db095263549020427f7654bd96a94d78aee2ce6d9c60cfb18b7eb1dc91643` y notas de diseño en la misma carpeta. / Design notes alongside.
- [Índice y registros / Index and records](../../experimentos/experimento_16/prueba_07c2/) (17–18/11/2026). Última prueba de Forja 16 según Adri: 24 épocas completas, 96 updates, deterioro observado desde E22 y posterior interrupción manual. Conservación exacta, estado de ideas enlazado sin duplicar. / Last Forja 16 trial according to Adri: 24 completed epochs, 96 updates, observed degradation from E22, then manual interruption. Exact preservation, existing ideas state linked.
- Procedencia / Provenance: carpeta de prueba 7C2 recuperada por Adri y contrastada por Ayo, 01/01/2027. / Recovered by Adri and checked by Ayo.

## Forja 17 — v1.2

- [Código principal / Main source](forja17/Forja17_AGIO_EUNOIA_v1_2.py) y [núcleo separable / Separate core](forja17/Forja17_Nucleo_AGIO_v1_2.py), conservados juntos.
- [Índice y registros / Index and records](../../experimentos/experimento_17/) (18–20/11/2026): 30 épocas completas, 120 updates, 2.969 eventos, diagnóstico de propuestas LR y exploración ATMA; evaluaciones GPQA hasta checkpoint 120. / 30 completed epochs, 120 updates, 2,969 events, LR proposal and ATMA exploration diagnostics, GPQA evaluations through checkpoint 120.
- [Ficha de ejecución / Run sheet](../../experimentos/experimento_17/FICHA_EJECUCION.md) y [planes de Forja18 / Forge18 plans](../../experimentos/experimento_17/planes_forja18/). Los cuatro documentos de planes son propuestas, no ejecución de Forja18. / Four planning documents are proposals, not a Forge18 run.
- Procedencia / Provenance: materiales recuperados por Adri y contrastados por Ayo, 01/01/2027; manifiesto de 17 originales, reconstrucción exacta verificada, estado de ideas ya existente enlazado.

## Forja 18 — v1.2

- [Código único / Single-file source](forja18/Forja18_AGIO_EUNOIA_UNICA_v1_2.py) — SHA-256 `62b52765a61f146704f58319edb47cf53bc3a3b59dd5f2ed5e8d1369c69844a0`; [notas originales / original notes](forja18/Forja18_AGIO_EUNOIA_v1_2_NOTAS.md).
- [Índice y registros / Index and records](../../experimentos/experimento_18/) (20–21/11/2026): nueve épocas completas, 36 updates aplicados, 256 registros diagnósticos (subconjunto, secuencias no consecutivas), interrupción manual al comenzar E10. / Nine completed epochs, 36 applied updates, 256 diagnostic records (subset with nonconsecutive sequences), manual interruption at start of E10.
- [Ficha de ejecución / Run sheet](../../experimentos/experimento_18/FICHA_EJECUCION.md). Cuatro originales recuperados por Adri y contrastados por Ayo, 02/01/2027; reconstrucción exacta verificada, sin nueva ejecución. / Four recovered originals, exact reconstruction verified, no new run.

## Forja 19 — v1.1

- [Código único / Single-file source](forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py) — SHA-256 `ebdb10265cff1f24e70df68e8be6195e97cdc4fa915f0cb3163dabfb940dcd89`; [LEEME](forja19/LEEME_FORJA19_v1_1.md), pruebas CPU/AST, informe y SHA256SUMS en la misma carpeta.
- [Índice y registros / Index and records](../../experimentos/experimento_19/) (21–23/11/2026): 30 épocas, 120 updates, cierre ordinario, 30 evaluaciones GPQA; informe y canal compacto Entendimiento (5.027 IDs consecutivos verificados; 3.766 eventos fuente y 383 registros Camino recuperados), terminal y tablas derivadas. / 30 epochs, 120 updates, normal completion, 30 GPQA evaluations, closure audit and compact Entendimiento channel (5,027 consecutive IDs verified; 3,766 source events and 383 Camino records recovered), terminal and derived tables.
- [Ficha de ejecución / Run sheet](../../experimentos/experimento_19/FICHA_EJECUCION.md) y [debates y paquetes candidatos F20 / debates and F20 candidate packages](../../experimentos/experimento_19/planes_forja20/). Catorce originales y dos diarios fuente aportados por Adri el 02/01/2027; huellas y ZIP verificados por Ayo, no nueva ejecución. / Fourteen originals and two source journals, hashes and ZIP verified, no new run.

## Forja 20 — v2 simplificada 05 corregida de arranque

- [Código único corregido / Corrected single-file source](forja20/Forja20_AGIO_EUNOIA_v2_SIMPLIFICADA_05_CORREGIDA_ARRANQUE.py) — SHA-256 `c8d982c31a20250bb05cbd5211d6729c3ee05bf04baf2786aa91ed632cca527f`; [entrega v05 y pruebas](forja20/AGIO_FORJA20_SIMPLIFICADA_05_CODIGO_Y_PRUEBAS.zip), [parche de arranque](forja20/AGIO20_v05_PARChe_ARRANQUE_ACOGIDA.zip).
- [Índice y registros / Index and records](../../experimentos/experimento_20/) (23–25/11/2026): 30 épocas, 120 updates, 3.739 eventos fuente, 728 Camino, 5.356 Entendimiento y 30 evaluaciones GPQA. / 30 epochs, 120 updates, 3,739 source events, 728 Camino records, 5,356 compact channel records and 30 GPQA evaluations.
- [Ficha de ejecución / Run sheet](../../experimentos/experimento_20/FICHA_EJECUCION.md). Siete archivos recuperados por Adri el 02/01/2027; miembros de cierre reconstruibles íntegramente, tres transiciones literales del Cimiento omitidas preventivamente del terminal público. No se ejecutó código histórico ni se publicó Cimiento sin anonimizar. / Seven recovered files; exact reconstruction of closure members, three literal Foundation transitions preventively redacted in public terminal. No historical code executed or non-anonymized Foundation published.
