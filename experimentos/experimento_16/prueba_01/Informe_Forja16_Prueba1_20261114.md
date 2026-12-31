# Informe técnico — Forja 16 · Prueba 1 (14/11/2026)

## Identidad y alcance

Campaña: `20261113T141634706306Z-2b279202`. Modelo Dolphin 3.0 Llama 3.1 8B FP32, 8.030.277.632 parámetros entrenables, 291 tensores únicos; minicimiento de 52.749 tokens efectivos en cuatro bloques de 13.312 posiciones físicas, 30 épocas programadas. Primera campaña íntegra hasta la época 14: **14 épocas y 57 actualizaciones aplicadas**. Interrupción previa a la actualización **58** (época 15, bloque 2). El archivo `estado_controlador_ultimo(1).json` declara `epoch=14` y `checkpoint_reanudable=false`. Se registraron 14 eventos `CHECKPOINT` (uno por época terminada).

Fuente: `forja16_eventos(2).jsonl` (610 eventos; sin errores de decodificación), `camino_metodos(2).jsonl` (92 entradas, incluidos 57 updates y un rechazo), `entendimiento_agio(2).jsonl` (612 entradas), log terminal/GPQA, CSV de monitor y archivos de acogida y contrato. No se han examinado los tensores completos de los checkpoints, solo las métricas registradas.

## Diagnóstico de la interrupción

- Timestamp UTC: `2026-11-14T02:22:10.751224+00:00` (03:22 hora de Madrid del 14/11/2026).
- Alarma: `GUARDIA_PULSO_PRESTEP`, `epoch=15`, `bloque=2`, `update=58`, `accion=ABORTAR_ANTES_DEL_STEP`.
- R predicho: `0.000965517277`; referencia: `2.280572e-05`; relación **42.3 veces**. Umbral heurístico `max(3e-5, 4*ref)` = `9.12228799e-05`; R predicho **10.6 veces** superior al umbral.
- El registro terminal muestra grad norm L2 **469,702102**, L∞ **270,291840** antes del paso no aplicado. El último paso aplicado, el 57, tuvo grad norm L2 ≈16,46, R global ≈4,894e-5. **Dato adicional crítico:** la `BLOQUE_LOSS_PRE` del paso 58 registra B2=**2,487907**, frente a B2=**1,348926** en E14 (+84,4%). También B1 había pasado de 1,814126 (E14) a 1,886160 (E15). La degradación del bloque 2 era real y anterior al paso abortado; no se trata solo de una lectura de la norma del gradiente.
- El código calcula R teórico con LR de cada tensor, norma de gradiente por tensor y norma global de pesos del update anterior. La guardia lanza `RuntimeError` aunque los números de esa comparación sean finitos. Ya existía una anomalía grave en la loss homóloga antes del paso, por lo que la alerta estaba respaldada por más de una señal. No se ha demostrado que un paso aplicado hubiera destruido los pesos, ni que una continuación no se hubiese recuperado; ambos resultados siguen siendo desconocidos.
- **No consta qué tensor/es dominaron el cálculo de R de la actualización 58**, pues el evento no guarda contribuciones individuales; el vector LR previo sí se conserva. No atribuir el salto directamente al tensor con mayor LR.

## Evolución de épocas completas

Loss = media de loss pre-update de los cuatro bloques, no evaluación de generalización. «Externo» es un único testigo fijo de **73 tokens**. El pronóstico se expresa como mediana del error logarítmico absoluto de R por tensor (291 valores).

| Epoch | Loss train | Loss externo | Máx. grad L2 | Máx. R de paso | LR mediano | LR máximo | Error pronóstico R med. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,9859 | 2,9374 | 13,54 | 1.090e-05 | 0,001000 | 0,00100 | — |
| 2 | 1,8993 | 2,9106 | 5,62 | 4.533e-06 | 0,001000 | 0,00100 | 0,233 |
| 3 | 1,8677 | 2,8859 | 4,67 | 4.912e-06 | 0,001277 | 0,00150 | 0,077 |
| 4 | 1,8404 | 2,8665 | 4,23 | 5.093e-06 | 0,001426 | 0,00223 | 0,048 |
| 5 | 1,8162 | 2,8526 | 4,01 | 5.197e-06 | 0,001511 | 0,00325 | 0,028 |
| 6 | 1,7940 | 2,8443 | 3,91 | 5.447e-06 | 0,001596 | 0,00419 | 0,017 |
| 7 | 1,7728 | 2,8411 | 3,86 | 5.832e-06 | 0,001703 | 0,00564 | 0,011 |
| 8 | 1,7520 | 2,8417 | 3,83 | 6.268e-06 | 0,001816 | 0,00757 | 0,008 |
| 9 | 1,7313 | 2,8457 | 3,84 | 6.790e-06 | 0,001928 | 0,01021 | 0,009 |
| 10 | 1,7104 | 2,8518 | 3,88 | 7.497e-06 | 0,002041 | 0,01382 | 0,011 |
| 11 | 1,6892 | 2,8610 | 4,05 | 8.648e-06 | 0,002172 | 0,01874 | 0,017 |
| 12 | 1,6690 | 2,8758 | 4,86 | 1.203e-05 | 0,002306 | 0,02544 | 0,046 |
| 13 | 1,6529 | 2,8736 | 5,36 | 1.848e-05 | 0,002452 | 0,03748 | 0,093 |
| 14 | 1,6447 | 2,8499 | 9,86 | 3.499e-05 | 0,002605 | 0,05687 | 0,305 |

**Hallazgos:** loss train cae de 1,9859 a 1,6447 (**17.2% menos**); máximo grad L2 baja al principio y sube desde la época 10 a 14 (3,88→9,86) y luego se dispara antes del paso 58 (469,70). El LR máximo autorizado en época 15 era **0,1408303** (`model.layers.8.input_layernorm.weight`), frente al LR mediano **0,0027414**. La última loss de B4 antes de E14 se invierte: E13 **1,69107** → E14 **1,71093**. Al comenzar E15, B1 aumenta y **B2 salta a 2,487907**, por encima incluso de su loss al inicio de E1 (1,634678).

Testigo externo: mejor valor en época 7 = **2,841126**; en época 14 = **2,849868**. La señal externa parece estancarse tras E7 mientras sigue bajando la loss train. Una muestra de 73 tokens **no basta para inferir generalización o sobreajuste**; es una pista para evaluar independientemente.

El error mediano de predicción de R cayó hasta E8 ≈ **0.008** y creció hasta E14 ≈ **0.305**. Esto ofrece una posible señal temprana: no solo crecimiento de R y grad norm, sino pérdida progresiva de calibración de las predicciones. No constituye un predictor de colapso validado.

## Comparación GPQA Diamond (198 preguntas compartidas)

El log contiene los seis checkpoints completados hasta E6. La auditoría reporta 198 preguntas comunes y ninguna diferencia de targets/prompts/opciones para E2–E6; para E1 también figura la lista de preguntas compartidas. Valores de McNemar calculados a partir de los pares que aparecen en el log, sin ajuste por selección de checkpoint.

| Epoch | BASE | Checkpoint | Ganadas | Perdidas | McNemar p exacta bilateral |
|---:|---:|---:|---:|---:|---:|
| 1 | 49/198 | 54/198 | 12 | 7 | 0.3593 |
| 2 | 49/198 | 51/198 | 11 | 9 | 0.8238 |
| 3 | 49/198 | 53/198 | 12 | 8 | 0.5034 |
| 4 | 49/198 | 52/198 | 13 | 10 | 0.6776 |
| 5 | 49/198 | 53/198 | 14 | 10 | 0.5413 |
| 6 | 49/198 | 56/198 | 16 | 9 | 0.2295 |

E6: **56/198** frente a **49/198** base (+7 aciertos), con 16 preguntas ganadas y 9 perdidas; **p≈0,2295**. Es una señal positiva, pero **no estadísticamente concluyente** y hay múltiples checkpoints examinados. No permite aún afirmar que Forja16 supere a Forja15 porque el Cimiento y la duración de los recorridos son distintos. Pendientes GPQA de E7–E14.

## Monitor Z6

CSV con 8,520 muestras, 6,850 con PID activo. Durante el proceso: pico VmHWM **66.64 GiB** (hora 2026-11-13T23:52:55+01:00); máxima RAM usada del sistema **71.80 GiB** y mínimo disponible **115.78 GiB** (hora 2026-11-13T23:30:09+01:00). `VmSwap` máximo ≈ **0.21 GiB**; hubo algo de swap, pero el evento de terminación registrado es el `RuntimeError` de la guardia, no un error por falta de RAM. Los datos pertenecen a la carga de 13.312 posiciones, no a la campaña de contexto largo.

## Qué hicieron las piezas

Acogida reconoció 291 tensores FP32 y el contexto 13.312. El Observador conservó 57 eventos `UPDATE_APLICADO`, mapas relacionales y diagnósticos. Pulso guió LR independientes desde E3; el Constructor tiene 10 eventos (planificación E5→E6 y revisiones), con **267 métodos tipo gramática y 24 mantener** en su primera propuesta. Camino guardó 57 updates, 15 autorizaciones y 1 rechazo. Entendimiento enlazó 612 eventos. **No** es una validación causal de la calidad de cada selección de LR.

## Cambios recomendados para Forja 16 · Prueba 2

1. Convertir **exclusivamente el umbral heurístico de R finito** en `ADVERTENCIA_Y_CONTINUAR` (sin `raise` ni `CAMINO_RECHAZO`). Registrar el vector congelado, R previsto, referencia, umbral, top de `LR_i * ||grad_i||`, gradientes agregados y timestamp. Dado que esas normas ya están disponibles en `on_pre_optimizer_step`, no requiere duplicar los tensores.
2. Mantener las comprobaciones de **NaN/Inf, gradiente no finito, estado/cobertura de 291 tensores y autorización del LR**. Rechazar un paso inválido sin corromper pesos; si se quiere proseguir automáticamente tras un paso saltado, diseñar expresamente la sincronización con Trainer y la contabilidad de bloques. En el código actual, `optimizer.step()` inspecciona todos los gradientes antes de actualizar.
3. Documentar bajo comentarios `#` la separación epistemológica: `observación != umbral óptimo != prueba de daño`; `guardia de aviso != veto`; `error matemático != anomalía estadística`. Mantener la auditoría posterior de movimientos FP32.
4. Incluir el caso de regresión de E15/B2 como test **sin modelo 8B**: con gradientes finitos y R anómalo, el callback debe avisar y permitir `optimizer.step` y `on_step_end`; con gradientes no finitos no debe modificar ningún peso. Probar también que Camino diferencia `AVISO` de `RECHAZO`.
5. Vincular al Descubridor/Vigilancia tendencia de (i) error de pronóstico por tensor, (ii) crecimiento de R y del grad norm, (iii) reversión de pérdidas homólogas, (iv) mejora externa estancada. Señales para investigar, **no** criterios absolutos para detener.
6. Incorporar posteriormente checkpoints reanudables completos (idea 29) y ATMA selectivo (idea 5). Los checkpoints actuales conservan los pesos, pero la campaña no tiene reanudación coherente del controlador.

## Incertidumbres

No existe contrafactual de la actualización 58: desconocemos si habría mejorado, degradado o hecho no finitos los parámetros. La pérdida B2 previa a ese paso sí demuestra degradación importante de esa tarea local, pero no prueba colapso irreversible ni degradación de todas las capacidades. No hay medidas persistidas de contribución por tensor **para esa actualización**, aunque sí para las 57 anteriores. La pérdida de evaluación externa usa 73 tokens; el GPQA utiliza 198 preguntas, por lo que no generaliza al conjunto de capacidades. La precisión y cambios de LR por tensor no demuestran por sí solos una causalidad de las decisiones del Constructor.

**Observar para comprender. Comprender para actuar. Actuar para aprender. Aprender para rectificar.**
