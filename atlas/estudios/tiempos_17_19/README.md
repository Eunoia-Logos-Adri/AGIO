# Evolución de costes y contabilidad temporal — Forjas 17, 18 y 19 (CC0)

## Español

### El trabajo puede conservarse y cambiar la manera de calcularlo

Las fuentes archivadas de [F17](../../../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L4700-L4720) y [F18](../../../forja/historico/forja18/Forja18_AGIO_EUNOIA_UNICA_v1_2.py#L5507-L5533) comprueban finitud de pesos y gradientes mediante `torch.isfinite(...).all()`. La [F19](../../../forja/historico/forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py#L5281-L5315) cambia esa precomprobación por extremos `torch.aminmax`, comprueba finitud de los cuatro escalares y una cota conservadora de representación del paso. El objetivo sigue siendo evitar aplicar parcialmente un paso inválido, pero el código y sus condiciones no son idénticos. No ejecutamos PyTorch ni verificamos aquí todos los casos no finitos, representabilidad o equivalencia con distintas versiones.

La [F19](../../../forja/historico/forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py#L5378-L5435) introduce además buffers reutilizables por dispositivo y dtype: dos FP32 y dos FP64 de un millón de posiciones (24.000.000 bytes lógicos para la combinación FP32/FP64), sustituye algunas sumas de cuadrados por productos escalares y reutiliza el buffer FP64 previo después de que ya no es necesario. Son cuatro buffers por clave, no una copia adicional de todos los parámetros ni una medida del pico total. Este patrón sirve donde se repiten operaciones sobre fragmentos: reservar espacio una vez, sobrescribirlo cuando ya no se necesita el resultado y no confundir la vida útil de una variable con la vida útil de un dato.

| Primeros 36 updates (mismo número de chunks: 294.804) | F17 | F18 | F19 |
|---|---:|---:|---:|
| Suma precheck (s) | 304,506 | 305,023 | 25,616 |
| Mediana precheck (s) | 8,199 | 8,198 | 0,564 |
| Suma step_s (s, excluye precheck en las fuentes archivadas) | 2.533,434 | 4.687,358 | 2.445,621 |
| Fallos mayores de página registrados en perfil de paso | 1 | 15.795 | 0 |

La diferencia observada de precheck F18→F19 es 279,407 segundos (91,60% menos, 11,91 veces la relación entre sumas), no un acelerador de todo el entrenamiento. En las 120 actualizaciones completas de F17/F19 el precheck suma 1.010,289 frente a 94,425 s; en cambio el step suma 8.598,978 frente a 8.711,720 s. La asignación de buffers, las operaciones, el LR, la ruta de cálculo y las condiciones del anfitrión cambiaron; no es una comparación causal aislada ni un rendimiento prometido. [CSV por update](fases_por_update.csv) y [resumen](resumen_fases.csv).

### El mismo archivado, otra organización temporal

F17 tiene [ArchivadorConcurrente17](../../../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py#L291) con una cola acotada y un trabajador; F18 conserva ese mecanismo integrado ([fuente](../../../forja/historico/forja18/Forja18_AGIO_EUNOIA_UNICA_v1_2.py#L572)). F19 añade [ArchivadorCoordinado19](../../../forja/historico/forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py#L610-L646), reutilizando la copia verificada pero realizando el turno en la frontera de checkpoint y registrando su coste. Las tres fuentes conservan verificación del archivo; verificar una copia no certifica restauración exacta del entrenamiento.

- F17: 23 confirmaciones de archivado (739.197.545.941 bytes lógicos). 22 de ellas aparecen justo después de BLOQUE_LOSS_PRE y antes de EUNOIA_LR_REEVALUACION_UPDATE, una después de RUN_END. Es evidencia de ubicación temporal de las confirmaciones, no de cuánto solapó cada copia.
- F18: diagnóstico parcial de 36 updates, un archivado registrado (checkpoint-4, seq 846, 32.138.694.936 bytes). U33 seq 851 registra 15.795 fallos mayores de página en el perfil del actualizador (otros 35 updates =0). El archivo y esos fallos aparecen próximos en la secuencia registrada; no prueba que la copia causara los fallos. F17 registró uno en su perfil completo y F19 cero; no generalizar a otros intervalos del proceso.
- F19: los 23 turnos (739.194.783.449 bytes lógicos) empiezan justo después de un CHECKPOINT; dentro de cada uno solo consta la confirmación de copia verificada, después FIN_TURNO, sin update intercalado. Todos los turnos terminan sin error registrado. La suma de duraciones monotónicas de los turnos es **9.775,262 s** (2 h 42 min 55 s), mediana 424,282 s. Las marcas UTC dan 9.775,263 s de unión temporal (cero solapamiento entre ellos). El coste está ahora explícito, no desaparece.

| 120 updates / intervalo observado desde primer a último registro | F17 | F19 |
|---|---:|---:|
| Suma cronómetro ATMA (s) | 76.532,461 | 74.848,984 |
| Duración observada del diario (s) | 92.541,691 | 101.232,496 |

El intervalo F17 incluye la confirmación tras RUN_END y el F19 incluye el turno anterior a RUN_END; no es un banco controlado de archivadores. La suma de relojes de ATMA desciende mientras el intervalo total aumenta. No se debe sumar el coste de archivo concurrente a un reloj que ya lo abarca, ni atribuir la diferencia de duración a un solo cambio. [23 turnos emparejados](turnos_archivo19.csv).

**Trocito general**: [`tiempos_intervalos`](intervalos.py) distingue suma de duraciones de unión temporal. Si dos tareas duran 10 s cada una y coinciden 5 s, suma=20 s, tiempo cubierto=15 s, exceso aditivo=5 s. Sirve con registros de procesos, máquinas, turnos y auditorías; requiere marcas del mismo reloj/unidad y no inventa principios ni finales. No confundir tiempo cubierto con tiempo de trabajo de una máquina o con ahorro causal. Verificado en 500 casos frente al recuento explícito de intervalos discretos.

## English

The archived F17/F18 precheck uses `torch.isfinite(...).all()`. F19 uses `torch.aminmax` extrema per weight and gradient tensor, checks those four scalars for finiteness, and checks a conservative representability bound. F19 also reuses four one-million-element scratch buffers per device/dtype combination (24,000,000 logical bytes for FP32/FP64), reuses the FP64 previous-value buffer once no longer needed, and replaces some square/sum operations with dot products. Exact equivalence and NaN/Inf behavior across library versions have not been independently tested here; this is source inspection and archived telemetry, not a recommendation to discard safety checks.

On the first 36 updates, all three record 294,804 chunks. Precheck sums: F17 304.506 s, F18 305.023 s, F19 25.616 s, an observed 91.60% reduction from F18 to F19. Step sums excluding precheck: 2,533.434, 4,687.358, 2,445.621 s. Across all 120 updates F17/F19 precheck totals 1,010.289 versus 94.425 s while step totals are 8,598.978 versus 8,711.720 s. Matching chunk count does not control LR, trajectory, code paths or host conditions. No causal speedup or total training improvement is established.

F17/F18 use a concurrent archive worker; F19 reuses the verified-copy code in explicit checkpoint-boundary turns. F17 22 archive completion records occur between BLOQUE_LOSS_PRE and EUNOIA_LR_REEVALUACION_UPDATE, one after RUN_END; this does not establish exact overlap durations. F18 U33 logged 15,795 major page faults close to an archive completion; causal linkage is unproven. F19 logs 23 successful archive turns, 739,194,783,449 verified logical bytes, spanning 9,775.262 monotonic seconds in total (2 h 42 min 55 s), with zero overlap between recorded UTC intervals and no interleaved update record. F17/F19 first-to-last journal durations are 92,541.691 and 101,232.496 s respectively; summed ATMA timers 76,532.461 and 74,848.984 s. Different scheduling and other campaign variables prevent attributing elapsed differences to a single cause.

The tiny interval-union helper computes duration sum, union, and excess counted duration from finite same-clock intervals. Three 10s tasks can cover less than 30s of wall-clock time; the union is not a causal saving. No missing timestamps inferred. Verified against explicit discrete coverage in 500 generated cases.

## Reproducción / Reproduction

From the repository root:

```bash
python atlas/estudios/tiempos_17_19/test_intervalos.py
python atlas/estudios/tiempos_17_19/analizar.py
```

[Phase data](fases_por_update.csv), [summary](resumen_fases.csv), [archive turns](turnos_archivo19.csv), [interval helper](intervalos.py), [tests](test_intervalos.py). Verifies decoded SHA-256 and source record count for all three campaigns. Python standard library, no network, no historical code executed, no PyTorch/model loaded.
