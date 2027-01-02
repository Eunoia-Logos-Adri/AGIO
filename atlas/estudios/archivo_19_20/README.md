# Dos núcleos reservados no aíslan todos los recursos — contraste F19/F20 (CC0)

## Español

Complementa el [ejemplo de turnos F17–F19](../tiempos_17_19/README.md). [F19](../../../experimentos/experimento_19/) usa un archivador síncrono ([fuente](../../../forja/historico/forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py#L610-L646)). [F20](../../../experimentos/experimento_20/) reutiliza la copia verificada y vuelve al trabajador asíncrono con afinidad comprobada a las CPU 46,47 y protección ante enlaces simbólicos/cierre inválido ([fuente](../../../forja/historico/forja20/Forja20_AGIO_EUNOIA_v2_SIMPLIFICADA_05_CORREGIDA_ARRANQUE.py#L8983-L9035)). La configuración del hilo no aísla disco ni RAM; lo declara el evento F20 seq 9.

Ambos diarios originales se verificaron por SHA-256, 120 updates cotejados con sus perfiles ATMA y del actualizador.

| Medición / alcance | F19 | F20 |
|---|---:|---:|
| HF train_runtime (s) | 101.231,891 | 86.087,005 |
| Suma cronómetros ATMA_UPDATE.segundos (s) | 74.848,984 | 70.569,620 |
| Diferencia aritmética (HF − suma ATMA), s | 26.382,907 | 15.517,386 |
| RUN_START → último evento registrado, s | 101.232,468 | 86.511,249 |
| Checkpoints archivados con SHA reportado | 23 | 23 |
| Bytes lógicos archivados | 739.194.783.449 | 739.202.809.651 |
| Mínimo observado MemAvailable durante cálculo (GiB) | 33,572 | 27,589 |
| Fallos mayores de página en perfiles del actualizador | 0 | 138.736 |

Las diferencias del cronómetro HF suman 15.144,886 s (4 h 12 min 25 s), pero 4.279,364 s provienen de la diferencia aritmética entre sumas ATMA y 10.865,522 del resto. El último archivado F20 consta **423,661 s después de RUN_END**; el intervalo RUN_START→último evento solo difiere en 14.721,219 s (4 h 05 min 21 s). La resta HF−ATMA **no mide el archivador**: también puede incluir otros cálculos, evaluaciones, estados, checkpoints y diferencias de alcance. F19 midió 9.775,262 s de turnos exclusivos; F20 no conserva inicios y finales por cada copia. No atribuir todo el tiempo diferencial a la afinidad.

### La diferencia física que acompaña al cambio

En F20, las 22 confirmaciones de archivado previas a RUN_END aparecen entre BLOQUE_LOSS_PRE y EUNOIA_LR_REEVALUACION_UPDATE del mismo update (U33,37,…,117, todos B1). La otra confirmación es posterior a RUN_END. En F19 las 23 confirmaciones están entre INICIO_TURNO y FIN_TURNO de archivo sin update intercalado.

Los 22 updates de F20 con confirmación en ese vecindario registran fallos mayores de página en su perfil del actualizador: 81.634 en conjunto. Otros 27 de los 98 updates también tienen fallos mayores (57.102), para un total de 138.736. El vecindario del evento no mide el intervalo físico de la copia ni identifica causalidad. Los contadores son del proceso durante el perfil instrumentado, no bytes leídos ni fallos atribuibles a un hilo.

F19 calcula 114 updates con 0 regiones directas; F20 calcula 112 con 18. Si estratificamos las observaciones F20 por bloque, número de regiones directas y periodo antes/después de la primera confirmación durante un update, **no queda ningún estrato con ambos tipos de vecindario**. En particular B1 con 18 regiones antes de U33: 6 observaciones, 2 con fallos mayores; desde U33: 22 observaciones, 22 con fallos mayores y confirmación de archivo próxima, ninguna observación sin esa confirmación. Cambian cronología, configuración y otras condiciones; no disponemos de un control homólogo después de U33.

[Trocito reutilizable `contar_estratos`](estratos.py): cuenta observaciones y resultados positivos por grupo y por estado observado. No transforma la ausencia de casos comparables en una tasa cero. Antes de calcular efectos en archivos, máquinas o mediciones, comprueba si existen dos estados en un mismo estrato; aun existiendo, no prueba causalidad. [500 casos contrastados](test_estratos.py). Aplicado aquí solo a vecindarios documentales de eventos, no exposiciones físicas verificadas. No se repitió entrenamiento ni se modificó política de archivo.

## English

F19 archives synchronously in timed checkpoint-boundary turns. F20 uses a background worker whose affinity is recorded as CPUs 46 and 47 (seq 9), reusing the verified copy mechanism. CPU affinity does not isolate storage or memory. Both runs completed 120 updates and reported 23 verified archives (~739 GB of logical bytes). Reported HF runtime drops by 15,144.886 s; summed ATMA clocks differ by 4,279.364 s and the arithmetic remainder by 10,865.522 s. The last F20 archive completes 423.661 s after RUN_END; RUN_START-to-last-event differs by 14,721.219 s. The arithmetic remainder is not the measured archive cost. F19 has precisely timed turns; F20 lacks per-copy start/end intervals.

F20's 22 during-run archive completion records occur between BLOQUE_LOSS_PRE and EUNOIA_LR_REEVALUACION_UPDATE at B1 (U33,37,…,117), with one further completion after RUN_END. All 22 neighboring update profiles record major page faults: 81,634 in total; other 27 of 98 profiles record 57,102 more. F19's profiles record zero. F20's minimum sampled MemAvailable is 27.589 GiB against 33.572 GiB for F19. Paths differ substantially (F20 112 updates with 18 direct regions; F19 114 with none). Recorded event neighborhood is not a measured physical copy interval or causal exposure. Process-level fault counts do not identify bytes or attribute a cost to a particular worker.

Stratifying F20 by block, direct-region count and before/after first recorded completion near an update leaves no stratum with both neighborhood states. B1/18 direct regions has 6 preceding observations (2 major-fault positive), and 22 later observations (all positive, all with the completion neighbor). No later B1/18 comparator lacking that neighbor. The helper counts each group's exposure/outcome states, distinguishes absent comparator from zero observed positives, and supports checking comparability in other projects; it cannot establish causation.

## Reproduction / Reproducción

From repository root:

```bash
python atlas/estudios/archivo_19_20/test_estratos.py
python atlas/estudios/archivo_19_20/analizar.py
```

[240 paired-profile rows](updates.csv) · [results and strata](resultado.json). Source decoded hashes verified. Standard library only, no historical code executed, no models, no intervention. CC0.
