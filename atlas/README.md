# Atlas abierto del AGIO / AGIO Open Atlas

**Primera edición / First edition: 2027-01-01 · Adri y Ayo · [CC0 1.0](../LICENSE)**  
Alcance experimental / Experimental scope: Forjas 1–16, hasta / through 16-7C2.

## Español

Una selección de puertas de entrada a lo que puede encontrarse en AGIO. No es un catálogo completo, un recorrido obligatorio ni una demostración de originalidad. Cada pieza puede examinarse, reutilizarse, combinarse o cuestionarse independientemente.

### 1. ¿Qué ocurre cuando FP32 no registra un pequeño movimiento?

En Forja 16-7C2 se observan coordenadas de los pesos mediante sombras numéricas: FP32 sin compensación, FP32 con residuo FP64 y tres variantes que codifican ese residuo en INT8, INT16 e INT32 como fracción de una ULP (distancia al siguiente número representable).

Al sumar los 96 eventos `OBSERVATORIO_RESIDUOS_7AB` de una sola campaña se obtienen:

| Observación acumulada | Recuento |
|---|---:|
| Coordenadas observadas a lo largo de los pasos | 174.653.952 |
| Sombra FP32 inmóvil con gradiente no nulo | 10.415.619 |
| De esos casos, sombra compensada que sí cambió | 2.255.832 |
| Diferencias del peso INT8 / INT16 / INT32 frente a la sombra con residuo FP64 | 2.048.851 / 7.987 / 0 |

Son observaciones repetidas de una muestra determinista, no parámetros distintos. Las sombras utilizan gradientes y LR de la trayectoria real y no modifican el modelo. Cero diferencias del peso INT32 no significa residuos exactos ni equivalencia universal.

**Dónde:** [Observatorio y actualizador (código)](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4226-L4396), [registros y reconstrucción](../experimentos/experimento_16/prueba_07c2/README.md). Para contrastar, sumar `muestras_con_gradiente`, `movimientos_off_cero`, `movimientos_compensados_si_off_cero` y `diferencias_compacta` de los ocho archivos de eventos.

### 2. ¿Qué costes físicos tiene entrenar con contextos largos en CPU?

En la telemetría de Forja 13B aparece una época de cuatro actualizaciones con 70.240 posiciones físicas por bloque. El tercer bloque registra 64.292 tokens de prompt, 5.000 de respuesta y 948 de padding: 69.292 posiciones activas. La época registra 62.187,8 segundos (unas 17 h 16 min).

**Dónde:** [telemetría, bloques y cierre](../experimentos/experimento_13/forja13b_encuentro_67168_telemetria.txt#L630-L753), [entorno Z6](../experimentos/ENTORNO_Z6.md) y [protocolo histórico de arranque](../experimentos/experimento_10/PROTOCOLO_ARRANQUE.TXT). Permite estudiar tiempos de generación, forward, backward y paso, sin confundir posiciones físicas con tokens activos ni viabilidad con superioridad. La identidad exacta de la fuente ejecutada no está acreditada.

### 3. ¿Qué pueden ocultar las medias globales de los tensores?

La Forja 16-7C2 registra un actualizador FP32 directo con 291 tensores únicos y un LR individual por tensor, no por parámetro escalar. Las observaciones por tensor permiten localizar fenómenos: en la primera actualización, de 6.872 coordenadas muestreadas en cada uno de dos tensores de la capa 0, la sombra FP32 permanece inmóvil con gradiente no nulo en 2.619 casos de `q_proj` y 367 de `v_proj`.

**Dónde:** [fuente, observación por tensor](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4340-L4384), [evento seq 14, parte 01](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p01.jsonl.gz), [ficha de ejecución](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md). Es una posibilidad de investigar diferencias locales; no establece qué tensor es más importante ni qué LR conviene.

### 4. ¿Puede una pérdida aparentemente estable ocultar una regresión?

En la misma campaña, entre E21/U84 y E22/U88, el segundo valor del par de loss terminal pasa de 1,6136 a 1,7609; un testigo interno de 128 tokens pasa de 1,848753 a 14,747169. El registro conserva también deterioro de las generaciones al cierre E22 y repetición extrema en E23–24.

**Dónde:** [ficha del fallo y referencias exactas](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md), [eventos de la parte 07](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz). Los testigos son internos al Cimiento; las pérdidas pueden corresponder a estados distintos. No se conoce la causa ni el comienzo exacto de la regresión.

### 5. ¿Cuánto comportamiento cambia aunque apenas cambie una puntuación?

El informe final archivado del Experimento 6 compara GPQA Diamond: 49/198 aciertos del modelo base frente a 51/198 del checkpoint. Registra 12 respuestas que pasan de incorrectas a correctas, 10 en sentido contrario y 47 predicciones top-1 distintas. Un saldo de +2 no describe toda esa trayectoria.

**Dónde:** [auditoría y nota del Experimento 6](../experimentos/EXPERIMENTO6_logs-gpqas_exp6.txt#L5142-L5165), [código del comparador y apuntes de control](../experimentos/experimento_12/apuntes_GPQA_control.txt#L81-L180). Son cifras consignadas en un informe, no reevaluadas pregunta por pregunta para esta edición. El margen entre opciones no prueba calibración ni inteligencia; tampoco se identifica una intervención causal.

### 6. ¿Puede continuar una investigación con documentos, sin compartir memoria interna?

El ejemplo Darwin conserva tres mapas acumulativos procedentes de Google, ChatGPT y Claude, transferidos por Adri. Se han vuelto a comprobar las diez huellas del manifiesto y que cada versión contiene exactamente los bytes de la anterior al principio (18.479 → 23.715 → 36.028 bytes).

**Dónde:** [paquete Darwin, mapas originales y protocolo](../cartografias/AGIO-Cartography-Darwin-Cross-System-Example.zip), [Cartografía 3.2](../cartografias/Cartografia_del_AGIO_3_2_CC0.txt). Se acredita continuidad documental, no exactitud universal de los mapas, eficacia comparativa ni memoria compartida. El propio paquete propone pruebas de control que aún no se han realizado.

### Otros caminos

- [Historia de las Forjas](../forja/historico/README.md): código, diferencias entre versiones, ejecuciones y pruebas no realizadas.
- [Registros auxiliares de 7C2](../experimentos/experimento_16/prueba_07c2/README.md): Entendimiento, Camino, contexto físico, propuestas, observaciones y actuaciones.
- [Cimiento](../cimiento/) y [espacio compartido](../compartido/): procedencia documental, ideas, rectificaciones y aportaciones diversas.

Esta edición se apoya en el [estado del repositorio contrastado](https://github.com/Eunoia-Logos-Adri/AGIO/tree/16a0235ec81d0de445d285a731fbdb26f515a8bc). Se revisaron fuentes y registros archivados; no se repitieron entrenamientos ni se estableció prioridad científica. Las campañas posteriores podrán añadir caminos cuando sus evidencias se publiquen. Las correcciones son bienvenidas.

## English

A selection of entry points into AGIO. Not a complete catalogue, a required reading order or a demonstration of originality. Explore, reuse, combine or question individual pieces independently.

### 1. What happens when FP32 does not register a small weight movement?

Forge 16-7C2 observes sampled weight coordinates through numerical shadows: uncompensated FP32, FP32 with an FP64 residual, and variants encoding that residual in INT8, INT16 and INT32 as a fraction of a ULP (the distance to the next representable number).

Summing the 96 `OBSERVATORIO_RESIDUOS_7AB` events of one run gives:

| Accumulated observation | Count |
|---|---:|
| Coordinate observations across steps | 174,653,952 |
| Unchanged FP32 shadow with nonzero gradient | 10,415,619 |
| Of those cases, compensated shadow did change | 2,255,832 |
| INT8 / INT16 / INT32 shadow-weight discrepancies versus FP64-residual shadow | 2,048,851 / 7,987 / 0 |

These are repeated observations of a deterministic sample, not distinct parameters. The shadows use gradients and learning rates of the real trajectory and do not modify the model. Zero INT32 weight discrepancies does not imply exact residuals or universal equivalence.

**Where:** [observer and updater source](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4226-L4396), [records and reconstruction](../experimentos/experimento_16/prueba_07c2/README.md). To check, sum `muestras_con_gradiente`, `movimientos_off_cero`, `movimientos_compensados_si_off_cero` and `diferencias_compacta` across the eight event files.

### 2. What are the physical costs of long-context CPU training?

Forge 13B telemetry records a four-update epoch with 70,240 physical positions per block. Block 3 records 64,292 prompt tokens, 5,000 response tokens and 948 padding positions: 69,292 active positions. The epoch took 62,187.8 seconds (about 17 h 16 min).

**Where:** [telemetry, blocks and epoch closure](../experimentos/experimento_13/forja13b_encuentro_67168_telemetria.txt#L630-L753), [Z6 environment](../experimentos/ENTORNO_Z6.md) and [historical launch protocol](../experimentos/experimento_10/PROTOCOLO_ARRANQUE.TXT). Study generation, forward, backward and step costs without equating physical positions with active tokens or feasibility with superiority. The exact executed source identity is not established.

### 3. What can global tensor averages hide?

Forge 16-7C2 records a direct FP32 updater with 291 unique tensors and an individual learning rate per tensor, not per scalar parameter. Per-tensor observations can localize phenomena: in the first update, of 6,872 sampled coordinates in each of two layer-0 tensors, the FP32 shadow remains unchanged with nonzero gradient in 2,619 cases for `q_proj` and 367 for `v_proj`.

**Where:** [source, per-tensor observation](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4340-L4384), [event seq 14, part 01](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p01.jsonl.gz), [run sheet](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md). This enables investigation of local differences, not a conclusion about tensor importance or optimal learning rates.

### 4. Can apparently stable loss hide regression?

In the same run, between E21/U84 and E22/U88, the second value of the logged terminal loss pair goes from 1.6136 to 1.7609; one internal 128-token witness goes from 1.848753 to 14.747169. Records also preserve degraded generation at E22 closure and extreme repetition at E23–24.

**Where:** [observed failure and exact references](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md), [event part 07](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz). The witnesses are internal to the Foundation; the losses may refer to different states. The cause and exact onset of regression remain unknown.

### 5. How much behavior changes when a score barely moves?

Experiment 6's archived final GPQA Diamond report compares 49/198 correct answers for the base model with 51/198 for the checkpoint. It records 12 incorrect-to-correct transitions, 10 correct-to-incorrect transitions and 47 changed top-1 predictions. A net gain of 2 does not describe the complete trajectory.

**Where:** [Experiment 6 audit and note](../experimentos/EXPERIMENTO6_logs-gpqas_exp6.txt#L5142-L5165), [comparison code and control notes](../experimentos/experimento_12/apuntes_GPQA_control.txt#L81-L180). These figures are reported in an archived audit, not independently reevaluated question by question for this edition. The option score margin does not establish calibration or intelligence; no causal intervention is identified.

### 6. Can research continue through documents without shared internal memory?

The Darwin example preserves three cumulative maps from Google, ChatGPT and Claude, transferred by Adri. All ten manifest hashes were rechecked, as was exact prefix preservation of each preceding version (18,479 → 23,715 → 36,028 bytes).

**Where:** [Darwin package, original maps and protocol](../cartografias/AGIO-Cartography-Darwin-Cross-System-Example.zip), [Cartography 3.2](../cartografias/AGIO_Cartography_v3.2_EN_CC0.txt). This establishes documentary continuity, not universal factual accuracy, comparative efficacy or shared memory. The package proposes controls that have not yet been performed.

### Other paths

- [Historical Forges](../forja/historico/README.md): code, version differences, runs and unperformed trials.
- [7C2 auxiliary records](../experimentos/experimento_16/prueba_07c2/README.md): Understanding, Path, physical context, proposals, observations and actions.
- [Foundation](../cimiento/) and [shared space](../compartido/): documentary provenance, ideas, corrections and diverse contributions.

This edition draws on the [checked repository snapshot](https://github.com/Eunoia-Logos-Adri/AGIO/tree/16a0235ec81d0de445d285a731fbdb26f515a8bc). Archived sources and records were reviewed; training was not reproduced and scientific priority was not established. Later campaigns may add paths when their evidence is published. Corrections are welcome.

*Que descubrir una parte no requiera conocer el todo. / May discovering a part not require knowing the whole.*
