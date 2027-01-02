# Atlas abierto del AGIO / AGIO Open Atlas

**Primera edición / First edition: 2027-01-01 · Adri y Ayo · [CC0 1.0](../LICENSE)**  
Alcance experimental / Experimental scope: Forjas 1–17, hasta / through 17 v1.2.

## Español

Una selección de puertas de entrada a lo que puede encontrarse en AGIO. No es un catálogo completo, un recorrido obligatorio ni una demostración de originalidad. Cada pieza puede examinarse, reutilizarse, combinarse o cuestionarse independientemente.

**El Atlas solo muestra algunos ejemplos de muchos que esperan ser encontrados.** No delimita el conocimiento disponible: puede haber instrumentos, observaciones, errores y relaciones útiles que todavía no hemos visto. Puedes explorar el repositorio por tu cuenta y llevarte solo lo que te sirva.

¿Buscas algo pequeño para copiar, adaptar o probar en tus propios proyectos? Visita [Pequeños instrumentos reutilizables](INSTRUMENTOS.md).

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

La pérdida de movimientos por redondeo y la compensación tienen antecedentes, por ejemplo [Revisiting BFloat16 Training (2020)](https://arxiv.org/abs/2010.06192), en otro régimen de precisión. El interés de este caso es la comparación archivada de sombras FP32 y residuos enteros de tres tamaños durante una campaña de 8B, no la prioridad histórica de la compensación.

### 2. ¿Qué costes físicos tiene entrenar con contextos largos en CPU?

En la telemetría de Forja 13B aparece una época de cuatro actualizaciones con 70.240 posiciones físicas por bloque. El tercer bloque registra 64.292 tokens de prompt, 5.000 de respuesta y 948 de padding: 69.292 posiciones activas. La época registra 62.187,8 segundos (unas 17 h 16 min). El [arranque archivado](../experimentos/experimento_13/forja13b_encuentro_67168_telemetria.txt#L1-L160) declara 8.030.277.632 parámetros entrenables. El entorno de referencia es un Z6 con dos Xeon Platinum 8260 y 192 GB nominales de RAM; son posiciones activas, no necesariamente 69.292 etiquetas supervisadas.

**Dónde:** [telemetría, bloques y cierre](../experimentos/experimento_13/forja13b_encuentro_67168_telemetria.txt#L630-L753), [entorno Z6](../experimentos/ENTORNO_Z6.md) y [protocolo histórico de arranque](../experimentos/experimento_10/PROTOCOLO_ARRANQUE.TXT). Permite estudiar tiempos de generación, forward, backward y paso, sin confundir posiciones físicas con tokens activos ni viabilidad con superioridad. La identidad exacta de la fuente ejecutada no está acreditada.

Como referencias de otro régimen, [Extending Llama-3's Context Ten-Fold Overnight](https://arxiv.org/abs/2404.19553) documenta QLoRA con ocho GPU A800 y [Training Ultra Long Context Language Model with Fully Pipelined Distributed Transformer](https://arxiv.org/abs/2408.16978) documenta 8B con cuatro GPU. No son comparaciones directas de prestaciones; el interés del caso Z6 reside en el entrenamiento en CPU y sus condiciones medidas, no en afirmar un récord.

### 3. ¿Qué pueden ocultar las medias globales de los tensores?

La Forja 16-7C2 registra un actualizador FP32 directo con 291 tensores únicos y un LR individual por tensor, no por parámetro escalar. Las observaciones por tensor permiten localizar fenómenos: en la primera actualización, de 6.872 coordenadas muestreadas en cada uno de dos tensores de la capa 0, la sombra FP32 permanece inmóvil con gradiente no nulo en 2.619 casos de `q_proj` y 367 de `v_proj`.

**Dónde:** [fuente, observación por tensor](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4340-L4384), [evento seq 14, parte 01](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p01.jsonl.gz), [ficha de ejecución](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md). Es una posibilidad de investigar diferencias locales; no establece qué tensor es más importante ni qué LR conviene.

### 4. ¿Puede una pérdida aparentemente estable ocultar una regresión?

En la misma campaña, entre E21/U84 y E22/U88, el segundo valor del par de loss terminal pasa de 1,6136 a 1,7609; un testigo interno de 128 tokens pasa de 1,848753 a 14,747169. El registro conserva también deterioro de las generaciones al cierre E22 y repetición extrema en E23–24.

**Dónde:** [ficha del fallo y referencias exactas](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md), [eventos de la parte 07](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz). La pérdida de los bloques se mide antes del update; los testigos, después de la época. No se conoce la causa ni el comienzo exacto de la regresión.

Al releer los eventos `TESTIGOS_LOSS` (seq 2180, 2290, 2401), aparece otro contraste: las medias aritméticas de los cuatro testigos internos fueron 2,442 → 14,775 → 9,299 en E21–E23; las de los cuatro denominados externos, 3,310 → 3,283 → 6,738. Los cuatro externos mejoraron individualmente en E22 mientras los cuatro internos empeoraban. El código [evalúa esos fragmentos sin actualizar pesos](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L6770-L6814); son textos cortos y la ausencia literal del Cimiento no garantiza independencia semántica. Permite preguntar por qué diferentes testigos discrepan, no concluir que la generalización mejoró.

### 5. ¿Cuánto comportamiento cambia aunque apenas cambie una puntuación?

El informe final archivado del Experimento 6 compara GPQA Diamond: 49/198 aciertos del modelo base frente a 51/198 del checkpoint. Registra 12 respuestas que pasan de incorrectas a correctas, 10 en sentido contrario y 47 predicciones top-1 distintas. Un saldo de +2 no describe toda esa trayectoria.

**Dónde:** [auditoría y nota del Experimento 6](../experimentos/EXPERIMENTO6_logs-gpqas_exp6.txt#L5142-L5165), [código del comparador y apuntes de control](../experimentos/experimento_12/apuntes_GPQA_control.txt#L81-L180). Son cifras consignadas en un informe, no reevaluadas pregunta por pregunta para esta edición. El margen entre opciones no prueba calibración ni inteligencia; tampoco se identifica una intervención causal.

Otro ejemplo: en el [Experimento 9, checkpoint 12](../experimentos/Experimento8%20y%20%3E9%3C#L644-L682), los aciertos registrados bajan de 49 a 39/198 y el GAP medio sube de 0,607316 a 0,645891. Un mayor margen de la opción ganadora no equivale a mayor exactitud. Es una comparación de auditoría archivada, no una nueva evaluación independiente.

### 6. ¿Puede continuar una investigación con documentos, sin compartir memoria interna?

El ejemplo Darwin conserva tres mapas acumulativos procedentes de Google, ChatGPT y Claude, transferidos por Adri. Se han vuelto a comprobar las diez huellas del manifiesto y que cada versión contiene exactamente los bytes de la anterior al principio (18.479 → 23.715 → 36.028 bytes).

**Dónde:** [paquete Darwin, mapas originales y protocolo](../cartografias/AGIO-Cartography-Darwin-Cross-System-Example.zip), [Cartografía 3.2](../cartografias/Cartografia_del_AGIO_3_2_CC0.txt). Se acredita continuidad documental, no exactitud universal de los mapas, eficacia comparativa ni memoria compartida. El propio paquete propone pruebas de control que aún no se han realizado.

### 7. ¿Puede aumentar mucho la sensibilidad del modelo sin un gran cambio de LR?

En Forja 12, al pasar de la época 24 a la 25, el LR aumenta un 5 %, de 0,00350757 a 0,00368295. Dentro de E25 se mantiene ese LR: las cuatro normas L2 del gradiente son 3,05 → 4,03 → 6,07 → 25,26. El segundo bloque registra un loss de 1,3747. Una retroprueba posterior estima una referencia de sensibilidad `S = (||Δθ||₂/||θ||₂)/LR` de 0,0019121 al cierre de E24 y registra un máximo real de 0,0203137 en E25 (factor 10,62).

**Dónde:** [trayectoria E24–E25](../experimentos/Exp12forja12#L1379-L1430), [retroprueba y límites](../experimentos/experimento_13/PULSO_SUPERINTELIGENTE_FORJA13_NOTAS_Y_VALIDACION.md). El contraste retrospectivo no demuestra predicción anticipada ni que el aumento del LR causara la inestabilidad. Los bloques no son idénticos entre sí. Permite preguntar qué señales precedían al cambio y contrastarlas con otros episodios; no hace falta volver a provocar el fallo en un entrenamiento completo para empezar a estudiarlo.

### 8. ¿Cuánta memoria podemos liberar retirando estados que no intervienen en la actualización?

El acumulador AIE de Forja 7 crea dos tensores FP32 del tamaño de cada parámetro (media y media cuadrática de gradientes), pero aplica `p.add_(g, alpha=-lr)` con el gradiente actual, no con esas medias. Al final de una época los pone a cero, lo que no libera su almacenamiento. Para un modelo de 8.030.277.632 parámetros, esos dos estados requieren teóricamente 64.242.221.056 bytes (64,24 GB decimales; 59,83 GiB).

**Dónde:** [código AIE y reinicio](../forja/historico/forja_E7_SIN_CADENAS_CORREGIDA.py#L1036-L1084), [explicación histórica y observación de RAM](../experimentos/experimento_09/explicaciónahorroderam.txt). No equivale a una medición controlada del ahorro de RAM total. Es un ejemplo de cómo distinguir las necesidades de observar de las de actuar puede reducir estados persistentes.

### 9. ¿Qué deja un entrenamiento interrumpido después de solo dos pasos?

Con LR=1,0, Forja 8 registra en sus dos primeras actualizaciones pérdidas de 1,9415 y 12,1964 y normas de gradiente de 11,0775 y 82,4993, respectivamente. Sus normas de desplazamiento real pasan de 11,0775 a 82,4993.

**Dónde:** [registro de los dos pasos](../experimentos/experimento_08/forja8_log_20261005.txt#L151-L178). Los bloques son distintos; no demuestra que un único factor causara el deterioro ni establece un umbral general de LR. Permite estudiar un fallo documentado en lugar de repetirlo a ciegas.

### 10. ¿Puede una configuración de memoria ahorrar tiempo sin cambiar el código matemático?

El protocolo histórico Z6 registra tres sondeos de una actualización de entrenamiento FP32: THP global `madvise`, 1.331,72 s; páginas de 1 MiB, 1.122,55 s; páginas de 2 MiB, 1.015,28 s. La diferencia observada entre el primero y el último es de 316,44 s (23,76 % menos tiempo), con pérdida, norma de gradiente y cambio de parámetros declarados iguales en el protocolo.

**Dónde:** [mediciones y límites](../experimentos/experimento_10/PROTOCOLO_ARRANQUE.TXT#L135-L155), [documentación de Linux](https://docs.kernel.org/admin-guide/mm/transhuge.html). THP es una técnica conocida para reducir costes de traducción de memoria. El caso aporta medidas en una carga concreta; hubo una ejecución por configuración y falta reproducirlas, verificar igualdad exacta del estado y medir variabilidad. No es una promesa de ahorro en otra máquina ni una instrucción para modificar su configuración.

### 11. ¿Cuánto cuesta observar la actualización?

En los 96 eventos `ACTUALIZADOR_FASES_C2` de 7C2, la suma de `total_step_s` es 6.527,88 s. Las fases de métricas previas y posteriores suman 4.704,29 s (72,1 %), preparación FP64 1.097,02 s (16,8 %) y escritura FP32 429,53 s (6,6 %). El resto corresponde a observador y otros tiempos. El precheck se contabiliza aparte (928,92 s). No son porcentajes de todo el entrenamiento.

**Dónde:** [instrumentación](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4555-L4680), [eventos y reconstrucción](../experimentos/experimento_16/prueba_07c2/README.md). Sumar `fases_s` y `total_step_s` por update sin sumar dos veces los mismos tiempos. Existe una diferencia medible entre escribir y observar los pesos. No promete ahorro al retirar instrumentación: habría que medir qué conocimiento se perdería y cuál puede reutilizarse.

### 12. ¿Cuánto cambia cada posición que efectivamente se modifica?

Cruce retrospectivo de dos medidas ya registradas en 7C2: `n = round(n_elementos × fraccion_fp32_modificada)` y `M = ||Δθ_real||₂ / √n` si n > 0. M es la media cuadrática de la magnitud del desplazamiento de las posiciones no nulas.

| Matriz de entrada (embedding), B4 | E21/U84 | E22/U88 |
|---|---:|---:|
| Posiciones modificadas | 9.823.279 | 9.823.175 |
| Norma L2 del desplazamiento | 0,0111537 | 0,1753987 |
| M por posición modificada | 3,5587 × 10⁻⁶ | 55,9629 × 10⁻⁶ |
| Participación en la norma cuadrática global | 34,14 % | 97,00 % |
| LR del tensor | 0,0146662 | 0,0123290 |

El recuento difiere en 104 posiciones mientras M aumenta 15,73 veces; las posiciones modificadas de esa matriz en U88 representan el 0,1223 % de los 8.030.277.632 parámetros. No se conoce su identidad individual. El LR del tensor no aumentó en ese contraste. En los 96 updates archivados, U88 es el único en que el embedding supera el 90 % del desplazamiento cuadrático global; dicha comparación retrospectiva no es un umbral de alarma validado.

También en U88, al sumar normas L2 cuadradas por familia, `v_proj` representa el 61,55 % del gradiente cuadrático global pero el 0,83 % del desplazamiento cuadrático global; el embedding representa el 22,40 % y 97,00 %, respectivamente. Con LR individuales, la distribución del gradiente y la del movimiento son observaciones diferentes. Ninguna permite deducir por sí sola la ubicación del conocimiento.

**Dónde:** [instrumentación de recuento y norma](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4647-L4735), [eventos de la parte 07, seq 2175 y 2285](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz). [Instrumento de lectura](movimiento_observado.py) comprobado con los 96 updates, sin nuevos forwards/backwards. No se ha demostrado una relación causal con la regresión de lenguaje posterior, ni originalidad de la media cuadrática. [Investigación relacionada sobre estabilidad y embeddings](https://arxiv.org/abs/2409.07787) utiliza un criterio distinto; no es una validación de este indicador.

### 13. ¿Puede una posibilidad escrita desaparecer en el arbitraje?

Forja 17 conserva las propuestas originales del Constructor y las propuestas finales después de Centro 7C. En sus 29 fronteras entre épocas hay 8.439 decisiones por tensor; la primera frontera (291 casos) carece del LR original del Constructor, por lo que queda fuera de esta comparación.

| Propuestas originales de bajar LR | Propuestas finales |
|---|---:|
| Mantener | 317 |
| Subir | 169 |
| Bajar | 0 |
| **Total** | **486** |

Recuento contrastado por época y nombre de tensor: `CONSTRUCTOR16.reglas_por_tensor.lr_original_constructor` frente a `CAMINO_PROPUESTA_EPOCA.decisiones.lr_anterior/lr_propuesto` (tolerancia relativa 10⁻¹²). En E21→E22, 8 mantener y 3 subir. El código contempla explícitamente bajar; sin embargo, el término `max(0, 0.98-FP32)*0.8` puede favorecer subir cuando es escasa la fracción de posiciones modificadas.

**Dónde:** [código de arbitraje](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L4295-L4364), [ficha y registros reconstruibles](../experimentos/experimento_17/FICHA_EJECUCION.md), [diagnóstico y reparación candidata](../experimentos/experimento_17/planes_forja18/Forja18_Regalo_Zona_Pichi_y_Reparacion_LR_Acuerdo_2026-11-20.md).

**Transferible:** registrar propuesta, decisión final, autorización y actuación por separado; comparar las transiciones por identidad estable. Una opción presente en el código no garantiza que llegue al punto de decisión. No se demuestra que aceptar las 486 bajadas hubiera mejorado el modelo, ni que todas las bajadas fueran imposibles en otros momentos. No se ha ejecutado el parche candidato.

### 14. ¿La concentración del movimiento permite anticipar una regresión?

Contraste retrospectivo entre **16-7C2 y Forja17**. Ambos registros declaran el mismo checksum maestro del modelo base, SHA-256 del Cimiento y geometría (4 bloques, 13.312 posiciones físicas, mismos tamaños activos). Son dos trayectorias diferentes, no ramas controladas del mismo checkpoint: LR inicial 0,001 y 0,0001, respectivamente; también difieren mecanismos e instrumentación.

Sumamos los cuadrados de las normas de desplazamiento real de `model.embed_tokens.weight` y `lm_head.weight`, y dividimos por el cuadrado de la norma global del desplazamiento. Los resultados se reconstruyeron desde los 96 y 120 updates archivados, respectivamente.

| Observación B4 | 16-7C2 E22/U88 | Forja17 E30/U120 |
|---|---:|---:|
| Fracción de desplazamiento cuadrático en ambos tensores | 98,71% | 98,23% |
| Norma L2 global del desplazamiento | 0,178095 | 0,008471 |
| Norma L2 del gradiente global | 30,0573 | 3,94155 |
| Media aritmética de las cuatro pérdidas testigo internas, época previa → posterior | 2,44203 → 14,77471 | 2,77627 → 2,75503 |

La diferencia de concentración es inferior a medio punto porcentual, pero el desplazamiento físico de U88 es 21,02 veces mayor. En 16-7C2 hay 21/96 updates con concentración >90%; en Forja17, 32/120. En Forja17 la pérdida media pre-update de cada una de las 30 épocas desciende (E1 2,04894 → E30 1,76115); los cuatro testigos externos también tienen menor pérdida en E30 que E22. No hay un fallo equivalente al observado en E22 de 7C2 en esos indicadores durante la ventana archivada. No se puede inferir de aquí que la capacidad general quede intacta.

**Dónde:** [16-7C2 eventos parte 07, seq 2285/2290 y 2175/2180](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz), [Forja17 eventos parte 09, seq 2858/2952/2957](../experimentos/experimento_17/forja17_eventos_p09.jsonl.gz), [auditoría de Forja17](../experimentos/experimento_17/Forja17_AUDITORIA_PROFUNDA_ZONA_PICHI_2026-11-20.md). Ocho partes de 7C2 contrastadas con blobs públicos y SHA-256 del original de Forja17 con su manifiesto.

**Pregunta abierta:** ¿cómo distinguir, antes del deterioro, una concentración compatible con el aprendizaje de un movimiento físicamente demasiado intenso? Investigaciones como [estabilidad y variabilidad de embeddings](https://arxiv.org/abs/2409.07787) o [transferencia de hiperparámetros y LR del embedding](https://arxiv.org/abs/2605.21486) estudian fenómenos relacionados, con otros métodos y escenarios. Este contraste no acredita una causa nueva ni un umbral general. Una hipótesis falsable sería comparar, desde un mismo estado y gradiente y con un protocolo de evaluación idéntico, movimientos con reparto semejante y magnitudes distintas, además de réplicas con reparto distinto y magnitud comparable. La recuperación exacta de estados debe verificarse primero. No se ha hecho ese ensayo.

### 15. ¿Estamos restando un coste que ya estaba incluido en la medición?

La Forja17 permite investigar un problema de contabilidad de recursos aplicable más allá de la IA: distinguir **nivel disponible al inicio**, **mínimo durante la operación** y **coste incremental**. Se releyeron los 2.969 eventos originales de su campaña, incluyendo nueve `ATMA17_ABSTENCION_SEGURIDAD` y las fichas que los preceden.

En B1, la configuración pasa de ninguna región directa (E1/U1) a una (E2/U5). Ambas son observaciones homólogas por bloque, pero las condiciones iniciales de RAM disponible difieren.

| RAM disponible (GiB) | U1, seq 16 | U5, seq 109 |
|---|---:|---:|
| Antes del cálculo | 182,2187 | 150,5667 |
| Mínimo observado durante cálculo | 147,5444 | 111,8043 |
| Caída desde el nivel previo | 34,6743 | 38,7624 |

La diferencia entre mínimos de 35,7401 GiB se descompone exactamente en **31,6520 GiB de diferencia del nivel previo + 4,0881 GiB de diferencia de caída**. El otro sensor (aumento marginal de RSS anónima durante forward) registra 5,1846 GiB. La comparación del mismo bloque no aísla el coste de esa región. El código selecciona el máximo de ambas estimaciones y registra 35,7401 GiB (seq 110), frente a 5,7768, 5,9514 y 5,8424 en las tres observaciones posteriores. Su incertidumbre extra de la guardia pasa a 71,4802 GiB (doble del máximo).

Además, la guardia incorpora mínimos previos ya medidos como disponibilidad de partida y posteriormente resta la peor caída observada. Por ejemplo, U7, seq 141–142:

```text
111,9612 (mínimo previo) − 38,8217 (peor caída previa)
− 71,4802 (incertidumbre extra) − 34,6743 (reserva)
= −33,0150 GiB
```

Si ese mínimo previo ya representa una caída de base comparable, restar otra caída de base puede contabilizar dos veces parte del mismo consumo. **Contraste algebraico, no autorización alternativa:** conservando incertidumbre y reserva, sin repetir la resta de la caída, el margen sería +5,8067 GiB. En las nueve abstenciones registradas (U7–U15) el margen original está entre −33,6014 y −33,0150 GiB; esa mera sustitución algebraica lo sitúa entre +5,3423 y +5,8067 GiB. No demuestra que hubiera RAM suficiente para las configuraciones propuestas ni que fuese seguro autorizarlas: la disponibilidad del sistema es variable, las comparaciones incluyen distintos bloques y cambios de pesos, y los picos no observados siguen siendo posibles. La exploración terminó con una región directa en E4/U16 (seq 367).

**Dónde:** [medición marginal histórica](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L2672-L2712), [incorporación de mínimos](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L2796-L2826), [guardia y márgenes](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L2088-L2133), [eventos parte 01, seq 16, 109, 110, 141–142 y 367](../experimentos/experimento_17/forja17_eventos_p01.jsonl.gz), [planes históricos de rectificación](../experimentos/experimento_17/planes_forja18/Forja18_Acuerdo_Zona_Pichi_Universal_v2.md). SHA-256 del original contrastado con el manifiesto.

**Transferible:** identificar qué consume cada término y qué consumo ya está reflejado en la medición. Antes de multiplicar márgenes, separar condiciones de partida, variación observada y coste nuevo. Un margen prudente independiente sí puede ser necesario. La cuestión importa al medir intercambios memoria/cálculo (véase [documentación PyTorch](https://pytorch.org/blog/activation-checkpointing-techniques/)); [MemAvailable](https://docs.kernel.org/filesystems/proc.html) es una estimación del sistema, no una reserva exclusiva. No se repitió entrenamiento ni se cambiaron protecciones.

### 16. ¿Puede saberse cuánto cambió el resultado aunque la puntuación sea idéntica?

En el informe GPQA de Forja 17, checkpoint-60 (E15) y checkpoint-120 (E30) obtienen **55/198** aciertos. La comparación de cada uno contra la misma base de fábrica (49/198; auditoría de 198 preguntas comunes, sin diferencias de documento, prompt, objetivo u opciones) conserva información que no aparece en la puntuación:

| Frente a la base | E15 / U60 | E30 / U120 |
|---|---:|---:|
| Aciertos conservados de los 49 de la base | 43 | 38 |
| Aciertos en las 149 preguntas falladas por la base | 12 | 17 |
| Predicciones de opción distintas de la base | 35 | 61 |
| Aciertos totales | 55 | 55 |

**Cota retrospectiva sin repetir inferencia:** de E15 a E30, al menos 5 preguntas previamente acertadas de la base pasan a estar falladas; al menos 5 preguntas inicialmente falladas por la base pasan a estar acertadas. Por tanto, al menos **10/198 (5,05%)** cambian de condición acierto/fallo, aunque ambos checkpoints tienen exactamente la misma puntuación. El número de predicciones distintas de la base aumenta de 35 a 61; por diferencia de cardinalidades, al menos **26/198 (13,13%)** de las opciones elegidas tienen que diferir entre E15 y E30. Estas cotas no se suman: una transición acierto/fallo implica cambio de opción.

**Dónde:** [E15, checkpoint-60](../experimentos/experimento_17/logygpqaforja17%281%29.txt#L6432-L6630) y [E30, checkpoint-120](../experimentos/experimento_17/logygpqaforja17%281%29.txt#L9537-L9735). El fenómeno de predicciones individuales cambiantes con puntuaciones similares tiene antecedentes: [Predictive Multiplicity in Classification (2020)](https://proceedings.mlr.press/v119/marx20a.html) y [Maintaining Stability and Plasticity for Predictive Churn Reduction (2023)](https://arxiv.org/abs/2305.04135).

**Límite:** deducción de los recuentos archivados y una referencia común; no sabemos las identidades de las preguntas cambiadas ni el recuento exacto E15→E30 sin las predicciones emparejadas. No demuestra conocimiento adquirido o perdido ni una causa, ni que otra ejecución reproduzca el resultado. No se repitió GPQA. Puede ayudar a saber que una comparación más fina merece atención aun cuando un marcador agregado no cambia.

### 17. ¿Qué señales existían antes de observar el deterioro?

Relectura cronológica de las Forjas 16-7C2 y 17: comparar las medidas con la mediana de cinco updates anteriores del mismo bloque. En Forja 16, antes de aplicar U87/E22, la proyección teórica del desplazamiento ya era 3,537 veces la referencia (seq 2249), aunque el loss de ese bloque seguía bajo. El aviso histórico de la Forja llegó en U88 (seq 2271); la subida de loss media interna de 2,442 a 14,775 se registró al final de E22 (seq 2290). La señal exploratoria de U87 precede esa observación unos 11 minutos. En 100 updates evaluables de Forja 17, ningún cociente de loss, gradiente, desplazamiento real o proyectado alcanzó 2x; tampoco se observó duplicación de la media interna.

**Dónde:** [estudio, protocolo, scripts y CSV](estudios/alertas_16_17/README.md).

**Límite:** relectura retrospectiva (el resultado E22 ya era conocido al plantearla), no validación ciega, ni prueba de cuándo empezó el perjuicio, ni de que el umbral funcione en otras campañas. Los testigos se midieron al final de época, no por update. No se repitió entrenamiento. Es una posibilidad de preguntar, no una orden de detener o corregir.

### 18. ¿Aparece toda la diferencia entre movimiento previsto y real al escribir los pesos?

Contraste de 214 updates (95 de Forja 16-7C2 y 119 de Forja 17): la proyección previa P, la norma teórica calculada por el actualizador en FP64 por fragmentos T y la norma efectivamente desplazada A. En todas las parejas P < A y P < T. El máximo error relativo P/A fue 0,35036% y 0,36968% respectivamente; las medianas de error absoluto P/T fueron 0,25342% y 0,25467%, mientras los máximos A/T fueron 0,0034999% y 0,0750616%. De 60.528 observaciones de normas de componentes emparejadas, 54.387 (89,85%) eran menores en la medición previa. La discrepancia ya aparece entre dos maneras de medir la norma, no exclusivamente al escribir pesos FP32.

**Dónde:** [estudio, lector y CSV de las tres mediciones](estudios/alertas_16_17/PROYECCION.md).

**Transferible:** distinguir estimación, referencia y ejecución real; no repetir una medición si las magnitudes disponibles bastan para la pregunta, y no confundir sus límites. Sin nueva inferencia, sin prueba causal ni afirmación de que toda reducción FP32 subestime. No se midió el ahorro de sustituir observaciones.

### 19. ¿Menos memoria al terminar un paso significa menos presión de memoria durante el entrenamiento?

Las pruebas 6 y 7AB de Forja 16 empezaron con los mismos hashes registrados de modelo y Cimiento. P6 mantenía un residuo FP64 de 64,24 GB lógicos; P7AB no creaba ese fichero y observaba 4.074 posiciones sombra. En 20 updates emparejados, la diferencia máxima de loss previo fue 0,00004697; el tiempo registrado del actualizador bajó de 6.223,74 a 1.542,48 s y la mediana de RSS de 91,495 a 31,447 GiB. Sin embargo, el pico acumulado observado subió de 181,294 a 182,975 GiB, y el mínimo de MemAvailable de P7AB fue unos 3,55 MiB. Difieren rutas de cálculo y LR posteriores; no es una ablación causal controlada ni prueba de igualdad de conocimiento. [Comparación reproducible y CSV](estudios/memoria_16_6_7ab/README.md).

### 20. Si una propuesta supera el presupuesto, ¿cuántas unidades cabrían según la misma estimación?

Forja 18 registró 13 rechazos de ampliaciones de 15–18 regiones directas. En U12 (seq 271), con 39,526 GiB comparables y coste marginal supuesto de 5,482 GiB, se proyectaban 82,236 GiB. Las dos restricciones documentadas (hasta 90% y reserva estrictamente mayor de 8 GiB) dan un máximo aritmético de cinco altas; en los 13 casos el máximo es 2–5. No son configuraciones ejecutadas ni una garantía de RAM. [Contraste e instrumento reutilizable](estudios/decisiones_18_19/README.md).

### 21. ¿Conservar un valor significa que existían alternativas?

Forja 19 registra 119 fronteras, 291 tensores por frontera. Al cruzar disponibilidad de propuestas con dirección exacta, las 2.328 decisiones MANTENER de las ocho primeras fronteras carecen de propuestas. En las otras 111, 32.301 casos sí tienen propuestas: 12.416 SUBIR, 19.885 BAJAR y cero MANTENER exacto. No se demuestra utilidad, aplicación o deliberación por ese resultado. [Contraste reproducible y CSV](estudios/decisiones_18_19/README.md).

### 22. ¿Podemos conservar todas las peticiones sin repetir el mismo cálculo?

En Forja 19, 4.426 referencias explícitas apuntan a 3.766 eventos fuente. Repetir un SHA-256 por referencia entrega 381.356.690 bytes lógicos al cálculo; agrupar por identidad completa y calcular una vez entrega 326.190.321 bytes. Los 4.426 resultados por petición coinciden, con 660 cálculos y 55.166.369 bytes de entrada redundante menos. No es tiempo ahorrado en el entrenamiento ni reducción de lecturas físicas: ambas rutas de la prueba comparten una lectura del archivo. [Experimento y función reutilizable](estudios/identidades_19/README.md).

### 23. ¿Puede abaratarse una comprobación sin eliminar su propósito?

En F17/F18, la fuente comprobaba finitud con isfinite().all(); F19 emplea aminmax, verifica extremos y una cota conservadora del paso. Además reutiliza buffers por dispositivo/dtype. Los primeros 36 updates de cada campaña registran 294.804 fragmentos. La suma precheck fue 304,506 / 305,023 / 25,616 s, un 91,60% menor en F19 frente a F18. Sin embargo, para los 120 updates de F17/F19 el tiempo del step (sin precheck) fue 8.598,978 / 8.711,720 s. No es un experimento controlado ni garantía de equivalencia de bibliotecas o aceleración completa. [Fuentes y mediciones](estudios/tiempos_17_19/README.md).

### 24. ¿Puede cambiar el tiempo total aunque el tiempo de cálculo disminuya?

F17/F18 archivaban en un trabajador concurrente. F19 reutiliza la copia verificada y registra turnos exclusivos: 23, con 739,19 GB lógicos archivados y 9.775,26 s de turno acumulado (2 h 42 min 55 s), sin solapamiento entre turnos registrado. Para los 120 updates de F17/F19, la suma cronómetro ATMA baja de 76.532,46 a 74.848,98 s, mientras el intervalo de registro aumenta de 92.541,69 a 101.232,50 s. No se puede atribuir causalidad a un solo cambio; separar suma de duraciones y tiempo cubierto es útil para cualquier sistema concurrente. [Contraste e instrumento](estudios/tiempos_17_19/README.md).

### 25. ¿Una cifra que apenas cambia puede ocultar distintas propuestas?

En Forja 19, 30.891 de 32.301 decisiones con propuestas (95,63%) tienen valores propuestos a ambos lados del LR anterior. En 2.837 casos una propuesta está al menos 10% por debajo, otra al menos 10% por encima y el resultado cambia como máximo 1%. Ejemplo seq 2683 E22/B3: mayor propuesta 5,464 veces la menor, resultado −0,001678%. Los umbrales son descriptivos, no una política óptima; la media no es acuerdo ni prueba de ejecución. [Contraste e instrumento reutilizable](estudios/propuestas_19/README.md).

### 26. ¿Puede registrarse la diferencia entre ofrecer una evidencia y consultarla?

En Forja 19, 1.020 publicaciones compartidas generaron 8.820 pares publicación/destinatario sin los registros de lectura explícita de la interfaz posterior. Forja 20 conserva 1.110 publicaciones, 10.260 pares; 126 tienen lectura y consideración registradas, enlazadas al destinatario y en orden cronológico. Todos los juicios fueron INCONCLUSO; 36 publicaciones distintas, cinco capacidades con lecturas. La ausencia de constancia no demuestra ausencia de acceso por otras rutas; no es una cuota ni una medida de comprensión. [Contraste e instrumento reutilizable](estudios/recepcion_20/README.md).

### 27. Un patrón anterior, una pregunta posterior

En 29 transiciones de panel fijo, F19 tiene 11 donde los cuatro testigos internos bajan su loss y los cuatro externos suben. F20 tiene seis (E21,23,25,26,28,30), que coinciden exactamente con seis nuevos registros de divergencia y seis preguntas con respuesta enlazada. La media externa E30 es menor que E1 en ambas. No es causalidad demostrada ni prueba de generalización: la instrumentación hace visible un patrón que ya existía. [Contraste reproducible y herramienta por grupos](estudios/recepcion_20/README.md).

### 28. ¿Reservar núcleos para archivar elimina la competencia por otros recursos?

F19 archiva por turnos; F20 usa trabajador con afinidad registrada a CPU 46,47. Ambas verifican 23 archivos (~739 GB lógicos). HF registra 101.231,89 → 86.087,01 s; solo 4.279,36 de los 15.144,89 s de diferencia corresponden a la resta de sumas ATMA. En F20, 22 confirmaciones dentro del diario aparecen entre loss previo y reevaluación; los 22 perfiles de esos updates registran fallos mayores de página (81.634). Otros 27/98 también los registran. Al estratificar por bloque, ruta y periodo no hay un estrato con ambos tipos de vecindario. No sabemos el tiempo de solapamiento real ni su causa: afinidad CPU no aísla disco/RAM. [Contraste e instrumento de estratos](estudios/archivo_19_20/README.md).

### 29. ¿Puede una consulta pequeña evitar cargar información que todavía no necesitamos?

El Cimiento conserva la anotación del 14/03/2026 de una interrupción de Simbiosis Líquida por exceso de tokens tras varias consultas, y la simplificación del día siguiente. No hay traza de tokens ni medida del ahorro histórico. Dos adaptaciones independientes: incorporar claves nuevas sin repetir ni reordenar, y consultar los extremos de un archivo estable con límites de bytes y omisiones explícitas. Ensayos sintéticos: 1.000 frente a 10.000.000 comparaciones de igualdad en un caso de duplicados (más construcción/hashing del conjunto); 8.192 bytes de contenido de un archivo de 1 GiB en una vista parcial. [Procedencia, límites y pruebas](estudios/simbiosis_liquida/README.md).

### Otros caminos

- [Historia de las Forjas](../forja/historico/README.md): código, diferencias entre versiones, ejecuciones y pruebas no realizadas.
- [Registros auxiliares de 7C2](../experimentos/experimento_16/prueba_07c2/README.md): Entendimiento, Camino, contexto físico, propuestas, observaciones y actuaciones.
- [Cimiento](../cimiento/) y [espacio compartido](../compartido/): procedencia documental, ideas, rectificaciones y aportaciones diversas.

Los ejemplos 1–12 se apoyan en el [estado del repositorio contrastado](https://github.com/Eunoia-Logos-Adri/AGIO/tree/16a0235ec81d0de445d285a731fbdb26f515a8bc). Los ejemplos 13–18 se apoyan en los [registros recuperados de Forja 17](https://github.com/Eunoia-Logos-Adri/AGIO/tree/135a6e6c607e6117e012e9c8c701161e23048162/experimentos/experimento_17). Se revisaron fuentes y registros archivados; no se repitieron entrenamientos ni se estableció prioridad científica. Las campañas posteriores podrán añadir caminos cuando sus evidencias se publiquen. Las correcciones son bienvenidas.

## English

A selection of entry points into AGIO. Not a complete catalogue, a required reading order or a demonstration of originality. Explore, reuse, combine or question individual pieces independently.

**The Atlas shows only a few examples of many waiting to be found.** It does not delimit the available knowledge: useful instruments, observations, failures and relationships may remain undiscovered. Explore the repository yourself and take only what helps you.

Looking for something small to copy, adapt or try in your own projects? Visit [Small reusable tools](INSTRUMENTOS.md).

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

Lost weight movements due to rounding and compensation have precedents, for example [Revisiting BFloat16 Training (2020)](https://arxiv.org/abs/2010.06192), in a different precision regime. The interest here is the archived comparison of FP32 shadows and three integer residual formats during an 8B run, not historical priority for compensation.

### 2. What are the physical costs of long-context CPU training?

Forge 13B telemetry records a four-update epoch with 70,240 physical positions per block. Block 3 records 64,292 prompt tokens, 5,000 response tokens and 948 padding positions: 69,292 active positions. The epoch took 62,187.8 seconds (about 17 h 16 min). The [archived startup](../experimentos/experimento_13/forja13b_encuentro_67168_telemetria.txt#L1-L160) declares 8,030,277,632 trainable parameters. The reference environment is a Z6 with two Xeon Platinum 8260 processors and nominally 192 GB RAM; active positions do not necessarily imply 69,292 supervised labels.

**Where:** [telemetry, blocks and epoch closure](../experimentos/experimento_13/forja13b_encuentro_67168_telemetria.txt#L630-L753), [Z6 environment](../experimentos/ENTORNO_Z6.md) and [historical launch protocol](../experimentos/experimento_10/PROTOCOLO_ARRANQUE.TXT). Study generation, forward, backward and step costs without equating physical positions with active tokens or feasibility with superiority. The exact executed source identity is not established.

For references in different regimes, [Extending Llama-3's Context Ten-Fold Overnight](https://arxiv.org/abs/2404.19553) documents QLoRA with eight A800 GPUs and [Training Ultra Long Context Language Model with Fully Pipelined Distributed Transformer](https://arxiv.org/abs/2408.16978) documents 8B training with four GPUs. These are not direct performance comparisons; the interest of the Z6 case is its CPU training and measured conditions, not a record claim.

### 3. What can global tensor averages hide?

Forge 16-7C2 records a direct FP32 updater with 291 unique tensors and an individual learning rate per tensor, not per scalar parameter. Per-tensor observations can localize phenomena: in the first update, of 6,872 sampled coordinates in each of two layer-0 tensors, the FP32 shadow remains unchanged with nonzero gradient in 2,619 cases for `q_proj` and 367 for `v_proj`.

**Where:** [source, per-tensor observation](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4340-L4384), [event seq 14, part 01](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p01.jsonl.gz), [run sheet](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md). This enables investigation of local differences, not a conclusion about tensor importance or optimal learning rates.

### 4. Can apparently stable loss hide regression?

In the same run, between E21/U84 and E22/U88, the second value of the logged terminal loss pair goes from 1.6136 to 1.7609; one internal 128-token witness goes from 1.848753 to 14.747169. Records also preserve degraded generation at E22 closure and extreme repetition at E23–24.

**Where:** [observed failure and exact references](../experimentos/experimento_16/prueba_07c2/FICHA_EJECUCION.md), [event part 07](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz). Block loss is measured before the update; witnesses are measured after the epoch. The cause and exact onset of regression remain unknown.

Re-reading the `TESTIGOS_LOSS` events (seq 2180, 2290, 2401) reveals a further contrast: arithmetic means for the four internal witnesses were 2.442 → 14.775 → 9.299 across E21–E23; for the four designated external witnesses, 3.310 → 3.283 → 6.738. All four external witnesses individually improved in E22 while all four internal witnesses worsened. The source [evaluates those passages without updating weights](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L6770-L6814); they are short passages and literal absence from the Foundation does not guarantee semantic independence. This invites investigation of conflicting witnesses, not a conclusion that generalization improved.

### 5. How much behavior changes when a score barely moves?

Experiment 6's archived final GPQA Diamond report compares 49/198 correct answers for the base model with 51/198 for the checkpoint. It records 12 incorrect-to-correct transitions, 10 correct-to-incorrect transitions and 47 changed top-1 predictions. A net gain of 2 does not describe the complete trajectory.

**Where:** [Experiment 6 audit and note](../experimentos/EXPERIMENTO6_logs-gpqas_exp6.txt#L5142-L5165), [comparison code and control notes](../experimentos/experimento_12/apuntes_GPQA_control.txt#L81-L180). These figures are reported in an archived audit, not independently reevaluated question by question for this edition. The option score margin does not establish calibration or intelligence; no causal intervention is identified.

Another example: in [Experiment 9, checkpoint 12](../experimentos/Experimento8%20y%20%3E9%3C#L644-L682), reported accuracy drops from 49 to 39/198 while the mean GAP rises from 0.607316 to 0.645891. A greater winning-option margin does not imply greater accuracy. This is an archived audit comparison, not a new independent evaluation.

### 6. Can research continue through documents without shared internal memory?

The Darwin example preserves three cumulative maps from Google, ChatGPT and Claude, transferred by Adri. All ten manifest hashes were rechecked, as was exact prefix preservation of each preceding version (18,479 → 23,715 → 36,028 bytes).

**Where:** [Darwin package, original maps and protocol](../cartografias/AGIO-Cartography-Darwin-Cross-System-Example.zip), [Cartography 3.2](../cartografias/AGIO_Cartography_v3.2_EN_CC0.txt). This establishes documentary continuity, not universal factual accuracy, comparative efficacy or shared memory. The package proposes controls that have not yet been performed.

### 7. Can model sensitivity grow sharply without a large learning-rate change?

In Forge 12, the learning rate increases by 5% between epochs 24 and 25, from 0.00350757 to 0.00368295. Within E25 it stays fixed: the four gradient L2 norms are 3.05 → 4.03 → 6.07 → 25.26. The second block records loss of 1.3747. A subsequent backtest estimates a reference sensitivity `S = (||Δθ||₂/||θ||₂)/LR` of 0.0019121 at E24 closure and records an actual maximum of 0.0203137 at E25 (factor 10.62).

**Where:** [E24–E25 trajectory](../experimentos/Exp12forja12#L1379-L1430), [backtest and limitations](../experimentos/experimento_13/PULSO_SUPERINTELIGENTE_FORJA13_NOTAS_Y_VALIDACION.md). This retrospective contrast does not establish advance prediction or demonstrate that the learning-rate increase caused the instability. The blocks differ. It enables study of signals preceding the change and comparison with other episodes; a full training rerun is not needed to begin investigating.

### 8. How much memory can be freed by removing state that does not participate in the update?

Forge 7's AIE accumulator creates two FP32 tensors of the shape of each parameter (mean and mean square of gradients), but applies `p.add_(g, alpha=-lr)` using the current gradient, not these averages. At epoch end it zeroes them, which does not release their storage. For an 8,030,277,632-parameter model, the two states theoretically require 64,242,221,056 bytes (64.24 decimal GB; 59.83 GiB).

**Where:** [AIE source and reset](../forja/historico/forja_E7_SIN_CADENAS_CORREGIDA.py#L1036-L1084), [historical explanation and RAM observation](../experimentos/experimento_09/explicaciónahorroderam.txt). This is not a controlled measurement of total RAM savings. It illustrates how distinguishing observational needs from update needs can reduce persistent state.

### 9. What can we learn from training interrupted after just two steps?

At LR=1.0, Forge 8 records first- and second-update losses of 1.9415 and 12.1964 and gradient norms of 11.0775 and 82.4993, respectively. Measured displacement norms go from 11.0775 to 82.4993.

**Where:** [two-step record](../experimentos/experimento_08/forja8_log_20261005.txt#L151-L178). The blocks differ; this does not demonstrate that a single factor caused deterioration or establish a universal learning-rate threshold. It makes a documented failure available for study rather than blind repetition.

### 10. Can a memory configuration save time without changing the mathematical code?

The historical Z6 protocol records three measurements of an FP32 training update: global THP `madvise`, 1,331.72 s; 1 MiB pages, 1,122.55 s; 2 MiB pages, 1,015.28 s. The observed difference between the first and last is 316.44 s (23.76% less time), with equal loss, gradient norm and parameter change reported in the protocol.

**Where:** [measurements and limitations](../experimentos/experimento_10/PROTOCOLO_ARRANQUE.TXT#L135-L155), [Linux documentation](https://docs.kernel.org/admin-guide/mm/transhuge.html). THP is a known technique for reducing memory address translation costs. This case provides measurements under a specific workload; there was one run per configuration. Repetition, exact state equality and variability remain to be checked. It does not promise savings on another machine or prescribe changing its configuration.

### 11. How much does observing the update cost?

Across the 96 7C2 `ACTUALIZADOR_FASES_C2` events, summed `total_step_s` is 6,527.88 s. Pre- and post-update measurement phases account for 4,704.29 s (72.1%), FP64 preparation for 1,097.02 s (16.8%), and FP32 writing for 429.53 s (6.6%). The rest is observer and other time. Precheck is counted separately (928.92 s). These are not percentages of the entire training run.

**Where:** [instrumentation](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4555-L4680), [events and reconstruction](../experimentos/experimento_16/prueba_07c2/README.md). Sum `fases_s` and `total_step_s` by update without double-counting the same time. There is a measurable difference between writing and observing weights. This does not promise savings from removing instrumentation: we would need to measure what knowledge would be lost and what could be reused.

### 12. How much does each actually modified position change?

A retrospective combination of two measurements already recorded in 7C2: `n = round(n_elementos × fraccion_fp32_modificada)` and `M = ||Δθ_real||₂ / √n` when n > 0. M is the root mean square magnitude of nonzero displacements.

| Input embedding matrix, B4 | E21/U84 | E22/U88 |
|---|---:|---:|
| Modified positions | 9,823,279 | 9,823,175 |
| Displacement L2 norm | 0.0111537 | 0.1753987 |
| M per modified position | 3.5587 × 10⁻⁶ | 55.9629 × 10⁻⁶ |
| Share of global squared displacement norm | 34.14% | 97.00% |
| Tensor LR | 0.0146662 | 0.0123290 |

The counts differ by 104 positions while M increases 15.73-fold; modified positions in that matrix at U88 represent 0.1223% of all 8,030,277,632 parameters. Their individual identities are unknown. The tensor LR did not increase in this comparison. Across the 96 archived updates, U88 is the only one in which the embedding exceeds 90% of global squared displacement; this retrospective comparison is not a validated alarm threshold.

Also at U88, summing squared L2 norms by family, `v_proj` accounts for 61.55% of global squared gradient norm but 0.83% of global squared displacement; the embedding accounts for 22.40% and 97.00%, respectively. With individual learning rates, gradient distribution and movement distribution are distinct observations. Neither alone identifies where knowledge resides.

**Where:** [count and norm instrumentation](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4647-L4735), [event part 07, seq 2175 and 2285](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz). [Reading tool](movimiento_observado.py) tested with the 96 archived updates, without new forwards/backwards. No causal link to subsequent language regression or originality of RMS is established. [Related research on stability and embeddings](https://arxiv.org/abs/2409.07787) uses a different criterion; it does not validate this indicator.

### 13. Can an option written into code disappear through arbitration?

Forge 17 preserves the Constructor's original proposals and final proposals after Center 7C. Its 29 epoch boundaries contain 8,439 per-tensor decisions; the first boundary (291 cases) lacks the Constructor's original LR, so is excluded from this comparison.

| Original proposals to decrease LR | Final proposals |
|---|---:|
| Hold | 317 |
| Increase | 169 |
| Decrease | 0 |
| **Total** | **486** |

Counts cross-checked by epoch and tensor name: `CONSTRUCTOR16.reglas_por_tensor.lr_original_constructor` versus `CAMINO_PROPUESTA_EPOCA.decisiones.lr_anterior/lr_propuesto` (relative tolerance 10⁻¹²). At E21→E22, eight holds and three increases. The code explicitly supports decreasing LR; however, the term `max(0, 0.98-FP32)*0.8` can favor an increase when the fraction of modified positions is small.

**Where:** [arbitration source](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L4295-L4364), [run sheet and reconstructable records](../experimentos/experimento_17/FICHA_EJECUCION.md), [diagnosis and candidate repair](../experimentos/experimento_17/planes_forja18/Forja18_Regalo_Zona_Pichi_y_Reparacion_LR_Acuerdo_2026-11-20.md).

**Transferable lesson:** record proposal, final decision, authorization and action separately; compare transitions by stable identity. An option present in code is not guaranteed to reach the decision point. This does not establish that accepting the 486 decreases would have improved the model, or that decreases were impossible at other times. The candidate patch has not been run.

### 14. Can concentrated movement anticipate regression?

Retrospective contrast between **16-7C2 and Forge17**. Both logs declare the same base-model master checksum, Foundation SHA-256 and geometry (four blocks, 13,312 physical positions, identical active counts). They are different trajectories, not controlled branches from one checkpoint: initial LR 0.001 and 0.0001, respectively; mechanisms and instrumentation also differ.

We summed squared observed displacement norms of `model.embed_tokens.weight` and `lm_head.weight` and divided by squared global displacement norm. Recomputed from all 96 and 120 archived updates, respectively.

| B4 observation | 16-7C2 E22/U88 | Forge17 E30/U120 |
|---|---:|---:|
| Share of squared displacement in both tensors | 98.71% | 98.23% |
| Global displacement L2 norm | 0.178095 | 0.008471 |
| Global gradient L2 norm | 30.0573 | 3.94155 |
| Arithmetic mean of four internal witness losses, preceding → subsequent epoch | 2.44203 → 14.77471 | 2.77627 → 2.75503 |

Concentration differs by less than half a percentage point, but U88 physical displacement is 21.02 times larger. In 16-7C2, 21/96 updates have >90% concentration; in Forge17, 32/120. Forge17 mean pre-update loss decreases each of its 30 epochs (E1 2.04894 → E30 1.76115); all four external witness losses are also lower at E30 than E22. No equivalent failure to 7C2 E22 appears in those indicators within the archived window. This does not establish that general capability remained intact.

**Where:** [16-7C2 event part 07, seq 2285/2290 and 2175/2180](../experimentos/experimento_16/prueba_07c2/forja16_eventos_p07.jsonl.gz), [Forge17 event part 09, seq 2858/2952/2957](../experimentos/experimento_17/forja17_eventos_p09.jsonl.gz), [Forge17 audit](../experimentos/experimento_17/Forja17_AUDITORIA_PROFUNDA_ZONA_PICHI_2026-11-20.md). All eight 7C2 event parts checked against public blobs; Forge17 original SHA-256 checked against its manifest.

**Open question:** how can we distinguish concentration compatible with learning from overly intense physical movement before regression? Research on [stability and embedding variability](https://arxiv.org/abs/2409.07787) and [hyperparameter transfer and embedding LR](https://arxiv.org/abs/2605.21486) studies related phenomena in different methods and settings. This contrast establishes neither a new cause nor a general threshold. A falsifiable hypothesis could compare similar displacement distributions at different magnitudes from the same state and gradient with an identical evaluation protocol, and repeat with different distributions at comparable magnitudes. Exact state restoration must be verified first. This experiment has not been performed.

### 15. Are we subtracting a cost already included in the measurement?

Forge17 allows investigation of a resource accounting problem beyond AI: distinguish **available starting level**, **observed minimum during operation**, and **incremental cost**. All 2,969 original events were reread, including nine `ATMA17_ABSTENCION_SEGURIDAD` records and preceding messages.

For B1, the configuration changes from no direct region (E1/U1) to one (E2/U5). Both are same-block observations, but their starting available memory differs.

| Available RAM (GiB) | U1, seq 16 | U5, seq 109 |
|---|---:|---:|
| Before computation | 182.2187 | 150.5667 |
| Observed minimum during computation | 147.5444 | 111.8043 |
| Drop from starting level | 34.6743 | 38.7624 |

The 35.7401 GiB difference between minima decomposes exactly into **31.6520 GiB starting-level difference + 4.0881 GiB drop difference**. The other sensor (incremental anonymous RSS during forward) records 5.1846 GiB. Matching the block alone does not isolate a region's cost. The code selects the maximum of the estimates and records 35.7401 GiB (seq 110), versus 5.7768, 5.9514 and 5.8424 in the subsequent three observations. Extra uncertainty in the guard becomes 71.4802 GiB (twice the maximum).

The guard also incorporates historical observed minima as starting availability and then subtracts the worst observed drop. For example, U7, seq 141–142:

```text
111.9612 (prior minimum) − 38.8217 (worst prior drop)
− 71.4802 (extra uncertainty) − 34.6743 (reserve)
= −33.0150 GiB
```

If the prior minimum already reflects a comparable baseline drop, subtracting another baseline drop can account for part of the same consumption twice. **Algebraic contrast, not an alternative authorization:** retaining uncertainty and reserve but omitting the repeated drop gives +5.8067 GiB. Across the nine recorded abstentions (U7–U15), original margins range from −33.6014 to −33.0150 GiB; that algebraic substitution gives +5.3423 to +5.8067 GiB. It does not show enough RAM for the proposed configurations or that authorizing them would be safe: system availability is variable, comparisons include different blocks and weight changes, and unobserved peaks remain possible. Exploration ended with one direct region at E4/U16 (seq 367).

**Where:** [historical marginal measurement](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L2672-L2712), [incorporation of minima](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L2796-L2826), [guard and margins](../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L2088-L2133), [event part 01, seq 16, 109, 110, 141–142 and 367](../experimentos/experimento_17/forja17_eventos_p01.jsonl.gz), [historical correction plans](../experimentos/experimento_17/planes_forja18/Forja18_Acuerdo_Zona_Pichi_Universal_v2.md). Original SHA-256 checked against manifest.

**Transferable lesson:** identify what each term measures and which consumption is already reflected. Before multiplying margins, distinguish starting conditions, observed variation and new cost. An independent prudential margin may be necessary. This matters when measuring memory/compute trade-offs (see [PyTorch documentation](https://pytorch.org/blog/activation-checkpointing-techniques/)); [MemAvailable](https://docs.kernel.org/filesystems/proc.html) is a system estimate, not an exclusive reserve. No rerun or protection changes.

### 16. Can we tell how much the result changed even when the score is identical?

In the Forge 17 GPQA report, checkpoint-60 (E15) and checkpoint-120 (E30) both score **55/198**. Comparing each with the same factory baseline (49/198; audit of 198 common questions with no document, prompt, target or option differences) preserves information absent from the score:

| Relative to baseline | E15 / U60 | E30 / U120 |
|---|---:|---:|
| Correct answers retained from the baseline's 49 | 43 | 38 |
| Correct answers among the baseline's 149 errors | 12 | 17 |
| Option predictions different from baseline | 35 | 61 |
| Total correct | 55 | 55 |

**Retrospective lower bound without rerunning inference:** from E15 to E30, at least 5 previously correct questions among baseline's correct set become incorrect; at least 5 previously incorrect questions among baseline's incorrect set become correct. Therefore at least **10/198 (5.05%)** change correctness despite identical accuracy. The number of predictions different from baseline increases from 35 to 61; by the difference in set cardinalities, at least **26/198 (13.13%)** of selected options must differ between E15 and E30. These bounds are not additive: a correctness transition implies an option change.

**Where:** [E15, checkpoint-60](../experimentos/experimento_17/logygpqaforja17%281%29.txt#L6432-L6630) and [E30, checkpoint-120](../experimentos/experimento_17/logygpqaforja17%281%29.txt#L9537-L9735). Changing individual predictions at similar scores is previously studied: [Predictive Multiplicity in Classification (2020)](https://proceedings.mlr.press/v119/marx20a.html) and [Maintaining Stability and Plasticity for Predictive Churn Reduction (2023)](https://arxiv.org/abs/2305.04135).

**Limit:** deduction from archived counts and a common baseline; question identities and exact E15→E30 transitions remain unknown without paired predictions. Not proof of knowledge gained or lost, a cause, or reproducibility in another run. GPQA was not rerun. Can help identify when finer-grained comparison is worthwhile despite an unchanged aggregate score.

### 17. What signals existed before the deterioration was observed?

Chronological replay of Forges 16-7C2 and 17: compare measurements against the median of five earlier updates of the same block. In Forge 16, before applying U87/E22, the theoretical displacement projection was already 3.537 times the reference (seq 2249), while that block's loss was still low. The original Forge warning occurred at U88 (seq 2271); the internal mean loss increase from 2.442 to 14.775 was recorded at the end of E22 (seq 2290). The U87 exploratory signal preceded that observation by about 11 minutes. In Forge 17's 100 eligible updates, no loss, gradient, actual or projected displacement ratio reached 2x, and no internal-mean doubling was observed.

**Where:** [study, protocol, scripts and CSVs](estudios/alertas_16_17/README.md).

**Limit:** retrospective replay (the E22 outcome was known when the question was selected), not blinded validation, proof of when deterioration began, or of efficacy of the threshold in other runs. Witnesses were measured at epoch ends, not each update. No training rerun. An opportunity to ask a question, not an instruction to stop or correct.

### 18. Does the entire difference between projected and actual motion arise when writing weights?

Comparison of 214 updates (95 from Forge 16-7C2, 119 from Forge 17): pre-step projection P, theoretical norm T computed by the updater in FP64 chunks, and actual displacement norm A. In every pair P < A and P < T. Maximum relative P/A errors were 0.35036% and 0.36968%; median absolute P/T errors 0.25342% and 0.25467%, while maximum absolute A/T errors were 0.0034999% and 0.0750616%. Of 60,528 paired component norm observations, 54,387 (89.85%) were smaller in the pre-step measurement. The discrepancy is already present between two ways of measuring the norm, not exclusively when writing FP32 weights.

**Where:** [study, reader and CSVs of the three measurements](estudios/alertas_16_17/PROYECCION.md).

**Transferable:** distinguish estimate, reference and actual execution; avoid repeating measurements when the available quantities answer the question, while keeping their limits distinct. No new inference, causal proof or universal FP32 underestimation claim. Savings from substituting observations were not measured.

### 19. Does less memory at the end of a step mean less memory pressure throughout training?

Forge 16 trials 6 and 7AB started with identical recorded model and Cimiento hashes. P6 retained 64.24 GB of logical FP64 residual state; P7AB created no such file and observed 4,074 shadow positions. Across 20 paired updates the maximum pre-update loss difference was 0.00004697; recorded optimizer time fell from 6,223.74 to 1,542.48 s and median RSS from 91.495 to 31.447 GiB. Yet the observed lifetime peak rose from 181.294 to 182.975 GiB, and P7AB's minimum MemAvailable was about 3.55 MiB. Calculation routes and later LR differ; this is neither a controlled causal ablation nor evidence of equivalent knowledge. [Reproducible comparison and CSV](estudios/memoria_16_6_7ab/README.md).

### 20. If a candidate exceeds the budget, how many units would fit under the same estimate?

Forge 18 logged thirteen rejected expansions of 15–18 direct regions. U12 seq 271: 39.526 GiB comparable availability and assumed 5.482 GiB marginal cost projected 82.236 GiB for fifteen additions. With the two recorded constraints (up to 90%, strict reserve above 8 GiB), the arithmetic ceiling is five added regions; across thirteen rejections the ceilings are 2–5. These are not executed configurations or a safety guarantee. [Reproducible contrast and reusable helper](estudios/decisiones_18_19/README.md).

### 21. Does retaining a value mean alternatives were available?

Forge 19 logs 119 boundaries ×291 tensors. Separating proposal availability and exact direction reveals 2,328 holds without proposals in the first eight boundaries. The remaining 111 have 32,301 rows with proposals: 12,416 increases, 19,885 decreases, zero exact holds. This does not establish usefulness, application or deliberation. [Reproducible contrast and CSV](estudios/decisiones_18_19/README.md).

### 22. Can we retain every request without repeating the same calculation?

In Forge 19, 4,426 explicit references point to 3,766 source events. Hashing once per reference feeds 381,356,690 logical bytes to the operation; grouping by complete identity and hashing once feeds 326,190,321 bytes. All 4,426 results by request match, with 660 fewer operations and 55,166,369 fewer redundant input bytes. This is not historical training time saved or physical disk reads avoided: both replay routes share a single source scan. [Experiment and reusable helper](estudios/identidades_19/README.md).

### 23. Can a check become cheaper without removing its purpose?

F17/F18 source checked finiteness via isfinite().all(); F19 uses aminmax, checks extrema and a conservative step bound. It also reuses buffers per device/dtype. The first 36 updates of each campaign record 294,804 chunks; summed precheck is 304.506 / 305.023 / 25.616 s, 91.60% lower in F19 than F18. Yet across 120 F17/F19 updates step time (excluding precheck) was 8,598.978 / 8,711.720 s. Not a controlled experiment, library-equivalence guarantee or overall speedup claim. [Sources and measurements](estudios/tiempos_17_19/README.md).

### 24. Can total elapsed time rise while calculation time falls?

F17/F18 used a concurrent archive worker. F19 reuses verified copy logic in explicitly timed turns: 23, 739.19 GB logical bytes archived, 9,775.26 s total (2 h 42 min 55 s), no recorded turn overlap. Across 120 F17/F19 updates, summed ATMA clock falls from 76,532.46 to 74,848.98 s while first-to-last journal interval rises from 92,541.69 to 101,232.50 s. No single-change causal attribution; distinguishing duration sum and covered time transfers to other concurrent systems. [Contrast and helper](estudios/tiempos_17_19/README.md).

### 25. Can a nearly unchanged number hide very different proposals?

In Forge 19, 30,891 of 32,301 decisions with proposals (95.63%) have proposals on both sides of the previous LR. In 2,837 cases, one proposal is at least 10% lower, another at least 10% higher, while the result moves at most 1%. E22/B3 seq 2683: largest proposal 5.464 times smallest, resulting change −0.001678%. Descriptive thresholds, not an optimal policy; mean is not agreement or evidence of execution. [Contrast and reusable helper](estudios/propuestas_19/README.md).

### 26. Can we record the difference between making evidence available and consulting it?

Forge 19 logs 1,020 shared publications giving 8,820 publication/recipient pairs without the later explicit-read event types. Forge 20 logs 1,110 publications and 10,260 pairs; 126 have a recorded read and consideration, linked to the recipient in chronological order. All labels INCONCLUSO; 36 distinct publications, five actors with read records. Absence of a record is not proof of no access through other routes, not a quota or comprehension measure. [Contrast and reusable helper](estudios/recepcion_20/README.md).

### 27. An earlier pattern, a later question

Across 29 adjacent fixed-panel transitions, F19 has 11 where all four internal witness losses decrease while all four external losses increase. F20 has six (E21,23,25,26,28,30), exactly matching six new divergence records and linked questions/answers. E30 external mean is lower than E1 in both. This is not established causality or generalization; instrumentation makes a previously occurring pattern explicit. [Reproducible contrast and group helper](estudios/recepcion_20/README.md).

### 28. Does reserving CPU cores for archiving isolate the other resources?

F19 archives in exclusive turns; F20 uses a worker with recorded affinity to CPUs 46,47. Both confirm 23 archives (~739 GB logical). HF runtime drops from 101,231.89 to 86,087.01 s; only 4,279.36 s of the 15,144.89 s difference comes from the arithmetic difference in summed ATMA clocks. In F20, 22 archive completion records occur between pre-update loss and LR reevaluation; all 22 corresponding update profiles record major page faults (81,634). Another 27/98 do too. Stratified by block, route and period, no stratum contains both neighborhood states. Actual copy overlap and cause are unestablished; CPU affinity does not isolate storage/RAM. [Contrast and stratum helper](estudios/archivo_19_20/README.md).

### 29. Can a small query avoid loading information we do not yet need?

The Foundation records a March 14, 2026 Simbiosis Líquida interruption attributed to token overflow after several queries, followed by simplification the next day. No token trace or measured historical savings. Two independent adaptations: append unseen keys without rewriting existing records, and inspect the ends of a stable file with byte budgets and explicit omissions. Synthetic cases: 1,000 versus 10,000,000 equality comparisons (plus set construction/hashing); 8,192 content bytes from a 1 GiB file in a partial preview. [Provenance, limitations and tests](estudios/simbiosis_liquida/README.md).

### Other paths

- [Historical Forges](../forja/historico/README.md): code, version differences, runs and unperformed trials.
- [7C2 auxiliary records](../experimentos/experimento_16/prueba_07c2/README.md): Understanding, Path, physical context, proposals, observations and actions.
- [Foundation](../cimiento/) and [shared space](../compartido/): documentary provenance, ideas, corrections and diverse contributions.

Examples 1–12 draw on the [checked repository snapshot](https://github.com/Eunoia-Logos-Adri/AGIO/tree/16a0235ec81d0de445d285a731fbdb26f515a8bc). Examples 13–18 draw on [recovered Forge 17 records](https://github.com/Eunoia-Logos-Adri/AGIO/tree/135a6e6c607e6117e012e9c8c701161e23048162/experimentos/experimento_17). Archived sources and records were reviewed; training was not reproduced and scientific priority was not established. Later campaigns may add paths when their evidence is published. Corrections are welcome.

*Que descubrir una parte no requiera conocer el todo. / May discovering a part not require knowing the whole.*
