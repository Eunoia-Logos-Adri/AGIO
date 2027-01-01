# AGIO / Eunoia — Regalo de la Zona Pichi y reparación del Elector LR

**20 de noviembre de 2026, tarde · Diagnóstico de Forja17 y contrato experimental para Forja18**  
**Estado:** hallazgos observacionales y parche *candidato*, **no** controlador Forja18 integrado ni validado en entrenamiento.  
**Conservación:** este documento no modifica ni sustituye el Boceto Maestro, el acuerdo del 19/11, el código original ni los registros de la Forja17.

## 1. El descubrimiento: posibilidad de BAJAR escrita, ejecución prácticamente unilateral

- En el código de Forja17, `Z6ActualizadorDirecto.establecer_vector_lr()` y `establecer_vector_lr_bloque()` aceptan cualquier LR finito y positivo. **No existe una barrera física que prohíba bajar LR** respecto del valor anterior.
- `Constructor16.seleccionar()` puede producir un `lr_original_constructor` inferior a `lr_anterior`. Sin embargo, `EunoiaCentro7C.elegir_lr()` reevalúa y, siempre que cuenta con gradientes suficientes, por lo común **sobrescribe la propuesta** con SUBIR o MANTENER.
- El score de SUBIR contiene `max(0, 0.98-FP32)*0.8`; si `FP32` ronda 0,018 (observado en ejemplos de la zona), esta contribución es ~0,77 incluso con volatilidad baja del gradiente. En E21, `score_bajar` consta como 0 para los tensores de muestra inspeccionados, frente a `score_subir` ~0,77. Esta fórmula ayuda a explicar el sesgo efectivo; no demuestra que toda subida fuera incorrecta.
- La vía alternativa `agio16p3_rectificar_con_evidencia()` requiere condiciones de riesgo homólogo, y no intervino para reducir LR en la ventana de Zona Pichi. Z6-Pichi operó como observador sin autoridad de actuación.

**Reconstrucción completa:** para las 29 fronteras con propuestas `CAMINO_PROPUESTA_EPOCA`, se compararon por nombre de tensor `lr_anterior` (Camino), `lr_original_constructor` (evento `CONSTRUCTOR16`), y `lr_propuesto` final (Camino):

| Direcciones originalmente BAJAR del Constructor | Transformadas a MANTENER | Transformadas a SUBIR | Conservadas como BAJAR |
|---:|---:|---:|---:|
| **486** | **317** | **169** | **0** |

Por ejemplo, en la frontera **E21→E22**, el Constructor propuso **11** bajadas; el Centro las cambió a **8 MANTENER y 3 SUBIR**. En **E29→E30** el Constructor propuso **52** bajadas y la elección final conservó **0**. Son datos de las propuestas registradas, no pruebas de que aceptar cada bajada hubiera mejorado el entrenamiento.

**Diagnóstico preciso:** el código permite matemáticamente bajar LR, pero el arbitraje Centro 7C/Constructor extinguió sistemáticamente esa alternativa en la campaña observada. Es un problema de política efectiva respecto de nuestro objetivo de exploración bidireccional, no una incapacidad del optimizador para reducir su paso.

## 2. Reparación mínima candidata P7C (aislar del regalo Pichi)

Se adjunta el diff `Forja18_P7C_BIDIRECCIONAL_CANDIDATO_2026-11-20.patch` sobre `Forja17_AGIO_EUNOIA_v1_2.py`. **No se ha aplicado sobre el archivo original.** La modificación propuesta impide que el Centro transforme automáticamente un descenso del Constructor en SUBIR/MANTENER **sin una hipótesis de inversión contrastada por sus reglas actuales**. En tal conflicto, registra `ABSTENERSE` y devuelve el LR inferior propuesto por el Constructor. No fuerza cuotas de BAJAR, no introduce LR global ni cambia el optimizador.

**Qué se ha probado:**

1. Extracción y ejecución aislada de `EunoiaCentro7C.elegir_lr()` de la versión original y candidata mediante AST, sin importar el entrenador completo. En un ejemplo controlado el original cambia un LR de 0,001 a SUBIR pese a propuesta del Constructor de 0,00092; el candidato conserva la bajada de 0,00092 y registra ABSTENERSE del Centro.
2. Si Constructor propone SUBIR, el comportamiento de Centro 7C permanece idéntico en ese caso de ensayo.
3. Si el Centro observa gradientes crecientes/volátiles y aconseja BAJAR, su propia bajada continúa funcionando en ensayo aislado.
4. Recuento retrospectivo reproducido del diario: 486 propuestas originales de descenso, 0 conservadas; 317 retenidas y 169 convertidas en subidas.
5. El diff aplica en copia con `patch --dry-run` y `patch`, y la copia modificada pasa `python -m py_compile`.

**Qué NO se ha probado:** que el parche mejore GPQA, que reduzca LR correctamente en un entrenamiento real, que los contratos del Constructor constituyan evidencia causal, ni que Forja18 sea ya ejecutable. Antes de usarse en una forja larga se requieren tests de integración, replay de autorizaciones, restauración y ensayos controlados cortos. Se trata de una **intervención candidata para experimentación**.

**Prueba de aceptación necesaria:** para una propuesta BAJAR de un tensor elegible debe observarse una secuencia completa *propuesta → arbitraje → autorización → vector físico aplicado → update confirmado → contraste*, con firma exacta de Camino. Si ninguna bajada resulta apropiada en una campaña, el sistema debe poder abstenerse; la prueba funcional no consiste en forzar un número positivo de bajadas en todas las épocas.

## 3. El regalo: conservar la definición del 19 de noviembre y hacerla observable

**Definición original, no modificada retrospectivamente:**

1. El GAP sigue descendiendo y sus descensos se frenan progresivamente.
2. La mejora media de loss entre **bloques homólogos de epochs consecutivas** es positiva y creciente.

La **Zona Pichi candidata E18–E22** se postuló a partir de estas dos señales **antes de revisar GPQA**. El GAP Z6 es el margen top1–top2 de logits en tokens de entrenamiento, no la probabilidad correcta frente a incorrecta en GPQA.

**Señal auxiliar descubierta después:** GAPmed es la mediana de los cuatro GAP medios de bloques. En esta ejecución toca mínimo en **E21**, una epoch antes del mínimo de GAP global en **E22**. En E22 todavía cae GAP pero GAPmed aumenta. E23 ya aumentan ambos. Esta anticipación observada no es una ley universal y sus diferencias son pequeñas.

| Epoch | GAP | ΔGAP | GAPmed | Mejora media homóloga |
|---:|---:|---:|---:|---:|
| E18 | 3,096698 | −0,004499 | 2,9978 | 0,006673 |
| E19 | 3,093396 | −0,003302 | 2,9956 | 0,006721 |
| E20 | 3,091339 | −0,002058 | 2,9946 | 0,006803 |
| **E21** | **3,090264** | **−0,001075** | **2,9945** | **0,006866** |
| **E22** | **3,090146** | **−0,000118** | **2,9953** | **0,006987** |
| E23 | 3,090774 | +0,000628 | 2,9968 | 0,007162 |

**Contraste GPQA posterior:** E21–E22 tienen conjuntamente el mínimo (41) de fallos Contundentes+Catastróficos y el máximo (27) de aciertos Contundentes+Dominantes; ese máximo de 27 también se observa aisladamente en E23. El cruce de aciertos Contundentes (8) y fallos Contundentes (7) solo ocurre en E21 y E22 en los 27 exámenes completos. Los umbrales de categorías dependen del checkpoint y los GPQA son 198 preguntas compartidas, por lo que el cruce es *descriptivo*, no significación estadística ni mecanismo demostrado. E15 mantiene más aciertos totales que E21.

## 4. Máquina de estados candidata, sin «épocas mágicas»

- **BUSCAR:** todavía no se cumplen conjuntamente frenada de GAP y recuperación de mejora homóloga. No inventar una referencia universal de LR o R.
- **ENTRADA CANDIDATA:** varias ΔGAP negativas de módulo decreciente, mejora homóloga positiva y creciente, GAPmed aún descendiendo; almacenar estado, LR por tensor, distribución de R y fracciones de `||Δθ||²`. No actuar por la primera observación aislada.
- **OBSERVAR/MANTENER DINÁMICA:** constatar aprendizaje externo y estabilidad de cuatro bloques. Permitir que el Elector proponga **SUBIR, MANTENER o BAJAR** LR por tensor; nunca exigir mantener constante un número de GAP o de pulso.
- **PREALERTA:** GAPmed se aplana de forma confirmada mientras GAP sigue cayendo, o la distribución de pulsos se desplaza de forma anómala. Solicitar contrastes; un aviso no implica reducir todos los LR.
- **ALERTA DE SALIDA:** GAPmed empieza a subir con GAP todavía negativo (patrón observado E22). Proponer *ensayo reversible* si se cumplen las guardas de contraste.
- **SALIDA CONFIRMADA:** GAP también se invierte de manera sostenida (patrón observado desde E23). No confundir salir del valle GAP con dejar de aprender, porque las pérdidas y algunos testigos continúan mejorando después.

**Sensores:** GAP, GAPmed, sus primeras diferencias, estabilidad por bloques, mejora media, testigos externos, Pulso-Pichi `R=||Δθ||₂/||θ||₂` por tensor, participación `||Δθ_tensor||²/||Δθ_total||²`, movimiento FP32, LR realmente aplicado y el historial de autorización Camino.

**Regla epistémica:** GPQA no manda directamente sobre los LR. Sirve como contraste externo reservado, igual que otros testigos. Ni el mínimo de GAP ni el de GAPmed son objetivos que haya que optimizar por sí mismos. La loss sigue siendo necesaria como fuente de gradiente en este algoritmo, pero **no debe monopolizar el criterio de calidad del aprendizaje**.

## 5. Ensayo Forja18 desde cero, como se ha pedido

- Empezar desde el modelo base, no reanudar E18, E21 ni ningún checkpoint Forja17.
- Primero integrar y probar bidireccionalidad del Elector, con casos de SUBIR/BAJAR/MANTENER, transacción y trazabilidad de Camino. Después añadir **solo observación** de Zona Pichi y comparar sus señales con la hipótesis.
- Ensayo A: entrenamiento base con política de LR corregida, Zona Pichi observacional. Ensayo B: desde la misma base y configuración comparable, permitir propuestas de control Zona Pichi con autorización y guardas; usar corpus, semillas, número de updates y presupuesto comparable.
- Testigos externos y GPQA reservados, preferiblemente otros conjuntos no vistos; margen fijo de clasificación o métricas continuas de confianza para contrastar la aparente inversión de Contundentes.
- Comparar calidad, retención, cambios de pulso, modificaciones de LR autorizadas y estabilidad de GAP; registrar también resultados negativos. **La supervivencia prolongada de una geometría Pichi no es éxito si perjudica otras capacidades.**

## 6. Regla de integridad y de autoría

El Constructor propone. Centro 7C observa, contrasta y, cuando tenga justificación, disiente. Elector/Verificador/Camino autorizan y documentan. El actualizador físico aplica. Nada que provenga del observador Pichi, de un GPQA o de este documento modifica por sí solo LR ni pesos.

**Conclusión del 20/11:** Forja17 revela una asimetría real en la selección de LR: **486 bajadas propuestas por Constructor fueron anuladas**, pese a que el optimizador permitía bajarlas. Además, identifica una Zona Pichi candidata con un contraste GPQA posterior favorable y límites explícitos. Podemos entregar a Eunoia ambas enseñanzas sin convertir la hipótesis en dogma y sin tocar nada de la Forja17 original.
