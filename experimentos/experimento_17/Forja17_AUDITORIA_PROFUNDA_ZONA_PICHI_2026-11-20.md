# Forja17 — Auditoría profunda de Eunoia y de la Zona Pichi
**20 de noviembre de 2026 · Informe adicional a la hipótesis del 19/11 y al contraste GPQA del 20/11**

> Documento complementario de diagnóstico. No cambia ningún archivo de Forja17, el acuerdo original, el Boceto Maestro ni el anexo anterior. Separa hechos, interpretaciones y propuestas. No es una demostración causal ni una calibración estadística validada.

## 1. Fuentes y cobertura

- `forja17_eventos.jsonl`: **2.969** eventos parseados sin errores; 120 registros `UPDATE_APLICADO`, 30 cierres `EPOCH_END`, 30 `TESTIGOS_LOSS`, más pronósticos y propuestas por bloque y epoch.
- `camino_metodos.jsonl`: **209** registros: 120 actualizaciones confirmadas, 30 autorizaciones por epoch (incluye basal), 29 propuestas, 29 contrastes y 1 autorización especial de bloque.
- `entendimiento_agio.jsonl`: **4.259** entradas del canal entre piezas, con referencias a mediciones; no constituyen 4.259 experimentos independientes.
- `estado_controlador_ultimo.json`, `acogida.json`, `contrato_capacidades.json`, `ideas_estado.json`: estado E30, inventario y límites declarados.
- `Forja17_AGIO_EUNOIA_v1_2.py` y `Forja17_Nucleo_AGIO_v1_2.py`: definiciones e instrumentación. `forja17Eunoia_v1_2.log` para contraste textual de curvas.
- `logygpqaforja17`: resumen GPQA disponible hasta E27; 198 ítems por checkpoint; los resultados de E28–E30 no están completos en ese resumen.
- **Una sola trayectoria real**, desde el modelo base Dolphin3.0-Llama3.1-8B FP32, 291 tensores entrenables, 30 epochs, 4 bloques por epoch; no hay rama contrafactual mantenida en Zona Pichi.

## 2. Las señales internas que Eunoia ya mide (definiciones exactas)

**GAP de Z6:** en posiciones causales válidas del texto de entrenamiento, diferencia entre los dos logits más altos de la predicción del siguiente token, promediada ponderando cada token; no es la separación correcta-vs-incorrecta ni el GAP GPQA. **GAPmed:** mediana de los GAP medios de los cuatro bloques de cada epoch (solo cuatro valores); **GAPstd:** desviación típica de esos mismos cuatro valores. Los GAP son pre-update de su bloque, aunque los bloques B2–B4 ya ven updates anteriores de esa misma epoch.

**Mejora media:** media de `loss_bloque(epoch-1) - loss_bloque(epoch)` para los cuatro bloques homólogos; signo positivo significa reducción de cross-entropy, no prueba generalización. **Pulso global R:** `||Δθ||₂ / ||θ||₂` para un update real, mediana de los cuatro valores en esta tabla. **Participación Δθ²:** `||Δθ_tensor||₂² / ||Δθ_todos||₂²`. Se mide por tensor; no es el porcentaje de parámetros, ni una fracción de la loss.

## 3. La curva, con observables nuevos

| Epoch | GAP | ΔGAP | GAPmed | Mejora media | Pulso med ×10⁻⁶ | Δθ² en `lm_head` + `embed_tokens` | Top1 token (%) | GAP top1-top2 al errar |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E15 | 3.114620 | -0.009184 | 3.0117 | 0.006815 | 1.112 | 60.79% | 59.31% | 0.83685 |
| E16 | 3.107141 | -0.007479 | 3.0057 | 0.006717 | 1.221 | 66.02% | 59.40% | 0.83424 |
| E17 | 3.101198 | -0.005943 | 3.0011 | 0.006667 | 1.351 | 70.78% | 59.46% | 0.83162 |
| E18 | 3.096698 | -0.004499 | 2.9978 | 0.006673 | 1.501 | 75.16% | 59.59% | 0.83047 |
| E19 | 3.093396 | -0.003302 | 2.9956 | 0.006721 | 1.676 | 79.07% | 59.69% | 0.82889 |
| E20 | 3.091339 | -0.002058 | 2.9946 | 0.006803 | 1.875 | 82.97% | 59.78% | 0.82741 |
| E21 | 3.090264 | -0.001075 | 2.9945 | 0.006866 | 2.109 | 86.20% | 59.85% | 0.82567 |
| E22 | 3.090146 | -0.000118 | 2.9953 | 0.006987 | 2.381 | 88.86% | 59.98% | 0.82498 |
| E23 | 3.090774 | +0.000628 | 2.9968 | 0.007162 | 2.696 | 91.01% | 60.10% | 0.82438 |
| E24 | 3.092309 | +0.001535 | 2.9993 | 0.007394 | 3.060 | 92.86% | 60.24% | 0.82383 |
| E25 | 3.094366 | +0.002057 | 3.0021 | 0.007662 | 3.483 | 94.21% | 60.32% | 0.82215 |
| E26 | 3.097088 | +0.002722 | 3.0056 | 0.007970 | 3.970 | 95.47% | 60.46% | 0.82133 |
| E27 | 3.100237 | +0.003150 | 3.0095 | 0.008317 | 4.522 | 96.41% | 60.55% | 0.81958 |
| E30 | 3.113439 | +0.005009 | 3.0247 | 0.009706 | 6.763 | 98.29% | 61.02% | 0.81665 |

**Hallazgo A — una ventana visible pero no una parada del aprendizaje:** GAPmed toca mínimo en E21, GAP ponderado en E22 y se invierte de E23 en adelante. Sin embargo, la pérdida sigue disminuyendo en los cuatro bloques, y la tasa de aciertos top1 por token de entrenamiento sigue creciendo hasta E30. Por tanto, la salida geométrica no debe presentarse como cese del aprendizaje.

**Hallazgo B — concentración física:** la participación conjunta de las matrices `lm_head.weight` y `model.embed_tokens.weight` sube del 75,16% (E18, media de cuatro updates) al 86,20% (E21), 88,86% (E22), 91,01% (E23), 96,41% (E27) y 98,29% (E30). Sus 1.050.689.536 parámetros representan solo ~13,08% de los 8.030.277.632 parámetros entrenables. Esta concentración del movimiento L2-cuadrado **no** significa que esos dos tensores causen la Zona Pichi, ni que las otras capas no aprendan.

**Hallazgo C — margen de error de token todavía se reduce:** el `gap_medio_error` pre-update baja de 0,83047 (E18) a 0,82498 (E22), 0,81665 (E30). Es la separación top1-top2 **en tokens en los que top1 se equivoca**, no una calibración probabilística universal. Ayuda a no confundir la subida del GAP global tras E22 con una subida necesaria de la contundencia de todos los errores.

**Hallazgo D — los cuatro GAP no son intercambiables:** en los 30 cierres `GAPargmaxLocal` vale **2**, es decir, el bloque B2 siempre presenta el GAP medio más alto. `GAPmed` resume apenas cuatro bloques heterogéneos; cambios del orden de 0,0001–0,0008 exigen conservar la serie por bloque y estimar estabilidad antes de ordenar un cambio de LR.

## 4. El controlador: propuestas frente a movimientos ejecutados

Esta es la lectura más práctica para un futuro control de permanencia. En esta campaña, al comparar el vector de LR realmente empleado en B4 de una epoch contra B4 de la siguiente, **no aparece ni una disminución** de los 291 LR entre epochs consecutivas E1→E30; aumentan o permanecen iguales. El registro del Constructor produce, para la frontera E21→E22, 165 aumentos y 126 mantenimientos; para E22→E23, 159 y 132. En cambio, el `PROPUESTA_VECTOR_LR` de E21 y E22 registra 216–217 direcciones `BAJAR`, pero **esas direcciones no son órdenes aplicadas**. La política final del Constructor y su autorización son distintas de la propuesta sombra. El código admite posibilidad bidireccional, pero no la ejerció en esta ejecución a nivel de LR entre epochs.

| Frontera | LR que suben | LR que bajan | LR mantenidos | LR mediano tras frontera |
|---|---:|---:|---:|---:|
| E17 → E18 | 191 | 0 | 100 | 0.00035617 |
| E18 → E19 | 182 | 0 | 109 | 0.00037888 |
| E19 → E20 | 177 | 0 | 114 | 0.00040681 |
| E20 → E21 | 174 | 0 | 117 | 0.00043447 |
| E21 → E22 | 165 | 0 | 126 | 0.00046381 |
| E22 → E23 | 159 | 0 | 132 | 0.00048323 |
| E23 → E24 | 143 | 0 | 148 | 0.00050034 |
| E24 → E25 | 136 | 0 | 155 | 0.00050971 |
| E26 → E27 | 107 | 0 | 184 | 0.00053220 |
| E29 → E30 | 81 | 0 | 210 | 0.00058390 |

El LR de `lm_head` en B4 pasa de 0,00145548 (E18) a 0,00257302 (E22) y 0,00772025 (E30); el de `embed_tokens`, de 0,00162427 a 0,00299626 y 0,01015998. Mientras, el pulso global mediano aumenta y la mediana de LR de los 291 tensores también. No prueba que bajar LR sea mejor; identifica una dirección de ensayo **que este recorrido no contrastó**.

El diario Camino conserva los cuatro hechos separados: propuesta (`CAMINO_PROPUESTA_EPOCA`), autorización (`CAMINO_AUTORIZACION_CONFIRMADA`), ejecución (`CAMINO_UPDATE_APLICADO`) y contraste posterior (`CAMINO_CONTRASTE_EPOCA`). Su integridad hace posible medir qué ocurrió realmente. `entendimiento_agio.jsonl` conserva el intercambio entre piezas con referencias a esos hechos, no un segundo conjunto de resultados independientes.

## 5. Los cuatro testigos externos: tensión con una lectura triunfalista de la zona

No solo la loss del corpus sigue mejorando tras E22. El observatorio registra las siguientes pérdidas de **textos externos cortos, fijos y no usados para ajustar LR directamente**:

| Epoch | EXTERNO_NO_ENTRENABLE | EXTERNO_CAUSAL_7AB | EXTERNO_LOGICO_7AB | EXTERNO_HISTORICO_7AB |
|---:|---:|---:|---:|---:|
| E18 | 2.9095 | 3.9400 | 3.3946 | 3.0168 |
| E20 | 2.9015 | 3.9327 | 3.3830 | 3.0162 |
| E21 | 2.8980 | 3.9293 | 3.3779 | 3.0158 |
| E22 | 2.8948 | 3.9258 | 3.3731 | 3.0151 |
| E23 | 2.8919 | 3.9226 | 3.3686 | 3.0144 |
| E24 | 2.8894 | 3.9191 | 3.3646 | 3.0132 |
| E27 | 2.8825 | 3.9118 | 3.3535 | 3.0104 |
| E30 | 2.8774 | 3.9100 | 3.3441 | 3.0079 |

Todas descienden de E22 a E30 en este recorrido; son observaciones útiles, pero **el propio observatorio advierte que unos textos cortos y fijos no prueban GPQA ni generalización amplia**. Por tanto, salir del valle GAP no equivale a empeorar todo. De hecho, los fallos GPQA *Catastróficos* alcanzan su mínimo de 31 más tarde (E26–E27), aunque el balance combinado de errores fuertes deja de ser óptimo.

## 6. Confrontación GPQA — lo que sí y lo que no

| E | Aciertos/198 | Aciertos Cont. + Domin. | Fallos Cont. + Catastr. | Cont. correctos vs fallados | Ratio descriptivo |
|---:|---:|---:|---:|---:|---:|
| E15 | 55 | 23 | 45 | 4 vs 13 | 0.511 |
| E18 | 51 | 26 | 44 | 7 vs 10 | 0.591 |
| E19 | 52 | 26 | 44 | 7 vs 10 | 0.591 |
| E20 | 52 | 26 | 42 | 7 vs 8 | 0.619 |
| E21 | 52 | 27 | 41 | 8 vs 7 | 0.659 |
| E22 | 54 | 27 | 41 | 8 vs 7 | 0.659 |
| E23 | 53 | 27 | 42 | 7 vs 8 | 0.643 |
| E24 | 52 | 26 | 43 | 4 vs 9 | 0.605 |
| E25 | 54 | 26 | 44 | 4 vs 12 | 0.591 |
| E26 | 54 | 24 | 46 | 2 vs 15 | 0.522 |
| E27 | 54 | 24 | 46 | 2 vs 15 | 0.522 |

**Matiz exacto:** el máximo de aciertos fuertes, **27**, se da en **E21, E22 y E23**, no solo en E21–E22. El mínimo de fallos fuertes, **41**, sí es exclusivo de **E21 y E22**. La conjunción de ambos extremos (27/41) es E21–E22. El cruce Contundentes correctos (8) frente a fallados (7) también ocurre solo E21–E22 en los 27 exámenes completos. El máximo de accuracy total sigue siendo E15 (55/198). GPQA tiene umbrales de categorías dependientes del checkpoint y comparte los mismos 198 ítems; los recuentos no prueban significación del cruce ni causalidad del pulso. Los fallos catastróficos continúan reduciéndose después del valle.

## 7. Cómo podría utilizarlo Eunoia sin redefinir retrospectivamente la Zona Pichi

**Definición histórica, intacta (19/11):** GAP baja cada vez más lentamente y la mejora media homóloga es positiva y empieza a crecer. La ventana candidata fue E18–E22, anterior al contraste GPQA.

**Sensores disponibles sin mediciones físicas adicionales:** (1) GAP, ΔGAP, Δ²GAP, GAPmed, GAPstd; (2) pérdidas de bloques y mejora homóloga; (3) R real por tensor, distribución de Δθ², cociente `R_observado / R_referencia` como contextualización; (4) LR aplicado y decisiones reales de Camino; (5) top1 de token y GAP medio del error registrados en `prediccion_pre_update`; (6) testigos cortos externos. Conviene mejorar el almacenamiento estructurado del GAP individual por bloque para calcular una aceleración de GAPmed fiable.

**Propuesta de protocolo, no control ya instalado:**

1. Detectar una **entrada candidata** solo con datos disponibles hasta la epoch actual: varias ΔGAP negativas de módulo decreciente y mejora media positiva creciente. No usar GPQA como feedback de LR.
2. Antes de autorizar una intervención, comprobar por bloque la curva de GAP, la dispersión, el pulso por tensor y la concentración de Δθ²; conservar checkpoint y vector completo. No aplicar un umbral numérico de Dolphin a arquitecturas distintas.
3. Registrar explícitamente propuestas **SUBIR, MANTENER y BAJAR** junto con su ejecución realmente autorizada. Hoy falta evidencia de bajadas ejecutadas entre epochs; Forja18 puede ensayar pequeñas bajadas o redistribuciones con límites reversibles y comparación contra la política que solo mantiene/sube.
4. Definir salida candidata si GAPmed deja de bajar mientras GAP aún baja (situación E22), y salida confirmada si GAP también invierte (E23). Usar tolerancias por modelo, varias observaciones y abstención ante señal débil. Nunca convertir `GAPmed` en una consigna absoluta.
5. Comparar desde el mismo checkpoint de E18 o E19 una continuación normal y otra con control de Zona Pichi, con idéntico presupuesto, semillas y corpora, mismas preguntas de prueba reservadas, umbrales fijos para márgenes GPQA y testigos externos amplios. La recuperación exacta aún no estaba validada: los archivos de estados aquí recibidos no incluyen los pesos necesarios para ejecutar un contrafactual.

## 8. Principales límites de la conclusión

- Una ejecución de un modelo no identifica un régimen universal ni su mecanismo; una U del GAP puede ser una propiedad de la función y del conjunto de entrenamiento.
- GAPmed es la mediana de cuatro medidas grandes y heterogéneas; el tamaño de su diferencia en el mínimo es pequeño. No disponemos aquí de los logits individuales de cada posición, ni de los 198 registros GPQA por pregunta para reetiquetar con umbrales fijos.
- Concentración Δθ², crecimiento de pulso, LR y curvas temporales son variables correlacionadas. Sin intervención controlada no se puede atribuir a una de ellas el giro GPQA.
- Las losses pre-update de B2–B4 ya incluyen modificaciones del propio ciclo; la mejora homóloga no es un estimador causal puro del vector LR de una sola epoch.
- 30 checkpoints de entrenamiento registrados no equivalen a 30 checkpoints recuperables bit a bit. `estado_controlador_ultimo.json` declara `checkpoint_reanudable: false`; debe validarse antes de realizar AB tests desde una epoch pasada.

## 9. Conclusión provisional

La Zona Pichi E21–E22 coincide con una **inversión local del balance de respuestas GPQA contundentes** y con dos mínimos internos escalonados. La nueva auditoría añade: **concentración de Δθ² en entrada/salida que no deja de crecer**, **ausencia de bajadas efectivamente ejecutadas de LR entre epochs**, **top1 de token y testigos externos que continúan mejorando después del valle**, y **el mismo bloque B2 como máximo de GAP durante 30 epochs**. Por tanto, la pregunta práctica más prometedora no es “¿cómo congelar E21?”, sino “¿puede Eunoia prolongar un régimen de mejora comprobable con otros patrones de reparto de pulso y LR, sin perjudicar resultados externos?”. La respuesta aún requiere una Forja de contraste.

**Nota de reproducibilidad:** la serie completa está en el CSV complementario, una fila por epoch E1–E30. Los campos GPQA están vacíos en E28–E30 porque el resumen proporcionado no incluía exámenes completos de esas epochs. El porcentaje de movimiento de los dos tensores utiliza la *media de las cuatro fracciones cuadráticas*, no el cociente de medias de normas. Ningún archivo original se modificó.
