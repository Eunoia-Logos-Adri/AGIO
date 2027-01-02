# Tres formas de medir un mismo movimiento / Three ways to measure one displacement

2027-01-02 · Adri y Ayo · CC0 1.0. Extensión del [estudio cronológico](README.md). Sin nuevos forwards, backwards ni entrenamiento.

## Español

**Pregunta:** ¿cuánto se aproxima el movimiento que se proyecta antes del paso al movimiento observado después, y en qué tramo de la medición aparece la diferencia?

En SGD directo con componentes disjuntos, si g_i es la norma L2 del gradiente de una componente y lr_i su tasa, la norma del paso ideal es sqrt(sum((lr_i * g_i)^2)). Una vez conocidas las 291 normas, calcular esa proyección no requiere recorrer otra vez los 8.000 millones de parámetros. No equivale a calcular pérdida futura ni a conocer cada coordenada que cambia.

Los registros de Forja 16-7C2 y Forja 17 conservan **tres** números relacionados pero distintos:

- P: `EUNOIA_LR_REEVALUACION_UPDATE.norma_delta_teorica_este_gradiente`, antes de escribir pesos; a partir de las normas del callback (en la fuente usa `g.norm(2).item()`).
- T: `UPDATE_APLICADO.globales.delta_theta_teorico_l2`, suma de cuadrados del gradiente y LR calculada en FP64 por fragmentos durante el actualizador; referencia más fina, no aritmética exacta.
- A: `UPDATE_APLICADO.globales.delta_theta_l2`, norma de los desplazamientos reales registrados tras escribir los pesos FP32.

Fuentes: [normas previas 16](../../../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L5138-L5185), [proyección 16](../../../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L5929-L5954), [medición por fragmentos y escritura 16](../../../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4610-L4701); [normas previas 17](../../../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L5281-L5328), [proyección 17](../../../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L6072-L6100), [actualizador 17](../../../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L4753-L4850).

Se releen los 96 y 120 updates de los archivos originales, verificados por SHA-256 contra los inventarios públicos como en el estudio cronológico. Emparejamiento por run, epoch, bloque y update; el evento P siempre antecede a A. U1 no tiene P y se excluye de la comparación, no se inventa. Las 214 parejas P/A coinciden con los CSV del estudio anterior. El lector comprueba que las 291 contribuciones del registro posterior reconstruyen T (tolerancia relativa 1e-10). Desde E2 (U5) el pronóstico por componente permite reconstruir P con los LR de las componentes registrados posteriormente: se verifica en 208 updates (60.528 observaciones de norma, no 60.528 parámetros distintos). No se repitió cálculo del gradiente.

| Observación | Forja 16 | Forja 17 |
|---|---:|---:|
| Parejas P/T/A | 95 | 119 |
| P menor que A | 95 | 119 |
| P menor que T | 95 | 119 |
| Mediana abs((P-A)/A) | 0,25449% | 0,27877% |
| Máximo abs((P-A)/A) | 0,35036% | 0,36968% |
| Mediana abs((P-T)/T) | 0,25342% | 0,25467% |
| Máximo abs((P-T)/T) | 0,34733% | 0,30219% |
| Mediana (A-T)/T | +0,0011264% | +0,0189926% |
| Máximo abs((A-T)/T) | 0,0034999% | 0,0750616% |
| Comparaciones de norma de componente completas | 26.772 | 33.756 |
| Normas previas menores / mayores que las registradas en el actualizador | 24.040 / 2.732 | 30.347 / 3.409 |

El error máximo P/A aparece en F16 U15 (seq 361/375) y F17 U18 (seq 431/444). En ambas campañas P es menor que A **en las 214 parejas**, y P es menor que T también en todas ellas. De las 60.528 normas de componentes emparejadas, 54.387 (89,85%) son menores en la medición previa. No son observaciones independientes.

**Lo que permite distinguir:** la diferencia entre P y A no nació exclusivamente al redondear las escrituras de pesos: ya está presente al pasar de P a T, antes de comparar T con A. Las reducciones de norma del callback y del actualizador son distintas en el código histórico. La asociación con esa diferencia de procedimiento merece una prueba controlada con el mismo gradiente; no se ha aislado una causa. Como la ejecución byte a byte del código histórico y su entorno no se verificaron, no atribuirlo a un fallo concreto de PyTorch ni asumir que toda reducción FP32 se sesga a la baja.

U87/E22 de F16, por ejemplo:

```text
P = 0,04657003173
T = 0,04662957468
A = 0,04662958386
P frente a A = -0,127713%
A frente a T = +0,000019694%
```

La norma proyectada estaba muy cerca de la norma real, pero no era equivalente a ella. Un único escalar tampoco permite saber qué coordenadas cambiaron, si el sentido fue el deseado o si los testigos posteriores mejoraron. Las observaciones de movimiento real siguen sirviendo para comprobar lo que las previsiones dejan fuera.

**Uso transferible:** separar la estimación previa de un coste, un cálculo de referencia y la ejecución observada; comparar los tres antes de atribuir toda discrepancia al mecanismo físico. Si las normas ya existen, la proyección escalar se puede consultar sin repetir un recorrido completo. Si se quisiera usar para sustituir mediciones reales, harían falta pruebas independientes, tolerancias apropiadas y costes medidos; el ahorro no se ha cuantificado. No es un criterio de parada ni de corrección automática.

### Reproducción

Usa [comparar_proyeccion.py](comparar_proyeccion.py) junto a [replay_alertas.py](replay_alertas.py). Desde la raíz:

```bash
D=atlas/estudios/alertas_16_17
python3 "$D/comparar_proyeccion.py" experimentos/experimento_16/prueba_07c2/forja16_eventos_p*.jsonl.gz > /tmp/proyeccion16.csv
python3 "$D/comparar_proyeccion.py" experimentos/experimento_17/forja17_eventos_p*.jsonl.gz > /tmp/proyeccion17.csv
```

[CSV 16 (95)](proyeccion16.csv) · [CSV 17 (119)](proyeccion17.csv). Los cocientes conservan su signo; para porcentajes multiplicar por 100. Solo biblioteca estándar.

## English summary

The direct-SGD ideal displacement norm from disjoint component gradients is sqrt(sum((lr_i * g_i)^2)). Given the 291 already measured gradient norms, this projection needs no additional traversal of the full weights. It is not a prediction of loss or individual coordinate changes.

We distinguish the **pre-step** projection P from the **chunk FP64 theoretical norm** T recorded by the updater and the **observed FP32 weight displacement norm** A. Original event files matched published SHA-256 inventories; 95 Forge 16 and 119 Forge 17 matched updates (first update lacks P), all matched to previous published CSVs. The reader also reconstructed T from recorded component contributions and, in 208 fully covered updates, P from pre-step component norms using the actual recorded LRs.

P < A and P < T for every one of the 214 paired updates. Median absolute P/A relative error was 0.25449% / 0.27877%, maximum 0.35036% / 0.36968% (F16/F17). Median absolute P/T relative error was 0.25342% / 0.25467%, while maximum absolute A/T relative error was 0.0034999% / 0.0750616%. Thus the discrepancy is already mostly present in the two different norm calculations, not exclusively in physical weight rounding. Of 60,528 matched component-norm observations, 54,387 (89.85%) were smaller in the pre-step measurement. No independence or causal claim. The callback and updater use different reductions in the historical source; no controlled replay on the same gradient and exact runtime, no universal claim about FP32 or PyTorch.

The scripts and CSVs allow rechecking without running the model. The observed closeness is specific to these runs and direct updates, not a guarantee or replacement for coordinate-level observations. The computational cost of a new pre-step gradient scan or of replacing a measurement was not separately measured. No intervention, automated correction or stopping rule.

*Que una estimación se contraste con lo que observa, y que dos mediciones distintas no se confundan con una sola. / May an estimate be checked against observation, and two distinct measurements not be mistaken for one.*
