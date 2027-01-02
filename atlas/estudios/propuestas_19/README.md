# Una media cercana al valor anterior puede ocultar propuestas muy distintas — CC0

## Español

La [Forja 19](../../../experimentos/experimento_19/) registra 119 fronteras, 291 tensores por frontera. La [fuente archivada](../../../forja/historico/forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py#L2278-L2310) concilia los LR positivos disponibles mediante media geométrica; preserva el valor si todas las propuestas son iguales, trata el redondeo próximo a un ULP y deja sin cambiar si no hay propuestas. No es una votación ni prueba causal. El [estudio anterior](../decisiones_18_19/README.md) separó ausencia de propuestas de igualdad exacta; aquí se mide la dispersión de propuestas disponibles, no solo el resultado.

Se recorrieron los 3.766 eventos fuente (SHA original comprobada). De 34.629 decisiones, hubo 2.328 sin propuestas y 32.301 con tres propuestas. La media geométrica calculada desde ellas reproduce los 32.301 resultados a tolerancia relativa 1e-14.

| Comparación descriptiva (exacta salvo umbrales declarados) | Casos |
|---|---:|
| Al menos una propuesta superior y otra inferior al LR previo | 30.891 / 32.301 (95,63%) |
| De esos casos, resultado sube | 12.040 |
| De esos casos, resultado baja | 18.851 |
| Dirección resultante opuesta a la dirección de la mayoría numérica de propuestas | 2.616 |
| Propuesta inferior al menos 10%, otra superior al menos 10%, y resultado a ≤1% del LR previo | 2.837 |

Los umbrales 10% y 1% son descriptores elegidos para explorar los registros, no criterios de seguridad, decisiones óptimas ni validación prospectiva.

**Ejemplo concreto, E22/B3, seq 2683, model.layers.15.input_layernorm.weight.** LR anterior 0,000667285865726. Propuestas: Pulso 0,001547877705987; Constructor 0,000283274102816; Zona Pichi 0,000677595324529. La mayor es 5,464 veces la menor. El LR resultante 0,000667274670517 cambia solo −0,001678%. Ver solo la cifra final puede transmitir estabilidad, incluso cuando los valores propuestos difieren mucho.

En E29/B3 seq 3572, q_proj de capa 29, la mayor propuesta es 7,581 veces la menor y el resultado cambia −0,8466%; dos propuestas superan el LR previo y una queda por debajo; la media resultante baja. No se afirma que la mayoría deba determinar la elección ni que alguna propuesta fuera mejor. Las propuestas son valores archivados, no votos humanos ni pruebas de deliberación, ejecución o aprendizaje.

**Trocito reusable:** [resumen_propuestas](resumen.py) devuelve media geométrica, mínimo, máximo, amplitud logarítmica y recuento de valores que suben, bajan o conservan la referencia. Para cantidades positivas con una escala de razón común, el mínimo/máximo y su dispersión ayudan a no confundir una cifra representativa con acuerdo. No usar con escalas aditivas arbitrarias, negativos, tasas no comparables o distintas unidades. Si no existen propuestas devuelve None; las entradas inválidas se señalan. No decide qué hacer. Una prueba sencilla: referencias 100 y propuestas 50/200 frente a 100/100 tienen la misma media geométrica, pero solo el primer caso contiene direcciones opuestas y dispersión.

## English

The archived [Forge 19 source](../../../forja/historico/forja19/Forja19_AGIO_EUNOIA_UNICA_v1_1.py#L2278-L2310) combines available positive learning-rate proposals with a geometric mean; it is not a vote or causal estimator. Across 119 boundaries ×291 tensors, 2,328 have no proposals and 32,301 have three each. All 32,301 reported means reproduce within relative tolerance 1e-14. 30,891 (95.63%) have proposals on both sides of their prior LR; 2,616 resulting directions oppose the numerical majority of proposed directions. In 2,837 cases, a low proposal is at least 10% below and a high proposal at least 10% above the prior LR while the result lies within 1% of it. The thresholds are exploratory descriptions, not an optimal decision policy.

Example E22/B3 seq 2683: prior LR 0.000667285865726; proposals 0.001547877705987, 0.000283274102816, 0.000677595324529. Max/min = 5.464. Result 0.000667274670517 differs from prior by only −0.001678%. E29/B3 seq 3572: max/min =7.581, resulting change −0.8466%. A near-stable summary is not the same thing as agreement. Neither proposing nor aggregating proves execution or usefulness.

The reusable helper reports geometric mean, min/max, logarithmic spread and directional counts together, for positive quantities on a common ratio scale. It returns None when no proposals exist and does not choose an action. E.g. 50/200 and 100/100 have the same geometric mean around 100; only the first has opposite proposals. Useful to avoid collapsing disagreement in rates and multiplicative estimates, without claiming novelty or that a geometric mean is always appropriate.

## Reproducción / Reproduction

```bash
python atlas/estudios/propuestas_19/test_resumen.py
python atlas/estudios/propuestas_19/analizar.py
```

[Counts and five extreme examples](resultado.json) · [119 boundary rows](por_frontera.csv) · [helper](resumen.py) · [tests](test_resumen.py). 500 finite positive synthetic cases cross-checked against the direct product root on small values, plus cancellation, no-proposal and invalid-input tests. Standard library only, no network, no historical code executed, no models loaded. CC0.
