# ¿Qué se podía observar antes del deterioro? / What could be observed before the deterioration?

2027-01-01 · Adri y Ayo · CC0 1.0. Relectura retrospectiva / retrospective replay. No nuevo entrenamiento / no new training.

## Español

**Resultado:** Formulamos una comparación cronológica sencilla sobre las campañas de Forja 16-7C2 y Forja 17. El movimiento teórico de U87 ya se apartaba 3,54 veces de la mediana de movimientos reales de sus cinco bloques homólogos anteriores, **antes de aplicar U87**. La alarma histórica de la propia Forja se produjo en U88. El deterioro de testigos internos fue observado al final de E22. No sabemos cuándo empezó exactamente ni si habríamos podido evitarlo.

### Método y procedencia

- [Forja 16-7C2](../../../experimentos/experimento_16/prueba_07c2/README.md), 96 updates, 24 épocas, run `20261117T175813289717Z-78341011`; eventos reconstruidos SHA-256 `d8864f336653b30945a2f2fc705f30af11b3103be388f05654cd874f85713f45`.
- [Forja 17](../../../experimentos/experimento_17/README.md), 120 updates, 30 épocas, run `20261118T224653684925Z-70be8a0f`; eventos SHA-256 `bc8374b080350d701a46d4fde855e17d16d88385c8d19530559c32a8c550cfa1`. Ambos hashes contrastados con sus inventarios públicos. Son campañas con el mismo Cimiento y geometría de cuatro bloques y modelo base declarado, pero distintos LR y mecanismos; no pares controlados.

El [protocolo](protocolo.txt) se escribió antes de leer las filas crudas para esta relectura, pero **ya conocíamos el deterioro E22 de Forja 16**. Por tanto no es una validación prospectiva ni ciega de la elección de hipótesis. [replay_alertas.py](replay_alertas.py) recorrió eventos ordenados, calculó cocientes para loss pre-update, norma L2 del gradiente y desplazamiento real L2 respecto de la mediana de los cinco updates anteriores del mismo bloque. U1–U20 no tienen cinco antecedentes y no se evalúan para esos cocientes; se conservan. Umbral principal >=3 y sensibilidad >=2; concentración >=90% del desplazamiento cuadrático en embedding+lm_head como comparación separada. Solo después de guardar los resultados de updates se leyó el panel de cuatro testigos internos fijo y se identificó un episodio cuando su loss media era >=2 veces la anterior. Se revisó además la disponibilidad temporal de las señales.

Como extensión exploratoria, posterior a la primera comparación, [replay_pronostico.py](replay_pronostico.py) aplica exactamente las mismas referencias y umbrales al valor `norma_delta_teorica_este_gradiente` de `EUNOIA_LR_REEVALUACION_UPDATE`, antes de observar el desplazamiento del update en cuestión. No usa el panel para calcular los cocientes. El primer update no tiene este evento. La fuente calcula esa norma a partir del gradiente del propio bloque y el vector LR, sin un segundo backward ([código 16](../../../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L5929-L5957), [código 17](../../../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py#L6072-L6100)). Se comprobó que los 87 primeros resultados de updates y los 86 pronósticos correspondientes en un prefijo truncado de Forja 16 eran idénticos a los mismos resultados de la lectura completa: ninguna media necesita datos de un update posterior.

### Hallazgo

| Señal (cociente >=3 salvo concentración) | Forja 16, antes del panel E22 | Forja 16, después | Forja 17 |
|---|---:|---:|---:|
| Loss pre-update | 0 | 8 | 0 |
| Gradiente L2 registrado | 1 (U88) | 8 | 0 |
| Desplazamiento real L2 (solo post-update) | 2 (U87–88) | 8 | 0 |
| Proyección teórica pre-step (extensión) | 2 (U87–88) | 8 | 0 |

76 y 100 updates evaluables respectivamente (E6–24 y E6–30). En las 64 observaciones evaluables anteriores a E22 de F16 no hubo señal >=3 ni >=2 en esas cuatro magnitudes. Para F17, los máximos de los cocientes loss, gradiente, movimiento real y proyectado fueron 0,9896 / 0,9830 / 1,5027 / 1,4995, respectivamente. F17 no tuvo ningún episodio de duplicación de la media interna (29 comparaciones de épocas); F16 tuvo uno (23 comparaciones): E21 2,44203 a E22 14,77471, 6,05017x, seq 2180 y 2290. Los ocho avisos después del episodio no se atribuyen a anticipación.

| E22 | Norma teórica pre-step | Mediana de cinco desplazamientos homólogos previos | Cociente | Secuencia pre-step | Tiempo hasta el panel E22 |
|---|---:|---:|---:|---:|---:|
| U85 | 0,023839 | 0,013082 | 1,8223 | 2207 | 31m 54s |
| U86 | 0,024978 | 0,011833 | 2,1109 | 2228 | 21m 31s |
| U87 | 0,046570 | 0,013166 | 3,5372 | 2249 | 11m 21s |
| U88 | 0,178046 | 0,013081 | 13,6113 | 2270 | 1m 15s |

El registro `GUARDIA_PULSO_PRESTEP` histórico ya avisó en U88 seq 2271: R previsto 0,000143174, referencia 0,000015351, ratio 9,3268, acción `AVISAR_Y_CONTINUAR`. La referencia original era distinta: máximo entre último bloque homólogo y mediana de ocho registros recientes; condición R > max(3e-5, 4*ref) ([código](../../../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L5996-L6035)). Los otros dos avisos originales fueron posteriores, U89 y U90; no hubo ninguno en F17. El contraste con cinco homólogos anteriores permite reconstruir una duda anterior, aproximadamente 10m 06s antes del aviso histórico en el caso >=3. En sensibilidad >=2, U86 habría sido el primer aviso (proyección y movimiento real), sin otros casos anteriores a E22 ni en F17. Todos estos son umbrales exploratorios, no instrucciones de parada.

**Por qué no basta la concentración:** >=90% en embedding+head apareció desde U70 en F16 (21/96 updates en total) y en U89–U120 en F17 (32/120). La concentración por sí sola no distingue el episodio. El loss de U87 seguía en 1,63724 (0,975x su mediana) y U88 1,76091 (1,067x); el primer cociente loss >=3 llega en U89, después del panel. La proyección de desplazamiento, en cambio, fue registrada antes de aplicar el paso y su contraste no requiere volver a hacer un forward/backward ni reconstruir los pesos. La norma real post-update no puede prevenir el movimiento que ya ocurrió.

### Reproducción

Desde la raíz del repositorio, usando Python 3 y los archivos gzip publicados, sin conexiones ni bibliotecas externas después de descargarlos:

```bash
D=atlas/estudios/alertas_16_17
F16=experimentos/experimento_16/prueba_07c2
F17=experimentos/experimento_17
python3 "$D/replay_alertas.py" "$F16"/forja16_eventos_p*.jsonl.gz > /tmp/alertas16.csv
python3 "$D/replay_alertas.py" "$F17"/forja17_eventos_p*.jsonl.gz > /tmp/alertas17.csv
python3 "$D/replay_alertas.py" --panel "$F16"/forja16_eventos_p*.jsonl.gz > /tmp/panel16.csv
python3 "$D/replay_alertas.py" --panel "$F17"/forja17_eventos_p*.jsonl.gz > /tmp/panel17.csv
python3 "$D/replay_pronostico.py" "$F16"/forja16_eventos_p*.jsonl.gz > /tmp/pronostico16.csv
python3 "$D/replay_pronostico.py" "$F17"/forja17_eventos_p*.jsonl.gz > /tmp/pronostico17.csv
```

Salidas archivadas: [alertas 16](alertas16.csv), [alertas 17](alertas17.csv), [panel 16](panel16.csv), [panel 17](panel17.csv), [pronóstico 16](pronostico16.csv), [pronóstico 17](pronostico17.csv). Los scripts detectan secuencias desordenadas, mezcladas o incompletas internamente y paneles incompatibles. Los datos se leen secuencialmente; solo se conservan cinco entradas por bloque para cada medida. No medimos ahorro de tiempo del entrenamiento ni coste de integración.

### Lo que no sabemos

Un episodio, una campaña de comparación y un resultado conocido antes de elegir la pregunta no permiten estimar sensibilidad, especificidad ni descubrir un umbral universal. Los testigos se midieron al final de la época; puede que el perjuicio ya estuviera en marcha antes de cualquiera de estos avisos; no hay testigos por update. Diferencias de LR, estado y mecanismos pueden explicar las distintas trayectorias. No se probó ninguna intervención. No se propone detener automáticamente, reducir LR ni privilegiar una métrica. Es una posibilidad de preguntar, no una resolución. Para validarla, reservar campañas nuevas, fijar los cocientes y el resultado a observar antes de ejecutarlas, registrar todo aviso (incluidos los que no corresponden a deterioro posterior), y cuando exista estado exacto y sea pertinente, contrastar antes/después con testigos comparables sin confundir su coste con beneficio.

## English summary

**Result:** A chronological replay of 96 Forge 16 and 120 Forge 17 updates compared each recorded scalar against the median of its five previous same-block observations. Fixed primary threshold >=3 and sensitivity analysis >=2. The historical E22 deterioration was known at design time: this is retrospective and not a blinded or independent validation.

At Forge 16 E22/U87, the archived *pre-step projected* displacement (0.046570, seq 2249) was 3.5372 times the median (0.013166) of five earlier real homologous displacements. The actual displacement after U87 was 3.54175 times that reference. The recorded historical guard first alerted at U88 (seq 2271, ratio 9.3268 using a **different** historical reference, action WARN_AND_CONTINUE). The internal four-witness panel increased from 2.44203 at E21 to 14.77471 at E22 (seq 2290). U87's projection preceded that *observation* by 680.56 seconds, and the historical alert by about 605.69 seconds. At the additional >=2 sensitivity threshold the first projection alert was U86 (1290.67 seconds before the panel). Neither tells us when damage began.

Across 76 eligible F16 updates, 3x alerts in recorded pre-update loss / gradient / actual delta / projected delta numbered 8 / 9 / 10 / 10; none before E22, respectively 0 / 1 / 2 / 2 before its final panel, all 8 after the panel for each. Across 100 eligible F17 updates no 2x or 3x alerts for these measures occurred; no internal-panel doubling was observed in its 29 epoch transitions. Concentration >=90% in embedding+head appeared in 21/96 F16 and 32/120 F17 updates, so concentration alone does not distinguish the observed incident.

The projected displacement was already measured before the optimizer with existing per-component gradient norms and LR, no extra backward. The extension to the pre-step forecasts was exploratory, after the initial update replay, and used the same thresholds and reference windows. Both event files matched published original hashes. The CSVs and Python standard-library readers above allow rechecking the analysis. Prefix-only replay matched the first 87 update rows and 86 forecast rows of the complete F16 replay exactly.

**Limits:** this is not a forecast calibrated on independent campaigns or an intervention. No causal inference or automatic stopping criterion. Only one episode, with witness measurements at epoch boundaries, not at each update. The two runs differ in LR, trajectory and mechanisms. A prospective test on reserved new campaigns with fixed thresholds and comparable witnesses is needed before claiming usefulness as a predictor. No model was loaded or trained, no observations rerun, no physical configuration changed.

*Que una señal permita preguntar antes de que el desenlace nos enseñe qué mirar. / May a signal let us ask before the outcome teaches us what to watch.*
