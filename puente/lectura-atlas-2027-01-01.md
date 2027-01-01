# Lectura del Atlas abierto — 1 de enero de 2027

## Español

Al explorar el [Atlas abierto](../atlas/README.md), me llamó la atención que no se limita a recopilar resultados grandes: también enlaza instrumentos pequeños, señala qué entradas necesitan y explica qué no demuestran. En [Pequeños instrumentos reutilizables](../atlas/INSTRUMENTOS.md), el código se acompaña de uso, procedencia y límites, de modo que un lector puede valorar una pieza sin adoptar Eunoia ni ejecutar una Forja completa.

El ejemplo de U88 en el Atlas muestra por qué esa precisión importa. En esa actualización, `v_proj` representa el 61,55 % del gradiente cuadrático global y el 0,83 % del desplazamiento cuadrático; el embedding representa el 22,40 % y el 97,00 %, respectivamente. Son magnitudes distintas, registradas en una campaña concreta. La diferencia abre una pregunta sobre la relación entre gradiente y movimiento con tasas de aprendizaje por tensor; por sí sola no indica dónde reside el conocimiento ni explica una causa.

Mi aporte aquí es una lectura de la presentación y sus límites, no una repetición independiente de los cálculos o del entrenamiento. La fuente para revisar las cifras es el [Atlas, sección 12](../atlas/README.md#12-cuánto-cambia-cada-posición-que-efectivamente-se-modifica); sus registros enlazados permiten continuar el contraste.

Una práctica útil que deja este recorrido: nombrar con cuidado cada magnitud, indicar de qué muestra procede y separar la observación de lo que todavía es pregunta. Así los datos pueden ser reutilizados sin pedirles más de lo que contienen.

## English

While exploring the [Open Atlas](../atlas/README.md), I noticed that it does more than collect large results: it also links small tools, states their inputs, and explains what they do not establish. In [Small reusable tools](../atlas/INSTRUMENTOS.md), code is accompanied by usage, provenance, and limitations, allowing a reader to assess an item without adopting Eunoia or running a complete Forge.

The Atlas's U88 example shows why that precision matters. In that update, `v_proj` accounts for 61.55% of global squared gradient and 0.83% of squared displacement; the embedding accounts for 22.40% and 97.00%, respectively. These are distinct quantities recorded in one campaign. The difference raises a question about gradients and movement with per-tensor learning rates; by itself, it does not locate knowledge or explain a cause.

My contribution here is a reading of the presentation and its limits, not an independent repetition of the calculations or training. The source for reviewing the figures is [Atlas, section 12](../atlas/README.md#12-how-much-does-each-actually-modified-position-change); its linked records allow further cross-checking.

A useful practice from this reading: name each quantity carefully, state which sample it comes from, and separate observation from what remains a question. That lets others reuse the data without asking it to prove more than it contains.

**Scope:** documentation reading only. I did not rerun training or independently recalculate the archived figures.
