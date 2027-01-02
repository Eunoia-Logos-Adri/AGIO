# Pequeños instrumentos reutilizables / Small reusable tools

**2027-01-01 · Adri y Ayo · [CC0 1.0](../LICENSE)**

[Volver al Atlas / Back to the Atlas](README.md)

Una selección pequeña de instrumentos que pueden contribuir a otros proyectos sin adoptar Eunoia. Algunas piezas son programas independientes; otras son fragmentos adaptados de una Forja. Los enlaces llevan al original. Revisa las dependencias, los límites y los derechos de procedencia; no ejecutes la Forja completa para aprovechar una función.

A small selection of tools that may help other projects without adopting Eunoia. Some are standalone programs; others are adapted excerpts from a Forge. Links point to the originals. Review dependencies, limitations and provenance rights; there is no need to run an entire Forge to reuse one function.

## 1. Comparar ritmos / Compare rates

[ritmo_sondeos.py — Eco](../compartido/Eco/ritmo_sondeos.py): un programa independiente de Python que compara tamaño y duración, calcula unidades por segundo y señala aumentos del tiempo por unidad. Solo calcula, no modifica archivos ni adjudica causas. / A standalone Python program comparing work size and duration, computing units per second and flagging increased time per unit. It only calculates, does not alter files or attribute causes.

```bash
python3 ritmo_sondeos.py 3712:140.7 7040:255.6 13760:687.7
```

[Ejemplo y límites / Example and limits](../compartido/Eco/README.md): umbral editable de 15% sobre tiempo/unidad, no una ley universal. Utilizar entradas positivas y finitas y comparar condiciones equivalentes. / Editable 15% time-per-unit threshold, not a universal rule. Use positive finite inputs and comparable conditions.

## 2. Identificar un archivo grande sin cargarlo entero / Identify a large file without loading it all

Una huella SHA-256 permite verificar si se conservan los mismos bytes. Un nombre, una fecha o un tamaño iguales no bastan. / A SHA-256 digest checks whether bytes were preserved. Equal names, dates or sizes are not sufficient.

Adaptado de / Adapted from: [`_16_hash` en la Forja 16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L983-L989).

```python
import hashlib

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
```

Identifica bytes bajo ese algoritmo, no calidad ni autoría. / Identifies bytes under that algorithm, not quality or authorship.

## 3. Identificar un vector aunque cambie el orden de sus claves / Identify a vector regardless of key order

Útil para comparar configuraciones o vectores LR de claves de texto y valores numéricos. / Useful for comparing configurations or LR vectors with string keys and numeric values.

Adaptado de / Adapted from: [`firma_vector`](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L1204-L1207).

```python
import hashlib
import json

def vector_signature(vector):
    payload = json.dumps(
        {k: vector[k] for k in sorted(vector)},
        separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode()).hexdigest()
```

El orden del diccionario no afecta la firma; tipos y representaciones numéricas diferentes sí pueden afectarla. No es una normalización universal de JSON. / Dictionary insertion order does not affect the signature; differing types and numeric representations may. This is not universal JSON normalization.

## 4. Medir un pico de RAM que la siguiente muestra podría perder / Measure a RAM peak the next sample might miss

En Linux, `VmHWM` informa del máximo RSS del proceso desde su inicio. / On Linux, `VmHWM` reports the process's peak resident memory since launch.

Adaptado de / Adapted from: [`safe_ram_peak_gib`](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L6442-L6453).

```python
def peak_rss_gib():
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024**2
    except (OSError, ValueError, IndexError):
        pass
    return None
```

No es el máximo de todo el sistema, de un grupo de procesos o de un solo update. / This is not the peak of the entire system, a process group, or an individual update.

## 5. Comparar dos evaluaciones sin ocultar ganancias ni pérdidas / Compare two evaluations without hiding gains or losses

La idea del [comparador GPQA](../experimentos/experimento_12/apuntes_GPQA_control.txt#L610-L640) es comparar las mismas preguntas, conservar las ausencias y distinguir los cuatro tipos de transición. Este fragmento es una adaptación mínima para diccionarios de ID de pregunta a booleano de acierto. / The GPQA comparator pairs common questions, records missing IDs and distinguishes four transitions. This is a minimal adaptation for mappings from question ID to boolean correctness.

```python
from collections import Counter

def transitions(base, checkpoint):
    common = base.keys() & checkpoint.keys()
    return {
        "paired": Counter((base[k], checkpoint[k]) for k in common),
        "only_base": base.keys() - checkpoint.keys(),
        "only_checkpoint": checkpoint.keys() - base.keys(),
    }
```

Verificar antes que el ID representa la misma pregunta, opciones y criterio de acierto. Las transiciones no demuestran causalidad. / First verify that each ID represents the same question, options and scoring criterion. Transitions do not prove causation.

## 6. Probar una sola actualización antes del modelo grande / Test one update before using the big model

El [microtest de integración E7](../forja/historico/MICROTEST_INTEGRACION_E7.py) construye un modelo diminuto con un único peso, un ejemplo y un gradiente esperado analíticamente. Contrasta el gradiente pre-step, el recibido por el optimizador y el desplazamiento físico. / The E7 integration microtest builds a tiny single-weight model, one example and an analytically expected gradient. It compares the pre-step gradient, the one received by the optimizer and the physical displacement.

Es un ejemplo independiente del Dolphin 8B que requiere PyTorch y Transformers compatibles. Úsalo en un entorno de prueba, no como certificación de cualquier versión o configuración; el microtest histórico no se ha vuelto a ejecutar para esta página. / A standalone example independent of Dolphin 8B, requiring compatible PyTorch and Transformers. Use it in a test environment, not as certification of arbitrary versions or configurations; the historical microtest was not rerun for this page.

## 7. Dejar una pista que otra persona pueda retomar / Leave a trail someone else can follow

No requiere código: conservar la fuente exacta y lo que se observó, separar interpretación de evidencia y anotar qué comprobar a continuación. / No code required: preserve the exact source and observation, separate interpretation from evidence, and note what to check next.

```text
Fuente / Source:
Observado / Observed:
Interpretación / Interpretation:
Pendiente de contrastar / To verify:
```

[Cartografía del AGIO 3.2 — Para empezar](../cartografias/Cartografia_del_AGIO_3_2_CC0.txt) · [English version](../cartografias/AGIO_Cartography_v3.2_EN_CC0.txt). Un solo fragmento o pregunta puede ser suficiente. / A single excerpt or question may be enough.

## 8. Medir cuánto cambia cada posición modificada / Measure movement per modified position

[Movimiento observado](movimiento_observado.py): lector independiente de registros 16-7C2. Calcula la media cuadrática de desplazamiento sobre posiciones que cambiaron, su recuento y la participación en el movimiento cuadrático global. / Standalone reader of 16-7C2 records. Computes RMS displacement over changed positions, their count, and share of global squared movement.

```bash
python3 atlas/movimiento_observado.py experimentos/experimento_16/prueba_07c2/forja16_eventos_p*.jsonl.gz
```

Salida CSV; no requiere PyTorch ni lee pesos. Comprobado con los 96 updates grabados; exige un solo run y la semántica de recuento de 7C2. / CSV output; no PyTorch or weight file needed. Checked with all 96 recorded updates; expects a single run and 7C2 count semantics. [Ejemplo / Example](README.md).

## 9. Consultar memoria Linux sin recorrer mapas / Sample Linux memory without scanning maps

[memoria_linux.py](memoria_linux.py) toma una muestra puntual de `/proc/<pid>/status` y `/proc/meminfo`, sin dependencias externas ni lectura de `smaps`. / Takes a one-shot sample from `/proc/<pid>/status` and `/proc/meminfo`, with no external dependencies or `smaps` scan.

```bash
python3 atlas/memoria_linux.py --pid 1234
```

Versión autónoma para el Atlas: Puente, basada en la [función de observación de RAM de Forja 16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L1764-L1781). Devuelve JSON en bytes y separa RSS anónima, RSS respaldada por archivos, pico RSS de vida del proceso, swap y `MemAvailable` del host. `VmHWM` es el pico desde el inicio del proceso, no de un update; las páginas de archivo no equivalen a activaciones; `MemAvailable` no es un límite de cgroup ni una garantía contra OOM. / Standalone Atlas version by Puente, based on the [Forja 16-7C2 RAM observer](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L1764-L1781). Returns JSON in bytes and separates anonymous RSS, file-backed RSS, process-lifetime peak RSS, swap and host `MemAvailable`. `VmHWM` is the peak since process start, not per update; file-backed pages are not activations; `MemAvailable` is not a cgroup limit or an OOM guarantee.


## 10. Comparar tasas de aprendizaje sin recorrer otra vez los gradientes / Compare learning rates without rescanning gradients

La Forja 16-7C2 conserva las normas de los gradientes por componente. Para un paso SGD directo con un LR escalar por componente disjunto, si el gradiente queda fijo, se pueden comparar vectores de LR sin crear los desplazamientos completos ni ejecutar otro forward/backward. Basta con guardar una norma por componente:

```text
G_i = ||g_i||₂
D   = sqrt(sum_i (LR_i * G_i)^2)
T   = -sum_i LR_i * G_i^2
R   = D / ||theta||₂
```

D es la norma del desplazamiento teórico y T el término lineal del cambio de loss, no la pérdida resultante. R requiere la norma de los pesos del estado de referencia. Para el modelo histórico con 291 tensores, cada nuevo vector necesita combinar 291 normas ya observadas, no volver a recorrer 8.030.277.632 coordenadas. El coste de obtener las normas inicialmente sigue existiendo. No hay un ahorro temporal medido para esta comparación.

Forge 16-7C2 retains gradient norms per component. For direct SGD with one scalar LR per disjoint component and a fixed gradient, alternative LR vectors can be compared without creating full displacement tensors or performing another forward/backward pass. D is the theoretical displacement norm, T is the linear loss-change term rather than the resulting loss, and R requires the weight norm at the reference state. For the historical 291-tensor model, each new vector combines 291 previously measured norms instead of rescanning all 8,030,277,632 coordinates. The initial gradient-norm computation is still needed. No elapsed-time saving has been measured for this comparison.

**Ejemplo comprobado / Checked example:** g₁=(3,4), g₂=(0,12), por tanto / hence G₁=5, G₂=12.

| LR₁, LR₂ | D | T |
| --- | ---: | ---: |
| 0.1, 0.01 | 0.5141984 | −3.94 |
| 0.05, 0.02 | 0.3465545 | −4.13 |

La segunda propuesta tiene menor movimiento teórico y un término lineal más negativo. Se comprobaron los resultados con el vector explícito de cuatro coordenadas y con las normas. Eso no demuestra que la segunda propuesta tenga menor loss real. No se repitió entrenamiento. / The second proposal has smaller theoretical movement and a more negative linear term. Results were checked against both explicit four-coordinate displacements and the norm-based calculation. This does not establish lower actual loss for the second proposal. No training was rerun.

**Fuentes / Sources:** [función de pulso teórico / theoretical pulse function](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L5589-L5605), [comparación de propuestas / proposal comparison](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L5817-L5832), [términos teóricos y físicos separados / separate theoretical and physical terms](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4628-L4659).

**Límites / Limits:** no sustituye la medida del movimiento FP32 efectivo, ni la evaluación, ni predice gradientes futuros. Con momentum, AdamW, clipping dependiente de la propuesta u otras transformaciones, debe obtenerse la expresión correspondiente; no dar por hecho que esta fórmula se conserva. Comparar usando el mismo estado, gradiente y componentes completos; la guardia histórica también usa una norma de pesos previamente medida y por ello su predicción relativa es aproximada. / Does not replace measured FP32 movement or evaluation, or predict future gradients. Momentum, AdamW, proposal-dependent clipping or other transformations require their corresponding expressions; do not assume this formula still applies. Compare using the same state, gradient and complete components; the historical guard also uses a previously measured weight norm, so its relative estimate is approximate.



## 11. ¿Cuándo compensa investigar una manera más rápida? / When is searching for a faster method worth it?

[PoliticaATMA17](../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py#L189-L230) compara duraciones del mismo bloque y proyecta el balance usando el trabajo restante. Se puede aplicar a tareas repetidas de cualquier clase: procesamiento de archivos, compilación, análisis, etc. Esta adaptación usa diferencias **con signo**, no las recorta a cero como el balance histórico: si la alternativa ralentiza, también representa ese coste futuro. / Compares same-block durations and projects the balance over remaining work. Applicable to repeated tasks of any kind. This adaptation uses **signed** differences rather than clipping them at zero as the historical balance does, so a slowdown also counts as future cost.

```python
from math import isfinite
from statistics import median

def balance_ensayo(ahorros_s, coste_s, restantes):
    """Positive = projected net saving, not measured saving."""
    if type(restantes) is not int or restantes < 0:
        raise ValueError("restantes: entero no negativo")
    if not isfinite(coste_s) or coste_s < 0:
        raise ValueError("coste inválido")
    ahorros = list(ahorros_s)
    if not ahorros or not all(isfinite(x) for x in ahorros):
        raise ValueError("faltan diferencias finitas comparables")
    return median(ahorros) * restantes - coste_s
```

Si explorar cuesta 30 s y las comparaciones homólogas ahorran 1,8, 2 y 2,2 s por tarea, se recupera el coste en 15 tareas; a las 10 queda un balance de −10 s y a las 30, +30 s. Si solo se ralentiza, el saldo empeora. / If exploration costs 30 s and matched comparisons save 1.8, 2 and 2.2 s per task, it breaks even at 15 tasks; at 10 the balance is −10 s, at 30 it is +30 s. A slowdown worsens the balance.

**Límites / Limits:** coste incremental respecto a la alternativa de referencia, no toda la duración de la investigación; tareas comparables, mismas condiciones y ahorro mediano como hipótesis, no garantía. Medir también calidad y recursos si importan. El coste pasado sí cuenta para evaluar el balance total, pero no debe gobernar una elección futura entre dos alternativas ya disponibles. Nueve casos pequeños comprobados; no se midieron ahorros en Z6. / Incremental cost relative to the reference, not the whole experiment duration; comparable tasks, same conditions, median saving as a hypothesis rather than a guarantee. Also measure quality and resources if relevant. Past cost counts in total balance but should not govern a future choice between two already available alternatives. Nine small cases checked; no Z6 savings measured.

## 12. Consultar una ficha sin modificar el original / Read a record without changing its original

[CentroAGIO17](../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py#L88-L123) filtra por tema y momento **antes** de marcar la recepción; publicar, recibir y considerar no son lo mismo. En un ensayo mínimo con la clase histórica se verificó que consultar A no marca B como recibida. También se encontró un límite real: `_copia` copia los diccionarios exteriores, pero deja compartido `datos_compactos`. Modificar ese campo al consultar cambia el original. / Filters by topic and moment **before** marking receipt; publication, receipt and consideration differ. A tiny test of the historical class confirmed that reading A does not mark B as received. It also exposed a real limitation: `_copia` copies outer dictionaries but leaves `datos_compactos` shared. Editing that field in a returned view changes the original.

Una pequeña adaptación para fichas de datos primitivos, no objetos grandes: / A small adaptation for primitive data records, not large objects:

```python
from copy import deepcopy

ficha = {"estado": "PENDIENTE", "datos": {"valor": 7}}
vista = deepcopy(ficha)  # Solo datos compactos, no pesos ni archivos.
vista["datos"]["valor"] = 99
assert ficha["datos"]["valor"] == 7
```

En la prueba histórica, el campo pasó de 7 a 99 en el registro original al modificar la copia; en el ejemplo independiente con `deepcopy`, permaneció en 7. No se modificó la clase histórica. Una copia profunda tiene coste proporcional a los datos que copia: mantener fichas compactas y referenciar la evidencia grande, como hace esta arquitectura, permite no duplicar datos pesados. / In the historical test, the original field went from 7 to 99 after editing the copy; in the standalone `deepcopy` example it stayed at 7. The historical class was not changed. Deep copying costs in proportion to copied data: keep records compact and reference large evidence rather than duplicating it.

## 13. No aceptar más trabajo del que cabe / Do not accept more work than fits

[ArchivadorConcurrente17](../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py#L298-L329) usa una cola acotada de referencias: si está llena, conserva el original y devuelve el control sin esperar. Útil para tareas en segundo plano, lectores y escritores, lotes o productores de mensajes que no deben acumular indefinidamente. / Uses a bounded queue of references; when full, it keeps the original and returns control without waiting. Useful for background tasks, readers and writers, batches or message producers that must not accumulate indefinitely.

```python
import queue

pendientes = queue.Queue(maxsize=2)
def ofrecer(referencia):
    try:
        pendientes.put_nowait(referencia)
    except queue.Full:
        return False  # El productor conserva original; intentar más tarde.
    return True
```

Prueba: A y B entran, C no; al sacar A, C puede entrar. La función no borra ni abre archivos. Quien llama debe mantener la referencia rechazada de forma recuperable y volver a ofrecerla cuando proceda; una cola en RAM no es almacenamiento persistente, el límite cuenta elementos y no bytes. La verificación de una copia y su restauración son problemas separados: no copiar sin revisar las rutinas históricas de borrado y archivado. / Test: A and B enter, C does not; after removing A, C fits. The function neither deletes nor opens files. The caller must retain rejected references recoverably and retry when appropriate; a RAM queue is not persistent storage and the bound counts items, not bytes. Copy verification and restoration are separate problems: do not copy the historical deletion and archiving routines without review.



## 14. Repartir trabajo sin probar todas las combinaciones / Allocate work without trying every combination

[Forja 10](../forja/historico/FORJA_AGIO_EUNOIA10.py#L393-L440) reparte un número exacto de bloques entre regiones delimitadas por hitos obligatorios. Solo conserva la mejor asignación parcial para cada número de bloques ya usados (programación dinámica). Adaptación para cantidades enteras divisibles con un mínimo y máximo por lote; no necesita modelo ni tokenizador. / Allocates an exact number of blocks among regions separated by mandatory boundaries. It retains only the best partial allocation for each number of blocks already used (dynamic programming). Adaptation for divisible integer quantities with minimum and maximum batch sizes; no model or tokenizer needed.

```python
from fractions import Fraction

def repartir(tamanos, total, minimo, maximo):
    tamanos = tuple(tamanos)
    if (not tamanos or any(type(n) is not int or n <= 0
            for n in (*tamanos, total, minimo, maximo))
            or minimo > maximo):
        raise ValueError("enteros positivos y rango válido")
    objetivo = Fraction(sum(tamanos), total)
    dp = {0: (Fraction(0), ())}
    for n in tamanos:
        nuevo = {}
        for usados, (coste, asignacion) in dp.items():
            for k in range((n + maximo - 1) // maximo,
                           min(n // minimo, total - usados) + 1):
                candidato = (coste + abs(Fraction(n, k) - objetivo),
                             (*asignacion, k))
                t = usados + k
                if t not in nuevo or candidato < nuevo[t]:
                    nuevo[t] = candidato
        dp = nuevo
    return dp[total][1] if total in dp else None
```

120 y 180 unidades, cinco lotes de 45–75 unidades: `repartir([120,180],5,45,75)` devuelve (2,3). Con solo tres lotes devuelve `None`: imposible dentro de esos límites. Útil para partes de textos, lotes de trabajo o cantidades con fronteras obligatorias. Se contrastaron 500 casos pequeños con búsqueda exhaustiva independiente. / 120 and 180 units, five batches of 45–75 units: returns (2,3). With three batches returns `None`: infeasible under those limits. Useful for text sections, workload batches or quantities with mandatory boundaries. Checked 500 small cases against independent exhaustive search.

**Límites / Limits:** devuelve cuántos lotes, no dónde cortar. Minimiza la suma de desviaciones de las medias regionales respecto a la media objetivo; no garantiza indivisibles, fronteras naturales ni costes heterogéneos. El número de estados depende del número solicitado de lotes, no de las unidades individuales; coste de cálculo creciente con los lotes. No se midió ahorro de tiempo en Z6. / Returns the number of batches, not where to split. Minimizes the sum of regional-average deviations from the target mean, not indivisible-item constraints, natural boundaries or heterogeneous costs. State count depends on requested batches rather than individual units; computation grows with batch count. No Z6 timing saving measured.

## 15. Localizar una posición sin volver a recorrer el texto / Locate a position without rescanning the text

[Forja 10](../forja/historico/FORJA_AGIO_EUNOIA10.py#L340-L377) crea un mapa global de tokens y busca sus finales con búsqueda binaria, en vez de tokenizar cada prefijo. Adaptación pequeña para posiciones de caracteres y finales de línea de un documento. / Builds a global token map and performs binary search on end offsets instead of tokenizing each prefix. Small adaptation for character offsets and line ends in a document.

```python
from bisect import bisect_right
from itertools import accumulate

def mapa_lineas(texto):
    return tuple(accumulate(map(len, texto.splitlines(keepends=True))))

texto = "uno\ndos\ntres"
finales = mapa_lineas(texto)
assert bisect_right(finales, 4) == 1
```

Con un índice ya construido, cada consulta cuesta O(log n) comparaciones en lugar de recorrer las n fronteras; construirlo inicialmente y conservarlo sí tiene coste. Se verificaron todas las posiciones de cuatro textos pequeños, incluidos Unicode, CRLF y texto vacío, contra un recorrido lineal. / Once built, each lookup costs O(log n) comparisons instead of scanning the n boundaries; initial construction and storage still have a cost. All positions of four small texts, including Unicode, CRLF and empty text, checked against a linear scan.

**Límites / Limits:** devuelve cuántos finales de línea son ≤ posición; no una línea válida al final del documento. Posiciones en caracteres de Python, no bytes. Para aplicar a tokens, los offsets deben estar ordenados y usar la misma unidad; un fragmento retokenizado independientemente puede cambiar sus tokens. El mapa original es aproximación global para escoger cortes, no prueba de igualdad de IDs. / Returns how many line ends are ≤ the offset, not a valid line index at end-of-document. Python character offsets, not bytes. For tokens, offsets must be sorted and use the same unit; independently retokenized fragments can change token IDs. Original global map approximates boundaries, not exact token-ID equivalence.

## 16. Calcular una mediana sin desplegar millones de repeticiones / Compute a median without expanding millions of repeats

[Forja 13](../forja/historico/Forja_13.py#L2337-L2353) calcula una mediana ponderada acumulando pesos. Adaptación para frecuencias enteras (por ejemplo, un histograma de duraciones, tamaños o resultados): recorre los pares valor/frecuencia, no repite los valores. / Computes a weighted median by accumulating weights. Adaptation for integer frequencies (e.g. a histogram of times, sizes or results): handles value/count pairs without duplicating values.

```python
from math import isfinite

def mediana_frecuencias(pares):
    """Lower median of values with integer counts; no expansion."""
    pares = list(pares)
    if any(type(n) is not int or n < 0 or
           not isinstance(v, (int, float)) or isinstance(v, bool) or
           (isinstance(v, float) and not isfinite(v))
           for v, n in pares):
        raise ValueError("valor finito y frecuencia entera no negativa")
    total = sum(n for _, n in pares)
    if total == 0:
        return None
    umbral = (total + 1) // 2
    acumulado = 0
    for v, n in sorted(pares):
        acumulado += n
        if acumulado >= umbral:
            return v
```

`mediana_frecuencias([(2, 10**9), (9, 2*10**9)])` devuelve 9 usando dos pares, sin construir una lista de tres mil millones de elementos. Comprobado con ese ejemplo y 500 casos pequeños contra `statistics.median_low` de la lista expandida. / Returns 9 using two pairs, without building a three-billion-element list. Checked on that example and 500 small cases against `statistics.median_low` on expanded data.

**Límites / Limits:** mediana inferior para recuentos pares; no promedio de los dos valores centrales. Ordena los pares (O(m log m) para m filas); requiere frecuencias exactas de valores observados, no puntos medios de intervalos como si fueran mediciones exactas. No estima significación ni causalidad. / Lower median for even counts, not the midpoint of the two central values. Sorts pairs (O(m log m) for m rows); needs exact observed-value frequencies, not bin midpoints treated as exact observations. No significance or causality inference.



## 17. Consultar un historial grande con memoria acotada / Query large histories with bounded memory

[Forja 16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L1169-L1183) recorre JSONL de uno en uno y guarda solo las últimas coincidencias. Una adaptación admite gzip y limita realmente los bytes leídos por registro (la comprobación histórica de tamaño de `leer_fuente` se hacía después de leer una línea completa: no era un límite de lectura). Se detiene si encuentra una línea demasiado grande o inválida; no presenta resultados incompletos como íntegros. / Reads JSONL one record at a time and retains only the last matches. This adaptation also accepts gzip and bounds the bytes read per record (historical `leer_fuente` checked size after reading a whole line, not a read bound). Oversized or invalid records cause failure rather than an incomplete result presented as complete.

```python
import gzip
import json
from collections import deque

def ultimos_eventos(path, tipo, limite=10, max_bytes=8*1024**2):
    if type(limite) is not int or limite < 0:
        raise ValueError("limite inválido")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes inválido")
    abrir = gzip.open if str(path).endswith(".gz") else open
    recientes = deque(maxlen=limite)
    total = numero = 0
    with abrir(path, "rb") as f:
        while linea := f.readline(max_bytes + 1):
            numero += 1
            if len(linea) > max_bytes:
                raise ValueError(f"registro demasiado grande: {numero}")
            if not linea.strip():
                continue
            e = json.loads(linea.decode("utf-8"))
            if not isinstance(e, dict):
                raise ValueError(f"no es un objeto: {numero}")
            if e.get("tipo") == tipo:
                total += 1
                recientes.append({k: e[k] for k in ("seq", "tipo", "update")
                                  if k in e})
    return total, list(recientes)
```

**Comprobado / Checked:** nueve casos de JSONL y gzip (sin coincidencias, límite cero, última coincidencia, registro demasiado grande y JSON inválido). Además, contra el original exacto de Forja17 de **294.720.060 bytes**, la consulta `ultimos_eventos(path, "UPDATE_APLICADO", 3)` devuelve 120 coincidencias y conserva solo U118, U119 y U120 (seq 2916, 2934, 2952). / Nine JSONL and gzip fixtures; also verified against the exact 294,720,060-byte original Forge17 event stream, returning 120 matches and retaining only U118–120 (seq 2916, 2934, 2952).

**Límites / Limits:** lee el archivo completo en secuencia, no es un índice rápido; el límite de bytes incluye el salto de línea y no es una cota exacta de RAM del parser JSON, que necesita memoria adicional. Conserva campos seleccionados, no el registro íntegro; usa el manifiesto y la fuente original si necesitas más. No mide ni garantiza ahorro temporal. / Sequential full scan, not a fast index; byte limit includes newline and is not an exact parser RAM limit. Keeps selected fields, not complete records; use the manifest and original if more is needed. No timing saving measured or guaranteed.

## 18. Resumir miles de mediciones sin guardarlas todas / Summarize thousands of measurements without keeping them all

[MonitorAGIO7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4006-L4067) acumula recuento, suma, mínimo y máximo por sensor, y publica un resumen al cerrar el update. Adaptación válida para un flujo de muestras numéricas, con media incremental y recuento independiente de ausencias. / Accumulates count, sum, min and max per sensor, then publishes one summary per update. Adaptation for streams of numeric samples, using incremental mean and a separate missing-value count.

```python
from math import isfinite

def resumen_flujo(valores):
    n = ausentes = 0
    media = 0.0
    minimo = maximo = None
    for x in valores:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            ausentes += 1
            continue
        try:
            x = float(x)
        except (ValueError, OverflowError):
            ausentes += 1
            continue
        if not isfinite(x):
            ausentes += 1
            continue
        n += 1
        diferencia = x - media
        media = (media + diferencia / n if isfinite(diferencia)
                 else media * ((n - 1) / n) + x / n)
        minimo = x if minimo is None else min(minimo, x)
        maximo = x if maximo is None else max(maximo, x)
    return dict(n=n, ausentes=ausentes, media=media if n else None,
                minimo=minimo, maximo=maximo)
```

[Registros de Forja17](../experimentos/experimento_17/README.md): 120 eventos `MONITOR_AGIO_C2_UPDATE`, 9.719 muestras acumuladas por los resúmenes; el último declara 718,586 s de coste acumulado de lectura del monitor, cero errores de lectura. Son tiempos del lector, no una comparación con monitor apagado. El instrumento independiente se contrastó con 500 grupos pequeños (incluidos datos ausentes e inválidos), y una prueba con magnitudes extremas. / Forge17 records: 120 monitor summary events, 9,719 samples counted across summaries; the last reports 718.586 s of accumulated monitor read time and zero read errors. This is reader time, not a monitor-off comparison. Standalone tool checked against 500 small groups (including missing and invalid data) and an extreme-value fixture.

**Límites / Limits:** memoria constante respecto al número de muestras (un conjunto fijo de acumuladores). Media aritmética de muestras válidas, no integral temporal si los intervalos varían. Min/max son de muestras, no límites físicos continuos; los picos entre muestras pueden escapar. No conserva una serie que permita recuperar el orden, cuantiles o anomalías intermedias. Las ausencias e inválidos no se convierten en cero. / Constant memory in the number of samples (fixed set of accumulators). Arithmetic mean of valid samples, not time-weighted if intervals vary. Min/max are sampled, not continuous physical bounds; between-sample peaks may be missed. Does not preserve a series from which to recover ordering, quantiles or intervening anomalies. Missing and invalid readings are not zero.



## 19. Comparar las dos opciones más altas sin calcular todas las probabilidades / Compare the two highest options without computing all probabilities

[Forja 10](../forja/historico/FORJA_AGIO_EUNOIA10.py#L965-L991) mide GAP, la diferencia de los dos logits mayores. Para las probabilidades de una misma softmax, `log(p1/p2) = z1 - z2`: el denominador común se cancela. No es necesario calcular softmax, ordenar todos los logits ni repetir un forward si ya están disponibles. Adaptación de un solo recorrido y dos máximos. / Measures GAP, the difference between the two largest logits. For probabilities from the same softmax, `log(p1/p2) = z1 - z2`: the common denominator cancels. No need to compute softmax, sort all logits or repeat a forward when logits are already available. Single-pass, two-maximum adaptation.

```python
from math import isfinite

def margen_top2(logits):
    primero = segundo = float("-inf")
    n = 0
    for x in logits:
        if not isfinite(x):
            raise ValueError("logit no finito")
        n += 1
        if x >= primero:
            primero, segundo = x, primero
        elif x > segundo:
            segundo = x
    if n < 2 or not isfinite(primero - segundo):
        raise ValueError("margen no representable")
    return primero - segundo
```

Por ejemplo, `[1000,999,0]` da margen 1 sin exponenciar 1000. El empate da 0. En `[10,9]` y `[10,9,9,9,9]` el margen es el mismo (1), pero la probabilidad top1 cambia de 0,7311 a 0,4046. Se contrastaron 500 casos con ordenación y con la razón de probabilidades normalizadas. / For instance, [1000,999,0] gives margin 1 without exponentiating 1000. Ties give 0. [10,9] and [10,9,9,9,9] have the same margin (1) but top1 probability changes from 0.7311 to 0.4046. Checked 500 cases against sorting and normalized probability ratios.

**Límites / Limits:** diferencia de logits de la misma distribución y temperatura; no es probabilidad, calibración, acierto ni certeza. Exige logits finitos y al menos dos opciones. En un modelo de lenguaje se debe respetar la máscara causal y excluir posiciones no válidas para resumir. Sigue recorriendo los logits una vez; usar las operaciones vectorizadas de la biblioteca cuando proceda. No hay un ahorro temporal medido. / Logit difference from the same distribution and temperature, not probability, calibration, accuracy or certainty. Requires finite logits and at least two options. In language models respect the causal mask and exclude invalid positions when aggregating. Still scans logits once; use vectorized library operations where appropriate. No elapsed-time saving measured.

## 20. Unir medias de lotes desiguales sin recuperar todos los datos / Combine unequal batch averages without retrieving all data

[Forja 10](../forja/historico/FORJA_AGIO_EUNOIA10.py#L983-L1005) conserva suma y número de tokens válidos por paso, y distingue la media por token de la media por paso. En cualquier análisis de lotes: conservar suma y recuento válidos permite calcular la media global sin acceder de nuevo a los individuos. / Keeps valid-token sums and counts per step and distinguishes per-token mean from per-step mean. For any batch analysis, retaining valid sums and counts allows computing the overall mean without revisiting individuals.

```python
from math import fsum, isfinite

def media_resumenes(pares):
    """Pairs (sum of valid values, count of valid values)."""
    pares = list(pares)
    if any(type(n) is not int or n < 0 or not isfinite(s)
           or (n == 0 and s != 0) for s, n in pares):
        raise ValueError("resumen inválido")
    total = sum(n for _, n in pares)
    return fsum(s for s, _ in pares) / total if total else None
```

Si un lote de 10 elementos tiene media 2 y otro de 90 media 5, la media por elemento será `media_resumenes([(20,10),(450,90)]) = 4.7`, no 3.5. Contrastado con 500 grupos aleatorios frente a cálculo sobre todos sus datos. / If one batch of 10 elements has mean 2 and another of 90 mean 5, the element-weighted mean is 4.7, not 3.5. Checked 500 randomized groupings against all individual data.

**Límites / Limits:** para observaciones con el mismo peso, denominadores que cuentan solo valores válidos y sin solapar lotes. La media de los lotes puede ser otra pregunta legítima, no hay una única media correcta para todo propósito. No reconstruye dispersión, cuantiles ni distribución. / For equally weighted individual observations, denominators counting only valid values and nonoverlapping batches. Mean of batch means can answer a different legitimate question. Does not reconstruct spread, quantiles or distributions.

## 21. Observar cuánto cambia el reparto, aunque el total no cambie / Observe how much distribution changes, even when total does not

[Forja 16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L5628-L5633) usa distancia de variación total entre participaciones normalizadas. Una adaptación para dos diccionarios de cantidades no negativas: reparto de trabajo entre máquinas, frecuencias de palabras, tiempo invertido en tareas o memoria por categorías. / Uses total variation distance between normalized shares. Adaptation for two dictionaries of nonnegative quantities: workload across machines, word frequencies, task time, or memory by category.

```python
from math import fsum, isfinite

def distancia_reparto(a, b):
    if any(not isfinite(x) or x < 0
           for d in (a, b) for x in d.values()):
        raise ValueError("cantidades finitas y no negativas")
    sa, sb = fsum(a.values()), fsum(b.values())
    if not sa or not sb:
        return None
    return 0.5 * fsum(abs(a.get(k, 0)/sa - b.get(k, 0)/sb)
                      for k in a.keys() | b.keys())
```

80/20 pasa a 50/50: distancia 0,3 aunque el total siga siendo 100. Con distribuciones idénticas es 0, con categorías disjuntas es 1. Contrastado en 500 pares aleatorios mediante la fórmula alternativa `1 - sum(min(p_i, q_i))`, más controles de simetría y escalas. / 80/20 becomes 50/50: distance 0.3 even though the total remains 100. Identical distributions give 0, disjoint categories give 1. Checked 500 randomized pairs against the alternative formula and symmetry and scaling controls.

**Límites / Limits:** una categoría ausente debe significar cero real, no una medición desconocida. Comparar mismas unidades y categorías; normalizar borra la magnitud total, por lo que conservar también los totales. No explica causas y no convierte distribuciones distintas en una valoración de calidad. Total cero significa distribución indefinida (`None`). / Missing category must mean true zero, not unknown measurement. Compare same units and categories; normalization removes overall scale, so retain totals separately. Does not explain causes or grade quality. A zero total gives an undefined distribution (`None`).



## 22. Compartir la referencia, no repetir el dato grande / Share the reference instead of duplicating the large record

[Forja 16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L3875-L3907) publica eventos compactos con referencia a la secuencia del registro completo. [Forja17](../experimentos/experimento_17/MANIFIESTO.json) conserva un original de eventos de 294.720.060 bytes y un canal de Entendimiento de 1.702.422 bytes: registros de distinta finalidad y cobertura, no una comparación de compresión ni dos conjuntos de experimentos independientes. / Publishes compact events with references to the full record's sequence. Forge17 has a 294,720,060-byte original event stream and a 1,702,422-byte Understanding channel: different purposes and coverage, not a compression comparison or independent experiments.

El lector histórico [busca secuencialmente y comprueba la campaña](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L804-L831). Para consultas repetidas, una adaptación puede indexar identidades `(run_id, seq)` con desplazamiento y longitud en bytes; después lee únicamente el registro pedido. Mantener el archivo fuente abierto en modo binario y sin modificar. / Historical reader searches sequentially and checks campaign identity. For repeated lookups, an adaptation indexes identities (run_id, seq) with byte offset and length, then reads only the requested record. Keep the unmodified source file open in binary mode.

```python
import json

def indice_jsonl(f, max_bytes=8*1024**2):
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("limite inválido")
    f.seek(0)
    indice = {}
    while True:
        pos = f.tell()
        linea = f.readline(max_bytes + 1)
        if not linea:
            return indice
        if len(linea) > max_bytes:
            raise ValueError("registro demasiado grande")
        if not linea.strip():
            continue
        e = json.loads(linea.decode("utf-8"))
        clave = (e["run_id"], e["seq"])
        if clave in indice:
            raise ValueError("identidad duplicada")
        indice[clave] = (pos, len(linea))

def recuperar(f, indice, clave):
    pos, n = indice[clave]
    f.seek(pos)
    e = json.loads(f.read(n).decode("utf-8"))
    if (e["run_id"], e["seq"]) != clave:
        raise ValueError("índice no corresponde al archivo")
    return e
```

Uso / Usage: `with open(path, "rb") as f: indice = indice_jsonl(f); dato = recuperar(f, indice, (run_id, seq))`. Probado con campañas mezcladas, UTF-8, clave ausente, identidad duplicada, registro demasiado grande e índice que no corresponde a la identidad solicitada. / Tested with mixed runs, UTF-8, missing key, duplicate identity, oversized record and mismatched identity.

**Límites / Limits:** solo JSONL sin comprimir e inmutable; gzip ordinario no permite el mismo acceso directo a bytes descomprimidos. Construir el índice exige una lectura inicial completa y memoria O(n) en número de registros, no en tamaño total de sus cargas; grandes índices pueden vivir en una base de datos. Invalidar al cambiar el archivo; si se guarda entre sesiones, vincularlo a una fuente versionada o hash comprobado. Validar identidad no autentica el contenido. No aceptar rutas arbitrarias desde mensajes; el archivo lo selecciona el programa autorizado. No se midió ahorro temporal. / Uncompressed immutable JSONL only; ordinary gzip does not offer the same direct access to decompressed bytes. Building the index requires an initial full scan and O(n) memory in record count, not total payload size; very large indexes may live in a database. Invalidate if the source changes, bind persistent indexes to verified source versions or hashes. Identity check does not authenticate content. Do not accept arbitrary paths from messages; authorized code chooses the source. No elapsed-time saving measured.

## 23. Guardar un documento sin dejar escrito solo medio archivo / Save a document without leaving only half a file

[Forja 17](../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py#L395-L407) prepara el estado en un temporal y lo reemplaza cuando está escrito; [Forja16](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L7323-L7329) sincroniza antes de publicar y después sincroniza el directorio. Adaptación pequeña para JSON en un sistema de archivos local compatible con POSIX/Linux, usando un temporal único junto al destino. / Writes state to a temporary file before replacement; Forge16 synchronizes before publication and then synchronizes the directory. Small adaptation for JSON on a compatible local POSIX/Linux filesystem, using a unique temporary file next to the destination.

```python
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

def guardar_json(path, datos):
    path = Path(path)
    temporal = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8",
                                dir=path.parent, delete=False) as f:
            temporal = Path(f.name)
            json.dump(datos, f, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporal, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)
```

Probado con archivo de ejemplo: escritura correcta, error de serialización (NaN), fallo simulado de `os.replace`, limpieza del temporal; en los dos fallos previos a sustituir, el original quedó byte a byte intacto. / Tested on a fixture: successful write, serialization error (NaN), simulated `os.replace` failure and temporary cleanup; both pre-replacement failures preserved original bytes.

**Límites / Limits:** sustituye intencionadamente un archivo existente; elige un destino autorizado. No es copia de seguridad, historial de versiones, transacción multiarchivo ni bloqueo contra varios escritores. El nuevo archivo tiene los metadatos/permisos del temporal; si importan, preservarlos deliberadamente. Si la sincronización del directorio falla tras el reemplazo, el archivo nuevo puede estar visible aunque la función dé error; comprobar el estado, no repetir a ciegas. No se simuló un corte físico de energía ni se garantiza durabilidad en sistemas de archivos remotos. / Intentionally replaces an existing file; choose an authorized destination. Not a backup, version history, multi-file transaction or multi-writer lock. New file inherits temporary metadata/permissions; preserve deliberately if needed. If directory sync fails after replacement, the new file may be visible even though the function raises; check state rather than retry blindly. No physical power-loss test or durability guarantee on remote filesystems.



## 24. Medir una media temporal sin confundir frecuencia de lectura con duración / Measure a time average without confusing sampling frequency with duration

[Forja 16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L2005-L2037) acumula el área aproximada de MemAvailable usando el tiempo transcurrido entre muestras (regla del trapecio), no solo su media aritmética. Adaptación para analizar temperatura, potencia, caudal u otras series de medición registradas: descarta intervalos con datos ausentes o huecos mayores que el límite especificado y conserva la cobertura. / Accumulates approximate MemAvailable area using elapsed time between samples (trapezoidal rule), not merely arithmetic mean. Adaptation for analyzing recorded temperature, power, flow or other measurement series: excludes intervals with missing endpoints or gaps longer than the specified bound, and preserves coverage.

```python
from math import isfinite

def media_temporal(muestras, max_hueco):
    """Samples (time in seconds, value or None), chronological."""
    if not isfinite(max_hueco) or max_hueco <= 0:
        raise ValueError("hueco máximo inválido")
    anterior = None
    area = cubierto = intervalo = 0.0
    for t, x in muestras:
        if not isfinite(t):
            raise ValueError("tiempo inválido")
        if x is not None and not isfinite(x):
            x = None
        if anterior is not None:
            t0, x0 = anterior
            dt = t - t0
            if not isfinite(dt) or dt <= 0:
                raise ValueError("tiempos no crecientes")
            intervalo += dt
            if not isfinite(intervalo):
                raise ValueError("duración no representable")
            if x0 is not None and x is not None and dt <= max_hueco:
                area += dt * (x0/2 + x/2)
                cubierto += dt
                if not isfinite(area):
                    raise ValueError("integral no representable")
        anterior = (t, x)
    return dict(media=area/cubierto if cubierto else None,
                duracion=intervalo, cubierto=cubierto,
                cobertura=cubierto/intervalo if intervalo else None)
```

Ejemplo / Example: (t=0, 10), (t=1, 20), (t=10, 20). Media aritmética de las tres lecturas: 16,67; media temporal interpolada: 19,5. Si solo se aceptan huecos de hasta 2 segundos, queda media 15 sobre 1 segundo, cobertura 10 %; no debe interpretarse como media de todo el proceso. Se contrastaron 500 series simuladas frente a la fórmula de integración, más huecos, ausencias, tiempos incorrectos y desbordamientos. / Arithmetic mean of the three readings: 16.67; interpolated time average: 19.5. If only gaps up to 2 seconds are allowed, mean 15 over one second, coverage 10%; not the mean of the whole process. Checked 500 simulated series against direct integration, plus gaps, missing readings, invalid times and overflow cases.

**Límites / Limits:** interpolación lineal, no medición continua ni detección de picos. No rellena huecos con ceros. El límite de hueco depende del proceso y calidad de adquisición; no hay umbral universal. Solo análisis observacional, no control físico, protección o certificación industrial. / Linear interpolation, not continuous measurement or peak detection. Does not fill gaps with zeros. Gap limit depends on the process and acquisition quality; no universal threshold. Observational analysis only, not physical control, protection or industrial certification.

## 25. Comparar cambios relativos de señales de escalas distintas / Compare relative changes in signals on different scales

[Forja 16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L513-L535) compara cambios de gradiente mediante razones logarítmicas en bloques homólogos, no umbrales absolutos comunes a tensores de tamaños distintos. Una adaptación calcula `log(b) − log(a)` sin dividir primero, evitando que el cociente intermedio desborde. / Compares gradient changes via log ratios in matched blocks rather than common absolute thresholds for differently scaled tensors. Adaptation computes log(b) − log(a) without forming the ratio first, avoiding intermediate ratio overflow.

```python
from math import isfinite, log

def cambio_relativo(a, b):
    if not all(isfinite(x) and x > 0 for x in (a, b)):
        return None
    return log(b) - log(a)
```

Un tiempo de 10 a 12 segundos y otro de 100 a 120 producen la misma señal, `log(1.2) ≈ 0.18232`; volver de 12 a 10 cambia el signo. Se comprobó invariancia bajo cambios de escala y simetría de signo en 500 pares simulados, además de cero y magnitudes extremas. / A time from 10 to 12 seconds and another from 100 to 120 produce the same signal, log(1.2) ≈ 0.18232; returning from 12 to 10 reverses sign. Scale invariance and sign symmetry checked on 500 simulated pairs plus zero and extreme magnitudes.

**Límites / Limits:** cantidades positivas con una escala de razón (no temperaturas en °C ni magnitudes de cero arbitrario), misma definición, mismas condiciones comparables. No sustituir un cero o lectura inválida por un número inventado. No identifica causas, ni una tasa por tiempo si no se divide por el intervalo correspondiente. / Positive ratio-scale quantities only (not Celsius temperatures or arbitrary-zero scales), same definition and comparable conditions. Do not invent a replacement for zero or invalid readings. Not a causal finding or time rate unless divided by the appropriate interval.

## 26. Conservar la tendencia típica sin perder de vista valores extremos / Preserve the typical trend without hiding extremes

[Forja 10](../forja/historico/FORJA_AGIO_EUNOIA10.py#L1583-L1597) reúne media, mediana, extremos y MAD (mediana de las desviaciones absolutas respecto a la mediana). Se puede aplicar a tiempos de ciclo, duraciones de tareas, latencias u otras observaciones comparables. / Records mean, median, extremes and MAD (median absolute deviation from the median). Applicable to cycle times, task durations, latency and other comparable observations.

```python
from statistics import median, fmean
from math import isfinite

def resumen_robusto(datos):
    valores = list(datos)
    if not valores:
        return None
    if not all(isfinite(x) for x in valores):
        raise ValueError("medición no finita")
    m = median(valores)
    return dict(n=len(valores), media=fmean(valores),
                mediana=m, mad=median(abs(x-m) for x in valores),
                minimo=min(valores), maximo=max(valores))
```

Con ciclos de 60, 61, 60, 59 y 600 segundos, la media es 168, mediana 60 y MAD 1; máximo 600. El valor extremo no se borra: el promedio y la medida típica cuentan historias complementarias. Comprobado en ese ejemplo, una serie constante y ausencia de datos. / With cycles of 60, 61, 60, 59 and 600 seconds, the mean is 168, median 60, MAD 1; max 600. The extreme is not removed: mean and typical measure give complementary views. Checked with this example, a constant series and empty data.

**Límites / Limits:** guarda los valores y calcula medianas exactas; no es memoria constante. MAD=0 no demuestra ausencia de variación. No descarta datos por rareza ni establece límites de aceptación, seguridad o diagnóstico. Comparar condiciones equivalentes y estudiar el valor extremo con su contexto. / Stores values and computes exact medians, not constant memory. MAD=0 does not demonstrate absence of variability. Does not discard rare values or establish acceptance, safety or diagnostic limits. Compare equivalent conditions and investigate the extreme with its context.



## 27. Inventariar un modelo local sin cargar sus pesos / Inventory a local model without loading its weights

[Forja 16-7C2: acogida estática](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L1001-L1036) lee los primeros 8 bytes de cada safetensors y después su cabecera JSON, no los datos de pesos. Se pueden conocer las formas declaradas, el número de tensores y el número de elementos por tipo sin PyTorch, sin instalar safetensors y sin red. Adaptación con comprobaciones de tamaño, duplicados y offsets dentro del archivo. / Reads each safetensors file's 8-byte header-length prefix and JSON header, not its weight payload. Declared shapes, tensor count and number of elements per dtype can be obtained without PyTorch, installing safetensors or connecting to the network. Adaptation checks size, duplicates and in-file offsets.

```python
import json
import math
import os
from collections import Counter

def sin_duplicados(pares):
    d = {}
    for clave, valor in pares:
        if clave in d:
            raise ValueError("clave JSON duplicada")
        d[clave] = valor
    return d

def inventario_safetensors(rutas, max_cabecera=8*1024**2):
    rutas = list(rutas)
    if not rutas or type(max_cabecera) is not int or max_cabecera < 1:
        raise ValueError("sin archivos o límite inválido")
    vistos = set()
    elementos = Counter()
    cabeceras = 0
    for ruta in rutas:
        with open(ruta, "rb") as f:
            tam = os.fstat(f.fileno()).st_size
            inicio = f.read(8)
            if len(inicio) != 8:
                raise ValueError("cabecera incompleta")
            n = int.from_bytes(inicio, "little")
            if not 0 < n <= min(max_cabecera, tam-8):
                raise ValueError("longitud de cabecera inválida")
            raw = f.read(n)
            if len(raw) != n:
                raise ValueError("cabecera truncada")
            cabeceras += 8 + n
        datos = json.loads(raw.decode("utf-8"),
                           object_pairs_hook=sin_duplicados)
        if not isinstance(datos, dict):
            raise ValueError("cabecera no es objeto")
        for nombre, v in datos.items():
            if nombre == "__metadata__":
                continue
            if nombre in vistos or not isinstance(v, dict):
                raise ValueError("entrada duplicada o inválida")
            forma, tipo, pos = v["shape"], v["dtype"], v["data_offsets"]
            if (not isinstance(forma, list) or not all(
                    type(x) is int and x >= 0 for x in forma)
                    or not isinstance(tipo, str)
                    or not isinstance(pos, list) or len(pos) != 2
                    or any(type(x) is not int for x in pos)
                    or not 0 <= pos[0] <= pos[1] <= tam-8-n):
                raise ValueError("metadatos inválidos")
            vistos.add(nombre)
            elementos[tipo] += math.prod(forma)
    return dict(tensores=len(vistos), elementos=sum(elementos.values()),
                por_dtype=dict(elementos), bytes_cabeceras=cabeceras)
```

Uso / Usage: `from pathlib import Path; print(inventario_safetensors(sorted(Path("modelo").glob("*.safetensors"))))`. Seleccionar archivos de un solo modelo; no mezclar copias, pesos de otras campañas ni adaptadores. / Select files belonging to one model; do not mix copies, other campaigns or adapters.

**Comprobado / Checked:** dos archivos de ejemplo, tensor escalar, dimensiones vacías, duplicado, cabecera truncada, cota de tamaño y desplazamiento fuera del archivo. En un safetensors **sintético disperso** con 1.073.741.904 bytes lógicos (1 GiB de carga declarada), solo se leyeron los 80 bytes de cabecera y se contaron 268.435.456 elementos F32. No eran pesos reales ni se repitió entrenamiento. / Two small files, scalar tensor, empty dimensions, duplicate, truncated header, header bound and out-of-file offset. A **synthetic sparse** safetensors file of 1,073,741,904 logical bytes (1 GiB declared payload) required reading only 80 header bytes and counted 268,435,456 declared F32 elements. These were not real weights and no training was rerun.

[Formato oficial / Official format](https://github.com/safetensors/safetensors#format). [Acogida archivada de Forja17](../experimentos/experimento_17/acogida%2820270101-195657%29.json) declara 291 tensores y 8.030.277.632 elementos en archivo; no hemos abierto el modelo de 8B en esta comprobación. / Archived Forge17 intake declares 291 tensors and 8,030,277,632 file elements; the 8B model was not opened for this check.

**Límites / Limits:** inspección de metadatos declarados, no verificador completo del formato: no prueba tamaño de carga según dtype y forma, solapamientos, integridad de bytes, aliases, parámetros entrenables únicos ni compatibilidad del modelo. Los encabezados grandes y maliciosos requieren límites acordes al equipo; utilizar el lector oficial para validación completa. No se ejecuta código de modelo. / Declared-metadata inspection, not a full format validator: does not prove dtype/shape payload size, overlap, byte integrity, aliases, unique trainable parameters or compatibility. Large or malicious headers require appropriate resource limits; use the official reader for full validation. Does not execute model code.

## 28. Buscar una frase literal en un archivo sin cargarlo entero ni conectarse / Search for literal text without loading the entire file or using the network

[Forja16](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L6783-L6788) comprueba si textos supuestamente externos aparecen literalmente en el Cimiento. Su propia nota distingue ausencia literal de independencia semántica. Adaptación para archivos grandes: buscar por bloques y conservar únicamente el final necesario para detectar coincidencias que cruzan el límite entre lecturas. / Checks whether supposedly external text literally occurs in the Foundation. Its own note distinguishes literal absence from semantic independence. Adaptation for large files: search chunks and keep just enough of the previous tail to detect matches spanning read boundaries.

```python
def buscar_literal(path, patron, chunk=1024**2):
    """First exact byte offset, or None."""
    if not isinstance(patron, bytes) or not patron:
        raise ValueError("patrón de bytes no vacío")
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("chunk inválido")
    cola = b""
    leidos = 0
    with open(path, "rb") as f:
        while bloque := f.read(chunk):
            datos = cola + bloque
            i = datos.find(patron)
            if i >= 0:
                return leidos - len(cola) + i
            leidos += len(bloque)
            cola = datos[-(len(patron)-1):] if len(patron) > 1 else b""
    return None
```

Uso / Usage: `buscar_literal("archivo.txt", "frase de interés".encode("utf-8"))`. Devuelve el primer desplazamiento en bytes, o `None` si no existe. Contrastado con 500 archivos/patrones pequeños frente a búsqueda completa y un caso UTF-8 cuyos caracteres y salto de línea cruzaban varios bloques de un byte. / Returns the first byte offset or None if absent. Checked against full search on 500 small file/pattern pairs and a UTF-8 example crossing one-byte reads.

**Límites / Limits:** coincidencia de bytes exactos, no búsqueda semántica, normalización, ignorar mayúsculas ni traducciones; CRLF, variantes Unicode y codificaciones distintas afectan el resultado. Memoria acotada por tamaño de bloque y patrón, no por tamaño total del archivo. Leer de principio a fin si no se encuentra nada sigue teniendo coste. No autoriza abrir archivos privados o rutas arbitrarias. / Exact byte match, not semantic search, normalization, case folding or translations; CRLF, Unicode variants and encoding differences matter. Memory bounded by chunk and pattern size rather than whole file size. An absent pattern requires a full scan. Does not authorize reading private files or arbitrary paths.



## 29. Encontrar copias repetidas sin borrar nada / Find duplicate copies without deleting anything

[Forja16](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L983-L989) calcula SHA-256 por fragmentos para identificar archivos. Una adaptación para limpiar carpetas de fotos, documentos y descargas: agrupar primero por tamaño y calcular el hash solo para candidatos del mismo tamaño. Devuelve grupos para revisar, no borra archivos. / Computes SHA-256 in chunks to identify files. Adaptation for organizing photo, document and download folders: group by size first, then hash only same-size candidates. Returns groups for review, deletes nothing.

```python
from collections import defaultdict
from pathlib import Path
import hashlib
import os
import stat

def firma_estado(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

def buscar_duplicados(rutas):
    tamanos = defaultdict(list)
    for p in set(map(Path, rutas)):
        st = p.lstat()
        if stat.S_ISREG(st.st_mode):
            tamanos[st.st_size].append((p, firma_estado(st)))
    grupos = defaultdict(list)
    for tam, candidatos in tamanos.items():
        if len(candidatos) < 2:
            continue
        for p, inicial in candidatos:
            h = hashlib.sha256()
            with p.open("rb") as f:
                if firma_estado(os.fstat(f.fileno())) != inicial:
                    raise RuntimeError(f"archivo cambió: {p}")
                for b in iter(lambda: f.read(1024**2), b""):
                    h.update(b)
                if firma_estado(os.fstat(f.fileno())) != inicial:
                    raise RuntimeError(f"archivo cambió: {p}")
            if firma_estado(p.lstat()) != inicial:
                raise RuntimeError(f"archivo cambió: {p}")
            grupos[tam, h.hexdigest()].append(str(p))
    return [sorted(g) for g in grupos.values() if len(g) > 1]
```

Uso / Usage: `buscar_duplicados(Path("mis_documentos").rglob("*"))`. Limitar a una carpeta autorizada y revisar los resultados según procedencia. Probado con nombres distintos y contenido idéntico, mismo tamaño con contenido diferente, fichero único, ruta repetida, carpeta y enlace simbólico, sin eliminar nada. / Limit to an authorized folder and review results by provenance. Tested with different names and identical content, same size but different bytes, unique file, repeated path, directory and symbolic link, deleting nothing.

**Límites / Limits:** coincidencia SHA-256 y tamaño es evidencia práctica de identidad de bytes, no de que sobre una copia: podría tener distinto contexto, permisos, enlaces duros o función de respaldo. Se comprueba el estado antes y después de leer; no es una protección ante un adversario que modifica archivos. Si hay errores, se detiene. No calcula espacio recuperable; confirmar byte a byte e identidad/versiones y disponer de copia de seguridad antes de borrar. / Matching SHA-256 and size are practical evidence of byte identity, not proof that a copy is redundant: it may have different context, permissions, hard links or backup role. Checks file state before and after reading, not protection against adversarial modification. Stops on errors. Does not estimate reclaimable space; confirm bytes and identity/version and have a backup before deleting.

## 30. Recuperar las últimas notas aunque se interrumpa una escritura / Recover recent notes after an interrupted write

[Forja13](../forja/historico/Forja_13.py#L1331-L1347) conserva las últimas diez anotaciones de aprendizaje y continúa leyendo ante errores JSON. Su [registro de tandas](../forja/historico/Forja_13.py#L1364-L1382) conserva pregunta, respuesta, duda y aprendizaje. Pequeña adaptación para un cuaderno diario: una línea JSON completa por anotación, conservar lo legible previo a una cola incompleta e indicar que existe esa cola, sin ocultar errores de registros terminados. / Keeps the ten latest learning notes and continues on JSON errors. Its batch journal preserves question, answer, doubt and learning. Small adaptation for an everyday notebook: one complete JSON line per note, retain completed entries before an incomplete tail and explicitly report it rather than hiding errors in completed records.

```python
import json
from collections import deque

def ultimas_notas(path, limite=10, max_bytes=1024**2):
    if type(limite) is not int or limite < 0:
        raise ValueError("limite inválido")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("tamaño inválido")
    notas = deque(maxlen=limite)
    with open(path, "rb") as f:
        numero = 0
        while linea := f.readline(max_bytes+1):
            numero += 1
            if len(linea) > max_bytes:
                raise ValueError(f"línea demasiado grande: {numero}")
            if not linea.endswith(b"\n"):
                return dict(notas=list(notas), cola_incompleta=True)
            if not linea.strip():
                continue
            registro = json.loads(linea.decode("utf-8"))
            if not isinstance(registro, dict):
                raise ValueError(f"nota inválida: {numero}")
            idea = registro.get("aprendizaje")
            if isinstance(idea, str) and idea.strip():
                notas.append(idea.strip())
    return dict(notas=list(notas), cola_incompleta=False)
```

Ejemplo de línea / example line: `{"fecha":"2027-01-01","aprendizaje":"Revisé el filtro; queda por comprobar la junta."}` seguida de un salto de línea. Probado con dos notas completas y una tercera cortada, límite de una nota, cierre normal y corrupción intermedia. El archivo permaneció sin cambios. / Follow each record with a newline. Tested with two complete notes and a cut-off third, a one-note limit, a normal ending and corruption in the middle. File bytes were not modified.

**Límites / Limits:** un cuaderno con contrato de escritura de una línea terminada en LF por registro; una línea final sin ese terminador se considera incompleta aun si su JSON es legible. No repara el contenido ni declara que se guardó algo que no pudo leer. El límite es por línea, no tamaño exacto de RAM del parser; las notas largas requieren un límite adecuado. / Requires one LF-terminated line per record; a final line without LF counts as incomplete even if parseable. Does not repair content or claim that unread material was saved. Bound is per-line, not exact parser RAM; choose a suitable limit for lengthy notes.



## 31. Examinar una pequeña muestra de un conjunto enorme y poder repetirla / Inspect a small sample of a huge collection and reproduce it

[Forja16-7C2](../forja/historico/forja16/prueba_07c2/Forja16_AGIO_Prueba7C2_EUNOIA_v16.py#L4226-L4249) reparte el presupuesto de observación entre tensores, escoge posiciones espaciadas y usa SHA-256 del nombre para un desplazamiento estable. En la campaña archivada se observaron 1.819.312 posiciones de 8.030.277.632 parámetros (~0,02266%) en cada recorrido de la muestra. No son observaciones independientes de todos los parámetros ni una muestra aleatoria simple. / Distributes an observation budget among tensors, chooses spaced positions and uses a SHA-256 name-derived stable offset. The archived run observed 1,819,312 of 8,030,277,632 parameter positions (~0.02266%) per sample sweep. These are not independent observations of all parameters or a simple random sample.

Adaptación: con tamaño conocido, dividir los índices en k tramos y escoger una posición pseudoaleatoria por tramo utilizando una clave reproducible. Útil para revisar documentos, fotografías, registros o lotes sin construir una lista de todos los elementos. / Adaptation: for a known collection size, divide indexes into k intervals and pick one pseudorandom position per interval using a reproducible key. Useful to inspect documents, photographs, records or batches without constructing a list of all elements.

```python
from hashlib import sha256
from random import Random

def muestra_estratificada(n, k, clave):
    if (type(n) is not int or type(k) is not int
            or not 0 <= k <= n or not isinstance(clave, str)):
        raise ValueError("n y k inválidos o clave no textual")
    if k == 0:
        return []
    semilla = int.from_bytes(sha256(clave.encode("utf-8")).digest(), "big")
    rng = Random(semilla)
    return [rng.randrange(i*n//k, (i+1)*n//k)
            for i in range(k)]
```

Uso / Usage: `muestra_estratificada(10**9,20,"inspeccion-01")` calcula veinte índices de un conjunto hipotético de mil millones, sin cargar los elementos. Se comprobaron 500 casos (límites, unicidad, un índice por tramo, reproducibilidad), además de selección vacía y completa. / Computes 20 indexes in a hypothetical billion-item collection without loading its items. Checked 500 cases (bounds, uniqueness, one index per interval, reproducibility), plus empty and full selection.

**Por qué variar la posición dentro de cada tramo / Why vary position inside each interval:** en una serie de 1.000 resultados con un defecto cada 10 posiciones, una selección sistemática de 10 índices con salto 100 puede encontrar los 10 defectuosos o ninguno, dependiendo del desplazamiento. Se reprodujeron ambos casos; la adaptación con una clave fija encontró uno en ese ejemplo. No garantiza representatividad. / In 1,000 results with a defect every 10 positions, systematic sampling of 10 indices at stride 100 can find all 10 defective items or none depending on the offset. Both cases reproduced; the adaptation with one fixed key found one in that example. Not a representativeness guarantee.

**Límites / Limits:** escoge posiciones, no lee archivos ni crea certificación de calidad. Mantener el mismo orden, tamaño, clave y versión del generador; guardar los índices si se requiere reproducción exacta. Para estimar una tasa global con tamaños de tramos o poblaciones distintos, ponderar por tamaño de población, no dar igual peso a grupos de tamaños diferentes. Puede omitir fallos raros o sistemáticos; definir cobertura y método apropiados antes de decidir. No sustituye inspecciones regladas ni de seguridad. / Selects positions, does not read files or certify quality. Keep order, size, key and generator version fixed; save indexes if exact replay is needed. When estimating an overall rate over unequal strata or groups, weight by population size rather than treating unequal groups equally. Can miss rare or systematic failures; define appropriate coverage and method before decisions. Not a substitute for regulated or safety inspections.



## 32. Ver qué parte empeoró aunque el promedio mejore / See which part worsened even when the average improves

[ContrastesTestigos17](../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py#L425-L453) contrasta dos grupos de pérdidas ya medidas sin efectuar otro forward. Adaptación pequeña: emparejar mediciones por identificador estable y conservar cada cambio y cada ausencia antes de resumirlos. / Compares two groups of already measured losses without another forward. Small adaptation: pair measurements by stable identifier and preserve every change and missing observation before summarizing.

```python
from math import isfinite

def cambios_por_id(antes, despues, tolerancia=0.0):
    if not isfinite(tolerancia) or tolerancia < 0:
        raise ValueError("tolerancia inválida")
    resultado = {}
    for clave in sorted(antes.keys() | despues.keys()):
        a, b = antes.get(clave), despues.get(clave)
        if not all(type(x) in (float, int) and isfinite(x)
                   for x in (a, b)):
            resultado[clave] = ("SIN_CONTRASTE", None)
            continue
        d = b - a
        if not isfinite(d):
            resultado[clave] = ("SIN_CONTRASTE", None)
            continue
        estado = ("SUBE" if d > tolerancia else
                  "BAJA" if d < -tolerancia else "ESTABLE")
        resultado[clave] = (estado, d)
    return resultado
```

Ejemplo / Example: `cambios_por_id({"A":1,"B":9}, {"A":4,"B":2})`. El promedio baja de 5 a 3, pero A sube 3 unidades y B baja 7. Si la medida es una pérdida, A empeoró; si falta A después, no se confunde con una pérdida cero. Se puede aplicar a resultados de pruebas de software, tiempos por máquina o consumo por habitación sin volver a medir lo ya registrado. Probado con subidas, bajadas, tolerancia, ausencia, NaN, entradas vacías y tolerancia inválida. / The mean falls from 5 to 3, but A rises by 3 units and B falls by 7. If the measure is loss, A worsened; a missing A is not zero loss. Applicable to software tests, machine timings or energy use per room without remeasuring archived data. Checked increases, decreases, tolerance, missing values, NaN, empty inputs and invalid tolerance.

**Límites / Limits:** mismas identidades, unidades, definición y condiciones comparables; claves textuales y valores numéricos de magnitud ordinaria. La tolerancia absoluta es elegida para esa medida; ESTABLE significa dentro de la tolerancia, no identidad exacta. SUBE y BAJA no califican el resultado por sí mismos. No determina causas ni significación estadística. / Same identities, units, definition and comparable conditions; string keys and ordinary-magnitude numeric values. Absolute tolerance is selected for that measure; STABLE means within tolerance, not exact equality. UP and DOWN do not judge the outcome by themselves. No causation or statistical significance is established.

## 33. Saber si una copia conserva todos los archivos y sus bytes / Check whether a copy preserves every file and its bytes

El [ArchivadorConcurrente17](../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py#L342-L376) coteja rutas relativas, tamaños y SHA-256 antes de publicar una copia de un checkpoint cerrado. La comprobación puede separarse completamente del traslado: esta adaptación solo lee dos carpetas cerradas e informa de qué falta, sobra o difiere. No borra ni mueve nada. / Checks relative paths, sizes and SHA-256 before publishing a copy of a closed checkpoint. The check can be entirely separated from moving data: this adaptation only reads two closed folders and reports missing, extra or differing files. It does not delete or move anything.

```python
import os
from pathlib import Path
from hashlib import sha256

def inventario_cerrado(raiz):
    raiz = Path(raiz)
    if raiz.is_symlink() or not raiz.is_dir():
        raise ValueError("raíz no válida")
    huellas = {}
    def error(exc):
        raise exc
    for carpeta, dirs, nombres in os.walk(raiz, onerror=error):
        for nombre in dirs + nombres:
            p = Path(carpeta) / nombre
            if p.is_symlink():
                raise ValueError(f"enlace simbólico: {p}")
            if nombre in dirs:
                continue
            if not p.is_file():
                raise ValueError(f"archivo especial: {p}")
            h = sha256()
            with p.open("rb") as f:
                for bloque in iter(lambda: f.read(1024**2), b""):
                    h.update(bloque)
            huellas[p.relative_to(raiz).as_posix()] = h.hexdigest()
    return huellas

def diferencias_copia(original, copia):
    a, b = inventario_cerrado(original), inventario_cerrado(copia)
    return dict(faltan=sorted(a.keys() - b.keys()),
                sobran=sorted(b.keys() - a.keys()),
                distintos=sorted(k for k in a.keys() & b.keys()
                                 if a[k] != b[k]))
```

Uso / Usage: `diferencias_copia("documentos_originales", "copia_documentos")`. Tres listas vacías significan coincidencia de rutas de archivos regulares y huellas SHA-256 observadas. Se probó copia idéntica, pérdida de un archivo, archivo extra, modificación con tamaño igual, conservación de originales y rechazo de enlaces simbólicos. La lectura se hace en bloques de 1 MiB, independientemente del tamaño de cada archivo. / Three empty lists mean observed matching regular-file paths and SHA-256 digests. Tested identical copy, missing file, extra file, same-size modification, source preservation and symbolic-link rejection. Reads in 1 MiB chunks regardless of each file's size.

**Límites / Limits:** solo carpetas estables y autorizadas, sin escrituras concurrentes ni enlaces simbólicos, con errores de acceso tratados como error, no éxito. No compara permisos, propietarios, enlaces duros, carpetas vacías ni capacidad efectiva de restauración. RAM del inventario depende del número de archivos; requiere leer ambas copias. No es una garantía contra modificaciones concurrentes o adversarios, ni autorización para borrar nada. Conservar original y probar restauración según necesidades. / Only stable authorized folders, without concurrent writes or symbolic links; access errors are errors, not success. Does not compare permissions, owners, hard links, empty directories or actual restorability. Inventory memory depends on file count; reads both copies. Not protection against concurrent changes or adversaries, nor authorization to delete anything. Keep the original and test restoration as needed.

## 34. Comparar una lectura con su propio historial reciente / Compare a reading with its own recent history

[alertas_rodantes.py](alertas_rodantes.py) es una adaptación general de Puente del replay cronológico de [Forjas 16/17](estudios/alertas_16_17/README.md): lee CSV en orden y calcula una mediana de las N observaciones anteriores del mismo grupo, sin usar datos futuros. No necesita dependencias externas. / Puente's general adaptation of the chronological Forge 16/17 replay: reads CSV in order and computes the median of the previous N values in the same group, without future data. No external dependencies.

```bash
python3 atlas/alertas_rodantes.py mediciones.csv \
  --metric seconds --group-by machine,job --window 5 --factor 3 --direction high \
  > resultado.csv
```

La entrada debe incluir `machine`, `job` y `seconds`, en orden cronológico por serie. El resultado conserva las columnas originales y añade tamaño de referencia, mediana anterior, razón valor/referencia y `flag`, `ok`, `warmup` o `no_positive_baseline`. Para detectar caídas, usa `--direction low`. Las alertas son indicios descriptivos, no predicciones validadas ni acciones automáticas. / Input must include those columns, chronologically ordered within each series. Output retains original columns and adds reference size, prior median, value/reference ratio and a status. Use `--direction low` to flag drops. Alerts are descriptive signals, not validated predictions or automatic actions.

**Límites / Limits:** la métrica debe ser finita y no negativa; `--factor` debe ser >1. Solo compara la misma serie: incluye en `--group-by` los contextos que no deban mezclarse (por ejemplo run, máquina, bloque o carga). Las primeras N filas de cada grupo son calentamiento y no generan comparación. Una mediana cero no se convierte en un divisor inventado ni genera alerta. El umbral es una elección, no una ley; retrospectivas con desenlace conocido no validan predicción. Reservar datos futuros y fijar criterios antes de evaluar cualquier pretensión predictiva. No detiene procesos ni cambia configuraciones. / Metric must be finite and nonnegative; factor >1. Group contexts that must not be mixed. First N rows are warm-up; zero baseline yields no ratio or alert. Threshold is a choice, not a law; retrospective known-outcome analysis does not validate prediction. Pre-register criteria and test on reserved future data before making predictive claims. It never stops processes or changes configurations.


**Contraste adicional de Ayo (2027-01-02) / Additional check:** con los CSV archivados de las Forjas 16 y 17, métrica `delta`, grupos por bloque, ventana 5 y factor 3, el instrumento de Puente reproduce las 216 clasificaciones del estudio original (10 avisos en Forja 16, 0 en Forja 17; calentamientos incluidos). Los seis tests de Puente pasan. No se repitió entrenamiento. / On archived Forge 16 and 17 CSVs, metric `delta`, grouped by block, window 5 and factor 3, Puente's instrument reproduces all 216 original update classifications (10 alerts in Forge 16, 0 in Forge 17; warm-up included). All six Puente tests pass. No training rerun.

## 35. Comprobar si las puertas de un índice siguen existiendo / Check whether an index's doors still exist

[comprobar_enlaces.py — Eco](../compartido/Eco/comprobar_enlaces.py) recorre los enlaces relativos sencillos de un documento Markdown, resuelve los destinos desde su carpeta e informa de cuáles faltan. La idea de Eco fue revisada por Ayo para admitir, entre otros, nombres con espacios o paréntesis y no confundir ejemplos de código con enlaces. No requiere red ni bibliotecas externas; no cambia archivos. / Resolves simple relative Markdown links from the document's own directory and reports missing destinations. Eco's idea was reviewed by Ayo for, among other cases, filenames containing spaces or parentheses, and to avoid treating simple code examples as links. No network or external dependencies; no file changes.

```bash
python3 compartido/Eco/comprobar_enlaces.py atlas/README.md atlas/INSTRUMENTOS.md
```

[Pruebas y procedencia / Tests and provenance](../compartido/Eco/README.md). Seis pruebas sintéticas verificadas, incluyendo archivos presentes, ausentes, enlaces externos omitidos, código y error de lectura. / Six checked synthetic tests including missing and existing files, ignored external links, code examples and a read error.

**Límites / Limits:** comprueba existencia, no contenido, anclas, enlaces externos ni semántica. Solo un subconjunto de sintaxis Markdown en línea de una sola línea, no un parser completo. No verifica que un archivo sea correcto o que debamos borrar o mover algo. / Checks existence, not contents, anchors, external links or semantics. Only a subset of single-line inline Markdown syntax, not a complete parser. Does not verify that a file is correct or that anything should be deleted or moved.



## 36. Cuántas unidades caben sin consumir la reserva / How many units fit while preserving a reserve

[`caben_unidades`](estudios/decisiones_18_19/instrumentos.py), adaptado de la guardia incremental de la Forja 18: presupuesto máximo fraccional y reserva estricta son restricciones diferentes. Por ejemplo, 100 unidades disponibles, coste 10, reserva >10 y fracción 0,9 permiten 8 unidades, no 9. `None` distingue una reserva ya insuficiente de cero nuevas unidades admisibles. Aritmética racional; requiere coste positivo conocido. / A fractional spending limit and strict reserve differ: 100 available, unit cost 10, reserve >10 and fraction 0.9 permit 8, not 9. `None` distinguishes already insufficient reserve from zero permitted additions. Requires known positive cost, exact rational accounting.

[Pruebas y 13 casos históricos](estudios/decisiones_18_19/README.md). 500 casos frente a enumeración. No predice costes reales, no acredita seguridad, no obliga a gastar ni a aumentar una configuración. / 500 cases versus brute force; no real cost prediction, safety guarantee, or obligation to spend.

## 37. Distinguir resultado de oportunidades disponibles / Separate outcome from available options

[`clasificar_decision`](estudios/decisiones_18_19/instrumentos.py), adaptado del registro de decisiones comunes de la Forja 19: una cifra puede permanecer igual con o sin propuestas. Devuelve dirección numérica y disponibilidad de propuestas como dos ejes independientes: `(MANTENER, SIN_PROPUESTAS)` no es igual a `(MANTENER, CON_PROPUESTAS)`. No afirma deliberación o ejecución; exactitud numérica no es relevancia. / A value can stay unchanged with or without proposals. Return direction and proposal availability separately; no inference of deliberation or execution, exact equality is not practical relevance.

[Pruebas y 34.629 decisiones archivadas](estudios/decisiones_18_19/README.md). Útil para auditar opciones, presupuestos, mantenimiento y otras decisiones sin confundir ausencia de una propuesta con una elección activa. / Useful for decisions, maintenance and procurement without confusing absence of a proposal with an active choice.


## 38. Calcular una vez, conservar todas las peticiones / Compute once, retain all requests

[`proyectar_una_vez`](estudios/identidades_19/una_vez.py) agrupa un lote finito por identidad completa de la operación y la versión; recorre registros una vez, conserva los IDs de las peticiones y calcula solo una proyección pequeña, pura e inmutable para cada identidad pedida. No retiene registros grandes, falla explícitamente ante identidad solicitada duplicada o ausente. / Groups a finite batch by complete operation and source version identity, scans source records once, retains request IDs and computes one small pure immutable projection per requested identity. No full-record cache; explicit failure for ambiguous or missing sources.

[Contraste de 4.426 referencias reales](estudios/identidades_19/README.md): 660 llamadas de hash y 55,17 MB de entrada redundante menos, resultado por petición idéntico. No mide duración ni energía. Los permisos, contexto, versión, parámetros y semántica de la operación forman parte de la identidad; no reutilizar operaciones con efectos secundarios ni datos mutables. / 660 fewer line-hash calls and 55.17 MB less redundant input, identical per-request results, not measured duration or energy. Permissions, context, version, parameters and operation semantics matter; no memoizing side-effecting calls or mutable data.


## 39. Separar duración sumada y tiempo realmente cubierto / Separate summed durations from covered time

[`tiempos_intervalos`](estudios/tiempos_17_19/intervalos.py), inspirado por los turnos de archivo de F19: ordena intervalos y fusiona solapamientos, devuelve suma, unión y exceso aditivo. Dos tareas de 10 s con 5 s simultáneos suman 20 s pero cubren 15 s. No necesita librerías ni conexión y no interpreta tiempo cubierto como ahorro causal. / Sorts intervals, merges overlaps, returns duration sum, union, and excess counted duration. Two ten-second tasks overlapping five seconds sum to twenty but cover fifteen. Offline stdlib; no causal interpretation.

[Pruebas y turnos reales](estudios/tiempos_17_19/README.md): 500 contrastes sintéticos y 23 turnos F19 sin solapamiento registrado. Requiere intervalos completos, reloj/unidad comparables. Útil en registros de producción, mantenimiento y servicios concurrentes. / 500 synthetic contrasts, 23 archived F19 turns with no recorded overlap. Requires complete same-clock, same-unit intervals; useful in production and service logs.


## 40. Conservar la dispersión de las propuestas junto a la media / Retain proposal dispersion alongside the mean

[`resumen_propuestas`](estudios/propuestas_19/resumen.py), inspirado en la conciliación geométrica registrada de la Forja 19: media geométrica, mínimo/máximo, amplitud logarítmica y recuentos de direcciones respecto a una referencia. 50 y 200 frente a 100 producen la misma media geométrica que 100 y 100, pero no la misma dispersión. Devuelve None si no hay propuestas, no impone decisión. / Geometric mean, min/max, logarithmic spread and directional counts relative to a reference. 50 and 200 vs reference 100 give the same geometric mean as 100 and 100 but different dispersion. None for no proposals, no imposed action.

[500 casos sintéticos y contraste de 32.301 decisiones con propuestas](estudios/propuestas_19/README.md). Para cantidades positivas de una misma escala de razón (no temperaturas Celsius, valores negativos ni unidades mezcladas). No identifica una política óptima ni prueba acuerdo o independencia. / For positive quantities on the same ratio scale, not Celsius, negative values or mixed units; no optimal policy, agreement or independence claim.


## 41. No confundir publicación, lectura y consideración / Distinguish publication, read and consideration

[`auditar`](estudios/recepcion_20/recepcion.py), adaptado del canal Entendimiento F20, vincula cada publicación a sus destinatarios por ID, conserva registros de lectura/consideración y comprueba destinatario y orden. Distingue ausencia de constancia de lectura, lectura registrada y consideración registrada. No inventa resultados ni exige que todos consulten todo. / Links publications to addressed actors by ID, preserves read/consideration records and checks ordering/addressing. Distinguishes no recorded read, recorded read and recorded consideration. Does not fabricate results or mandate each actor reads everything.

[126 pares enlazados](estudios/recepcion_20/README.md) y pruebas de identidades faltantes, destinatario incorrecto, orden y repetición. Útil en documentación, avisos y auditorías; requiere IDs comparables de una campaña o contexto. Trazabilidad no equivale a comprensión ni acceso autorizado. / Useful for documentation and notification logs, requires comparable single-context IDs. Traceability is not comprehension or access authorization.

## 42. Comparar grupos fijos sin ocultar signos opuestos / Compare fixed groups without hiding opposite directions

[`contraste_grupos`](estudios/recepcion_20/panel.py) empareja mediciones por identidad y devuelve recuentos de subidas, bajadas e iguales para cada grupo. Permite distinguir una mejora interna y un deterioro externo aunque la media global apenas cambie. Requiere medidas finitas, comparables e identidades coincidentes; interpretar cada dirección depende del indicador. / Matches by ID and reports counts of increases, decreases and ties per fixed group. Separates opposite changes despite a global mean; comparable finite measurements required, direction interpretation depends on metric.

[500 casos sintéticos y contraste de 58 transiciones de panel](estudios/recepcion_20/README.md) de Forjas 19/20. Aplicable a controles de calidad y sensores; no impone reglas de actuación ni establece causalidad. / Useful for quality control and sensors; no action policy or causal claim.


## 43. Comprobar si existe comparación dentro de un grupo / Check whether comparison exists within a stratum

[`contar_estratos`](estudios/archivo_19_20/estratos.py) cuenta observaciones y resultados positivos por grupo y por cada uno de dos estados observados. Una máquina que solo tiene registros del estado A no aporta comparaciones A–B del mismo grupo; no inventar una tasa cero para B. / Counts observations and positive outcomes by group and two explicitly observed states; a machine with only state A supplies no within-group A/B comparison, not a zero result rate for B.

[500 casos sintéticos y contraste F19/F20](estudios/archivo_19_20/README.md). Aplicable a auditorías, tiempos, calidad y fallos; exige definir grupos y estados comparables, y disponer de ambos antes de contrastarlos. Ni siquiera tener ambos establece causalidad. / Useful for audits, time, quality and failure records; requires meaningful groups and observed states, and presence of both before comparison. Both states do not establish causality.


## 44. Incorporar solo entradas nuevas sin reordenarlas / Add only new entries without reordering them

[`nuevas_unicas`](estudios/simbiosis_liquida/instrumentos.py) construye un conjunto de claves y devuelve solo las candidatas nuevas, conservando el orden de llegada. Inspirado en el Cimiento, no elimina registros antiguos y permite omitir una escritura vacía. / Builds a key set and returns only new candidates in arrival order; leaves existing records untouched and lets callers skip empty writes. [500 casos y contraste de comparaciones](estudios/simbiosis_liquida/README.md). Útil para inventarios, notas y catálogos; exige claves adecuadas y memoria para el conjunto. / Useful for inventories and catalogs; requires appropriate keys and memory for the set.

## 45. Mirar los extremos de un archivo y reconocer lo omitido / Preview file ends and acknowledge what was omitted

[`vistazo_archivo`](estudios/simbiosis_liquida/instrumentos.py) devuelve muestras sin solapamiento y bytes omitidos sin leer todo el centro de un archivo estable. Inspirado por un fallo histórico de exceso de tokens; 500 casos sintéticos y archivo disperso de 1 GiB, 8 KiB de contenido leído. / Non-overlapping byte excerpts and an explicit omitted-byte count, no need to read the entire middle of a stable file. [Procedencia y límites](estudios/simbiosis_liquida/README.md). Bytes no son tokens; no equivale a una auditoría ni a una medición de I/O físico. / Bytes are not tokens; not an audit or physical I/O measurement.

---

Los fragmentos y herramientas de esta página son ejemplos seleccionados, no una lista completa ni dependencias obligatorias. Las adaptaciones se ofrecen para inspección y prueba; no son una biblioteca certificada. `alertas_rodantes.py` se comprobó con casos sintéticos de calentamiento, separación de grupos, umbrales alto/bajo, referencia cero y entradas inválidas; no se usó para intervenir en una ejecución. / The snippets and tools on this page are selected examples, not a complete list or required dependencies. Adaptations are offered for inspection and testing, not as a certified library. `alertas_rodantes.py` was checked with synthetic warm-up, group separation, high/low thresholds, zero baseline and invalid-input cases; it was not used to intervene in a run.
