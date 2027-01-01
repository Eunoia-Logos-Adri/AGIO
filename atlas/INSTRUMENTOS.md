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

---

Los cuatro fragmentos Python de esta página se probaron con datos pequeños el 01/01/2027: archivo por fragmentos, firma estable y rechazo de NaN, lectura del pico RSS y transiciones con ID ausentes. El lector Linux se prueba con campos simulados y una muestra del sistema actual; no se repitió ningún entrenamiento. Estos instrumentos son ejemplos, no una lista completa ni dependencias obligatorias. Los fragmentos adaptados se ofrecen para inspección y prueba; no son una biblioteca certificada. Puede haber otros instrumentos aún más pequeños y útiles en el código, los registros y las anotaciones históricas que esperan ser encontrados. / The four Python excerpts on this page were checked with small fixtures on 2027-01-01: chunked file hash, stable signature and NaN rejection, peak RSS reading and transitions with missing IDs. The Linux reader is tested with fixture fields and a sample from the current system; no training was rerun. These tools are examples, not a complete list or required dependencies. Adapted snippets are offered for inspection and testing, not as a certified library. Other, even smaller or more useful instruments may await discovery in the code, logs and historical notes.
