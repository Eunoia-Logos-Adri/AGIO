# Simbiosis Líquida: conservar sin repetir / Preserve without repeating

CC0 · Ayo y Adri · 2027-01-02. Dos adaptaciones independientes, solo Python estándar. / Two independent adaptations, Python standard library only.

## Español

El archivo [Simbiosis_Liquida.py](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/Simbiosis_Liquida.py) de esta instantánea contiene únicamente `into the dataset`. El material histórico está realmente en [el Cimiento](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L1990-L1993). Allí hay fragmentos separados por otras notas y conversaciones. No es una copia ejecutable certificada del programa.

### A. Evitar repeticiones sin reordenar lo ya conservado

La función histórica `actualizar_bloque_principios_en_archivo` [líneas 2473–2500](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L2473-L2500) construye un conjunto de claves de las líneas existentes y añade las nuevas solo si su clave no está presente; actualiza el conjunto conforme añade. El original usa `strip()` como identidad y no evita la reescritura cuando llegan exclusivamente duplicados.

La adaptación [nuevas_unicas](instrumentos.py) devuelve exclusivamente las primeras ocurrencias nuevas, mantiene orden y no modifica las entradas ni el archivo. Quien llama puede omitir el guardado si la lista está vacía. No elimina duplicados antiguos. Clave exacta por defecto; normalización explícita si se necesita.

Ejemplo: inventario de 10.000 identificadores, 1.000 solicitudes repetidas del último. En el ensayo sintético con claves de hash distinto, un recorrido lineal realizó 10.000.000 comparaciones de igualdad frente a 1.000 del conjunto (además de construirlo y calcular hashes). No son tiempos, ni ahorro medido de una Forja. Construir un conjunto también consume memoria; el peor caso con colisiones puede ser más costoso. No sirve para fusionar registros con significados diferentes solamente porque comparten nombre.

### B. Consultar una parte pequeña sin cargar todo el documento

El [14 de marzo de 2026](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L4540-L4542), Adri anotó que Simbiosis Líquida se paró por exceso de tokens tras varias consultas. El [15 de marzo](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L4583-L4589) anotó que se simplificó el script y la guía pasó fuera del programa. Es un testimonio histórico; no hay aquí una traza del fallo, cifra exacta de tokens ni medición controlada de la solución.

La adaptación [vistazo_archivo](instrumentos.py) no reconstruye esa revisión: propone una operación útil para cualquier archivo estable de disco. Lee como máximo los bytes solicitados del inicio y final, sin solaparlos, y devuelve el número exacto de bytes omitidos. Para un archivo de 1 GiB, con 4 KiB al principio y 4 KiB al final, el ensayo leyó 8.192 bytes de contenido y omitió 1.073.733.632. No es una medición de lecturas físicas del disco, tiempo o energía. Utiliza el tamaño del archivo y desplazamiento, no necesita leer el centro.

Los bytes no son tokens; en una aplicación de lenguaje deben contarse los tokens del mensaje final completo con su tokenizador y reservar espacio de salida antes de enviarlo. Las fronteras de bytes pueden cortar caracteres UTF-8 o líneas; son muestras, no texto continuo ni prueba de ausencia de información en la parte omitida. No utilizar para huellas de integridad, auditoría completa, archivos virtuales o archivos que se modifican simultáneamente. No obtiene permisos adicionales ni ejecuta comandos.

### Comprobación

Desde esta carpeta: `python3 test_instrumentos.py`. 500 casos deterministas de incorporación y 500 de vistas contra una referencia que lee todo el archivo, además de entradas inválidas, archivo disperso de 1 GiB y ensayo de comparaciones. Se ejecutaron solo estos instrumentos nuevos, no la Simbiosis histórica. El archivo temporal se borra al salir.

## English

The [Simbiosis_Liquida.py placeholder](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/Simbiosis_Liquida.py) says only `into the dataset`; the [Foundation](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L1990-L1993) contains historical fragments separated by other notes and discussions. It is not a certified runnable copy.

**A. Ordered addition without duplicates.** The [historical function](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L2473-L2500) builds a set of stripped existing lines and updates it with each new line. [nuevas_unicas](instrumentos.py) returns only newly encountered keys, preserving arrival order and leaving prior records untouched. The caller can skip a write when nothing is new. Exact identity by default, explicit normalization if desired; no merging based on names alone. In a synthetic inventory of 10,000 distinct hash keys with 1,000 repeated requests for the last, linear list membership performed 10,000,000 equality comparisons versus 1,000 with a set, plus construction and hashing. Not measured Forge acceleration; sets use memory and collisions matter.

**B. Inspect a small part instead of reading everything.** On [March 14, 2026](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L4540-L4542), Adri reported a token-overflow interruption after several queries; on [March 15](https://github.com/Eunoia-Logos-Adri/AGIO/blob/18b68fbac6f02e11adb8431312404cca96ad21b8/cimiento/AGIO-CIMIENTO-dataset.txt#L4583-L4589), he recorded simplifying the script and moving the guide outside it. Historical account, not a measured failure trace. [vistazo_archivo](instrumentos.py) is a new bounded file-preview adaptation, not a reconstruction of that fix. A stable 1 GiB sparse-file test requested 4 KiB front and 4 KiB back: 8,192 content bytes returned, 1,073,733,632 explicitly omitted. This does not measure physical disk reads, time or energy. Byte limits are not token limits: count the actual serialized prompt with the appropriate tokenizer and reserve output space. Excerpts may split UTF-8 characters or lines; the missing center remains unknown. Not an integrity check, complete audit, tool-execution mechanism or concurrent-file snapshot.

**Tests:** `python3 test_instrumentos.py` from this directory. 500 deterministic cases for each function, extra invalid-input cases, sparse 1 GiB file and equality comparison demonstration. Only new standalone instruments were run, not the historical program.
