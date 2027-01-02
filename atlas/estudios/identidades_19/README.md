# Una operación por identidad, varias referencias conservadas — CC0

## Español

La [Forja 19](../../../experimentos/experimento_19/) separó el diario fuente (326.190.321 bytes, 3.766 eventos) del canal compacto Entendimiento (1.977.615 bytes, 5.027 registros). Separar no significa que el canal sustituya al diario ni que cada referencia sea una lectura. Contrastamos las referencias explícitas al diario de esa campaña: 4.426 referencias a 3.766 identidades distintas, 3.106 citadas una vez y 660 dos veces. Las otras 601 entradas no tienen una referencia a ese archivo y no se descartan ni se mezclan en la comparación.

**Experimento reproducible de lectura/proyección**, no entrenamiento: para cada referencia, obtener el SHA-256 de la línea original completa (incluidos separadores). En una única pasada del archivo comprimido se compararon dos cálculos: repetir el hash por cada referencia, o calcularlo una vez por identidad y devolver el mismo resultado compacto a las peticiones que comparten esa identidad. Clave exacta: (run_id, archivo, SHA-256 del archivo original, seq, operación). Se conservaron todos los IDs de las peticiones.

| Trabajo de proyección | Por referencia | Por identidad |
|---|---:|---:|
| Llamadas de hash por línea (sin el hash de auditoría del archivo, común) | 4.426 | 3.766 |
| Bytes lógicos entregados al hash de línea | 381.356.690 | 326.190.321 |
| Resultados vinculados a ID de petición | 4.426 | 4.426 |

Los 4.426 hashes por petición son idénticos entre ambas rutas. La diferencia es 660 operaciones (14,91%) y 55.166.369 bytes de entrada (14,47%); **54.004.018 bytes** corresponden a los 120 registros `UPDATE_APLICADO` referidos dos veces. No es una medición de lectura de disco, RAM, duración o energía del Z6: ambas rutas de este contraste comparten la misma lectura de los datos y la misma comprobación del hash del archivo. Se mide el trabajo redundante entregado a una operación determinista, no cuánto ahorró el entrenamiento histórico ni cuánto ahorraría cualquier otra operación. La referencia no demuestra que se haya consultado o comprendido la información.

[`proyectar_una_vez`](una_vez.py) agrupa un lote finito por identidad completa y conserva cada ID de petición. Recorrer una sola vez los registros permite calcular **una proyección pequeña e inmutable** para cada identidad pedida; no guarda los registros grandes. Si falta un registro o hay identidad ambigua, no inventa resultados. No reutilizar entre versiones, operaciones, usuarios/permisos, parámetros o estados diferentes, ni operaciones con efectos secundarios.

Ejemplo cotidiano: cinco personas necesitan la misma suma de un inventario en una versión concreta. Se calcula una vez y se conservan cinco peticiones, no cinco copias completas del inventario. Si la versión cambia, es otra operación identificada. La utilidad aumenta cuando el cálculo es caro; para entradas pequeñas, agrupar también tiene coste.

## English

The [Forge 19 archive](../../../experimentos/experimento_19/) keeps its 326,190,321-byte source journal separate from its 1,977,615-byte compact channel. The 5,027 compact records include 4,426 explicit references to 3,766 source events: 3,106 cited once, 660 twice. The other 601 entries are outside this comparison, not discarded.

A reproducible, offline **projection experiment** compares computing a SHA-256 digest of the entire original source line for every reference versus once per full immutable identity and distributing the same small result to each request ID. It uses a single streaming read in both routes; the source audit hash is common and excluded from projection counts. All 4,426 result digests by request match. The reference-by-reference route calls the line hash 4,426 times and feeds it 381,356,690 bytes; the grouped route 3,766 times and 326,190,321 bytes. Difference: 660 calls (14.91%) and 55,166,369 logical input bytes (14.47%), including 54,004,018 bytes from 120 twice-referenced UPDATE_APLICADO events. This measures exact redundant input to a deterministic operation, not disk reads, elapsed time, memory, power or historical training savings.

[`proyectar_una_vez`](una_vez.py) groups a finite batch by complete identity, retains every request, scans records once, returns small immutable pure projections, and fails on duplicate or missing requested identities. Do not share results across distinct source versions, operation parameters, permissions, states or side-effecting calls. This idea is useful for inventory reports, repeated checks or identical offline queries, not a claim of novelty.

## Reproducción / Reproduction

From repository root:

```bash
python atlas/estudios/identidades_19/test_una_vez.py
python atlas/estudios/identidades_19/analizar.py
```

[Result](resultado.json) · [tests](test_una_vez.py). Verifies SHA-256 of both original records and result equality, including every selected request identity. Standard library only, no network, no training. Archived source SHA-256 and compact channel SHA-256 are pinned in the analysis. CC0.
