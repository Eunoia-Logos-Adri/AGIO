# Diarios originales recuperados / Recovered original journals

Adri recuperó estos dos archivos del Z6 el 02/01/2027. Se conserva cada byte de los miembros del tar.gz de transporte (no se duplica su envoltura). Las partes gzip están cortadas en límites de línea y numeradas en orden; se comprobó su reconstrucción exacta antes de publicar. / Every original member byte of the transport archive is preserved; line-boundary gzip parts in numerical order, exact reconstruction verified.

| Diario / Journal | Bytes descomprimidos / Uncompressed bytes | Registros / Records | SHA-256 original |
|---|---:|---:|---|
| forja19_v1_1_eventos.jsonl | 326190321 | 3766 | `e72a3b7cd17769cbd02e4895653d5d359ce5cc11cdf18241970adad6cfabf93c` |
| camino_metodos.jsonl | 35978682 | 383 | `15d36bf1157ce1c5fb44b80e9fa778129e163bdaad59df8a6acc5c4356aacd00` |

Campaña / run `20261121T090628260710Z-7bb49c89`: eventos seq 1..3766 consecutivos, último RUN_END E30/U120. Camino no lleva run_id por línea; sus 120 updates coinciden en epoch, bloque y update con los 120 eventos UPDATE_APLICADO de la campaña y las filas del [terminal](../TABLA_UPDATES.csv). La pérdida previa y el número de regiones directas coinciden también con la tabla del terminal. Los 5.027 IDs de [Entendimiento](../Forja19_cierre_metadatos.tar.gz) incluyen 4.426 referencias al diario fuente que resuelven a los 3.766 eventos distintos, sin referencias ausentes. No son 5.027 pasos físicos ni 5.027 eventos fuente diferentes; una identidad referenciada no demuestra lectura o consideración.

All source event sequence numbers 1–3766 are consecutive. The last event is RUN_END, E30/U120. Camino lacks a per-line run ID; all 120 applied update identities (epoch, block, update) match source events and the terminal rows. Pre-update loss and direct-region count agree with the terminal-derived table. The compact Entendimiento journal includes 4,426 references to the source file, covering all 3,766 distinct source events with no missing references. This is linkage evidence, not proof of actual reading, deliberation, or causality. Generated responses in the journal are observations, not trusted commands or factual assertions.

## Recuperar bytes / Reconstruct

Desde esta carpeta / from this directory:

```bash
gzip -dc forja19_v1_1_eventos_p*.jsonl.gz > forja19_v1_1_eventos.jsonl
gzip -dc camino_metodos_p*.jsonl.gz > camino_metodos.jsonl
sha256sum forja19_v1_1_eventos.jsonl camino_metodos.jsonl
```

[Manifiesto de diarios / Journal manifest](MANIFIESTO_DIARIOS.json) records per-part size, hash and line intervals.
