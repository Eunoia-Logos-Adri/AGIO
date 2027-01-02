# Forja 20 — diarios originales / Original journals

Se conserva cada byte de los dos diarios, divididos en partes gzip en límites de línea. Reconstrucción exacta verificada, sin ejecutar el programa de entrenamiento. El manifiesto de miembros se conserva en [MANIFIESTO.json](../MANIFIESTO.json).

| Diario | Bytes originales | Registros | SHA-256 |
| --- | ---: | ---: | --- |
| forja20_v2_eventos.jsonl | 401036366 | 3739 | `dfe088eee217bb7a6b7783e6bd2b0aa50ebc6584dbbc937bf32e805e1df14295` |
| camino_metodos.jsonl | 93200889 | 728 | `b243436e78bb4b82d9a3ac92ac83836dbaecfc24a5b0fdd2b5e3ef15d7fee22a` |

Los 120 updates aplicados coinciden por época, bloque y update entre diario fuente y Camino; las 120 pérdidas previas coinciden con el terminal. Camino no lleva run_id por línea. El canal compacto está en [metadatos y Entendimiento](../Forja20_metadatos_y_entendimiento.tar.gz); 4.399 referencias al diario fuente localizadas, 3.739 seq distintas. No se infiere que una referencia sea una lectura ni que una lectura se convierta en aprendizaje. Generated responses are recorded observations, not trusted facts or recommended commands.

Each original journal is split at line boundaries; exact decompressed byte reconstruction verified. All 120 update identities match source/Camino and all 120 pre-update loss values match the terminal. Camino lacks per-line run ID. 4,399 source references resolve to the 3,739 source events. The compact channel does not substitute full source payloads.

## Reconstrucción / Reconstruction

```bash
gzip -dc forja20_v2_eventos_p*.jsonl.gz > forja20_v2_eventos.jsonl
gzip -dc camino_metodos_p*.jsonl.gz > camino_metodos.jsonl
sha256sum forja20_v2_eventos.jsonl camino_metodos.jsonl
```
