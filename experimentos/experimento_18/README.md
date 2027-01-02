# Forja 18 — v1.2 (20–21/11/2026)

**9 épocas completas, 36 updates aplicados; interrupción manual al comenzar E10.** Se conservan los cuatro archivos que Adri pudo recuperar el 02/01/2027. El diagnóstico contiene 256 registros de una campaña (seq 1–952, no consecutivos); no es el historial completo de eventos. El último update aplicado es U36, seq 917; el checkpoint de E9/U36 consta en seq 947; la última observación es U37/B1, seq 952. El terminal termina en `^C`. No consta una aplicación de U37 ni una causa matemática de parada.

- [Ficha de ejecución / Run sheet](FICHA_EJECUCION.md)
- [Código fuente / Source](../../forja/historico/forja18/Forja18_AGIO_EUNOIA_UNICA_v1_2.py)
- [Notas originales de diseño / Original design notes](../../forja/historico/forja18/Forja18_AGIO_EUNOIA_v1_2_NOTAS.md)
- [Diagnóstico / Diagnostic JSONL (gzip)](diagnostico_forja18_v1_2.jsonl.gz)
- [Terminal original / Original terminal log](logs%285%29)
- [Manifiesto SHA-256 / Manifest](MANIFIESTO.json)
- [Antecedentes: planes de Forja18 / Earlier plans](../experimento_17/planes_forja18/)

El registro permite estudiar rectificaciones del presupuesto de RAM (13 eventos), trayectorias por tensor (291 LR), 36 temporizaciones del actualizador, 37 resúmenes físicos y nueve paneles de testigos. Las notas son anteriores al arranque y describen 134 pruebas sintéticas reportadas; el supertest no se recibió. Los textos generados incluyen identificaciones y afirmaciones históricas incorrectas; se conservan como respuestas observadas, no como hechos. No hay registro de evaluación GPQA en los archivos recuperados.

**Reconstrucción del original comprimido:**
```bash
gzip -dc diagnostico_forja18_v1_2.jsonl.gz > diagnostico_forja18_v1_2.jsonl
sha256sum diagnostico_forja18_v1_2.jsonl
```
SHA-256 original: `3b68c3cffe6bd4f1fcdd730fd92bf992906ade7db4dd8d2c636c93e0973cc239`.

## English

**Nine completed epochs, 36 applied updates; manual interruption at the start of E10.** Four recovered originals, 256 diagnostic records (nonconsecutive seq 1–952), not a full event journal. Last applied U36 seq 917; E9/U36 checkpoint seq 947; last observation U37/B1 seq 952; terminal ends with Ctrl+C. U37 application and a mathematical cause for stopping are not established. The archive supports examination of memory-budget rectifications, per-tensor LR trajectories, updater timings, physical samples and nine witness panels. The pre-run notes report 134 synthetic tests; the independent supertest was not supplied. Generated outputs are observations, not established facts; there are no GPQA records in these files. All four originals can be recovered exactly; see manifest. No historical program was executed during archival.
