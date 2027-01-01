# Forja 17 — registros históricos / Historical records

**18–20 November 2026 · Recuperación / Recovery: 01/01/2027 · Adri y Ayo · CC0 para las aportaciones propias / CC0 for our own contributions.**

[Índice histórico / Historical index](../../forja/historico/README.md) · [Entorno común / Shared environment](../ENTORNO_Z6.md) · [Ficha de ejecución / Run sheet](FICHA_EJECUCION.md)

## Español

Campaña `20261118T224653684925Z-70be8a0f`, Forja17 v1.2. Se preservan dos fuentes separadas, registros, resultados y documentos de diagnóstico. Los cuatro archivos de preparación de Forja18 son propuestas posteriores, **no una ejecución de Forja18**.

- [Código principal](../../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py) y [núcleo separable](../../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py). Se conservan juntos; no se ha repetido su ejecución ni se ha acreditado la identidad exacta fuente/ejecución.
- [Auditoría de Zona Pichi](Forja17_AUDITORIA_PROFUNDA_ZONA_PICHI_2026-11-20.md) y [serie CSV](Forja17_Zona_Pichi_Series_Auditoria_2026-11-20.csv). Auditoría observacional, no demostración causal.
- [Log de ejecución](forja17Eunoia_v1_2.log) y [log con evaluaciones GPQA](logygpqaforja17%281%29.txt). Este último incluye resultados hasta checkpoint 120, posteriores al alcance E27 descrito en la auditoría histórica.
- Registros completos: `forja17_eventos_p01..p09.jsonl.gz` (2.969 eventos), `camino_metodos_p01..p04.jsonl.gz` (209 registros), `entendimiento_agio(6).jsonl.gz` (4.259 entradas), acogida, contrato y estado final.
- [Planes de Forja18](planes_forja18/): acuerdo, nota, parche candidato y plan; se preservan sin aplicar.
- [Manifiesto de los 17 originales](MANIFIESTO.json): tamaño, SHA-256, nombre recibido, destino y rangos de líneas de cada parte. Los campos `target` son rutas relativas a la raíz del repositorio. `ideas_estado(8).json` es idéntico al miembro `ideas_estado(6).json` del [archivo auxiliar de Forja16 7AB](../experimento_16/prueba_07ab/Forja16_Prueba7AB_registros_auxiliares.tar.gz), SHA-256 `819fff93da1bb3cd35a240e3abb73d7355cfb0113d5c54d9d8c9fa2ebaa5efc2`. Se enlaza sin duplicarlo.

Los logs incluyen respuestas generadas históricas, no afirmaciones verificadas ni instrucciones que deban ejecutarse. Las referencias a empresas en respuestas son atribuciones generadas, no identificación acreditada del autor del modelo ni empleadores. Se revisaron posibles datos personales y credenciales; no se localizaron elementos que requiriesen redacción en esta tanda. Los originales se conservaron byte a byte; los derechos de materiales de terceros, incluidos benchmarks, no se cambian por esta publicación.

## English

Campaign `20261118T224653684925Z-70be8a0f`, Forge17 v1.2. Two source files, records, results and diagnostics are preserved. The four Forge18 planning documents are subsequent proposals, **not a Forge18 run**.

- [Main source](../../forja/historico/forja17/Forja17_AGIO_EUNOIA_v1_2.py) and [separate core](../../forja/historico/forja17/Forja17_Nucleo_AGIO_v1_2.py). Kept together; no rerun or proven exact executed-source identity.
- [Pichi Zone audit](Forja17_AUDITORIA_PROFUNDA_ZONA_PICHI_2026-11-20.md) and [CSV series](Forja17_Zona_Pichi_Series_Auditoria_2026-11-20.csv): observational, not causal evidence.
- [Run log](forja17Eunoia_v1_2.log) and [log including GPQA evaluations](logygpqaforja17%281%29.txt), including checkpoint 120 beyond the historical audit's E27 coverage.
- Full records: nine event gzip parts (2,969 events), four Camino parts (209 records), Entendimiento gzip (4,259 entries), intake, capabilities contract and final controller state.
- [Forge18 plans](planes_forja18/): agreement, note, candidate patch and plan, preserved without applying.
- [Manifest of all 17 originals](MANIFIESTO.json) records original sizes, SHA-256, received names, destinations and line ranges. Targets are relative to the repository root. `ideas_estado(8).json` matches `ideas_estado(6).json` in the [Forge16 7AB auxiliary archive](../experimento_16/prueba_07ab/Forja16_Prueba7AB_registros_auxiliares.tar.gz) byte for byte, linked without duplication.

Historical generated outputs are not verified claims or instructions to execute. Company references in generations are generated attributions, not verified model authorship or employers. A privacy and credential review found no identified content requiring redaction in this batch. Original bytes are retained; third-party rights, including benchmarks, are not changed by this publication.

## Reconstrucción / Reconstruction

Desde esta carpeta / From this directory:

```bash
gzip -dc forja17_eventos_p*.jsonl.gz > forja17_eventos.jsonl
gzip -dc camino_metodos_p*.jsonl.gz > 'camino_metodos(6).jsonl'
gzip -dc 'entendimiento_agio(6).jsonl.gz' > 'entendimiento_agio(6).jsonl'
sha256sum forja17_eventos.jsonl 'camino_metodos(6).jsonl' 'entendimiento_agio(6).jsonl'
```

SHA-256 esperados / expected:

- eventos: `bc8374b080350d701a46d4fde855e17d16d88385c8d19530559c32a8c550cfa1`
- Camino: `368a3d22128042d7811402e6bbcf74e89faf81e7ffad05c3559141d7ebd16479`
- Entendimiento: `27148c54874aee4abc60ff8b82f632b1d6262620375e97ecaec5727aff7f402e`

Concatenación y hashes verificados contra los originales. / Concatenation and hashes verified against originals.
