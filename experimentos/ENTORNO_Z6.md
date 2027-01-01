# Z6 — Ficha común del entorno experimental / Shared experimental environment

01/01/2027 · Adri y Ayo · CC0 1.0, en la medida permitida por la ley / to the extent permitted by law.

Esta ficha reúne referencias compartidas para facilitar la comparación entre campañas. No pretende certificar una configuración idéntica en todas ellas. Los registros de cada ejecución prevalecen frente a la referencia común; un dato desconocido no se sustituye por una suposición.

This sheet brings common references together to make campaigns easier to compare. It does not certify identical configurations across all runs. Each run's records take precedence over this common reference; an unknown is not replaced by an assumption.

## Hardware

| Elemento / Item | Referencia común / Shared reference | Procedencia / Provenance |
|---|---|---|
| CPU | 2 × Intel Xeon Platinum 8260 (Cascade Lake-SP), 24 núcleos físicos por socket / physical cores per socket, 48 total, 96 CPU lógicas / logical CPUs | Protocolo del 10/10/2026 y README histórico / protocol and historical README |
| RAM | 192 GB nominales / nominal; módulos de 16 GB, 2400 MHz según Adri / 16 GB modules, 2400 MHz per Adri | Adri, 01/01/2027; capacidad visible histórica / historical visible capacity: ~187 GiB |
| Almacenamiento / Storage | SSD M.2, 1 TB | Adri, 01/01/2027 |
| NUMA | 2 nodos / nodes; intercalado de memoria habitual / usual memory interleaving | Protocolo histórico / historical protocol |
| Modelo de referencia / Reference model | Dolphin 3.0 Llama 3.1 8B, FP32 | Registros históricos y Adri / historical records and Adri; confirmar modelo y huella por campaña / confirm model and hash per run |

## Configuración de ejecución / Execution configuration

| Elemento / Item | Referencia / Reference |
|---|---|
| Afinidad / Affinity | Habitualmente / typically `taskset -c 0-45` (46 núcleos físicos distintos en la topología documentada / distinct physical cores in the documented topology). |
| NUMA | Habitualmente / typically `numactl --interleave=all`. |
| Hilos / Threads | 46 en el protocolo histórico; confirmar hilos intra/interoperación efectivos de cada ejecución / 46 in the historical protocol; confirm thread settings per run. |
| Frecuencia / Frequency | El protocolo de 10/10/2026 documentaba 1700 MHz. Adri señala 1500 MHz como límite habitual en la etapa posterior. La frecuencia configurada no equivale a frecuencia efectiva medida. / The protocol dated 2026-10-10 recorded 1700 MHz. Adri reports 1500 MHz as the usual cap in the later stage. A configured cap is not a measurement of effective frequency. |
| Memoria / Memory | Transparent Huge Pages (THP) de 2 MiB en el protocolo histórico; verificar su uso físico, no inferirlo solo de la configuración. / 2 MiB THP in the historical protocol; verify actual use rather than infer it from configuration alone. |
| Dispositivo / Device | Las primeras campañas se realizaron en CPU; distinguir en campañas posteriores las operaciones CPU y los contrastes GPU si los hubiera. / Early campaigns ran on CPU; distinguish CPU operations and GPU comparisons, if any, in later campaigns. |

## Entorno de software histórico / Historical software environment

El apéndice del [README histórico](../README-historico.md#L260) conserva una captura con Ubuntu 24.04.3 LTS, Python 3.10.20, PyTorch 2.10.0+cpu, Transformers 5.5.3, Datasets 4.8.4, PEFT 0.18.1 y psutil 7.2.2. Es una observación histórica, no una lista de requisitos ni una garantía de que esas versiones se usaron en todas las Forjas.

The appendix of the [historical README](../README-historico.md#L260) preserves a snapshot of Ubuntu 24.04.3 LTS, Python 3.10.20, PyTorch 2.10.0+cpu, Transformers 5.5.3, Datasets 4.8.4, PEFT 0.18.1 and psutil 7.2.2. It is a historical observation, not a requirements list or proof that these versions were used in every Forge.

El [protocolo de arranque del experimento 10](experimento_10/PROTOCOLO_ARRANQUE.TXT) explica la afinidad, NUMA, páginas grandes, mediciones y decisiones de esa etapa. Consérvese como documento histórico, no como una orden a ejecutar en otra máquina. / The [Experiment 10 startup protocol](experimento_10/PROTOCOLO_ARRANQUE.TXT) describes affinity, NUMA, huge pages, measurements and choices at that stage. Treat it as historical documentation, not commands to run blindly on another machine.

## Datos mínimos de cada campaña / Minimum per-run information

Cuando estén disponibles, conservar estos datos junto a la referencia común. Las ausencias se declaran como desconocidas y pueden rectificarse al recuperar nueva evidencia.

When available, preserve these fields alongside the common reference. Missing information is marked unknown and can be corrected when new evidence is recovered.

- Identificador, fecha, fuente y SHA-256; distinguir el archivo archivado de la fuente ejecutada. / Run ID, date, source and SHA-256; distinguish archived source from executed source.
- Modelo base, huella del modelo y del Cimiento/dataset; disponibilidad del material exacto, incluidas limitaciones de privacidad. / Base model and its hash, dataset/Foundation hash and exact material availability, including privacy limitations.
- Semilla o semillas, versiones de software, recursos y excepciones al entorno común. / Seed(s), software versions, resources and exceptions to the shared environment.
- Geometría de bloques (activos, padding, longitud física), batch, LR o vector de LR y método de actualización. / Block geometry (active, padding, physical length), batch, LR or LR vector and update method.
- **Fallo o límite observado / Observed failure or limit:** época, update y evento donde consta; valores previos y posteriores, tipo de testigo y resultado medido. Distinguir primera observación de causa o inicio exacto no acreditados. / Epoch, update and event where recorded; preceding and subsequent measurements, witness type and observed result. Distinguish first observation from unestablished cause or exact onset.
- Enlace al registro, su huella, y alcance de lo que puede reproducirse; no prometer que el mismo fallo ocurrirá. / Link to the record, its hash and reproduction scope; do not promise the same failure will occur.

Ejemplo de evidencia ya disponible: [Forja 16, prueba 7C2](experimento_16/prueba_07c2/), con deterioro observado en E22, registros de eventos y reconstrucción verificable. / Example of available evidence: [Forge 16, trial 7C2](experimento_16/prueba_07c2/), with degradation observed at E22, event records and verifiable reconstruction.

## Procedencia / Provenance

Datos físicos aportados por Adri el 01/01/2027, contrastados con el apéndice del README histórico y el protocolo de octubre por Ayo. La propuesta de facilitar la comparación de fallos procede de una aportación de la comunidad r/LLMDevs recibida ese día. Esta ficha no modifica registros antiguos, no certifica condiciones ausentes, ni impone una configuración a otros sistemas.

Physical details provided by Adri on 2027-01-01, checked against the historical README appendix and October protocol by Ayo. The suggestion to make failures easier to compare came from a contribution in the r/LLMDevs community that day. This sheet changes no historical records, certifies no missing conditions, and imposes no configuration on other systems.
