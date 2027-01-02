# Forja 19 — v1.1 (21–23/11/2026)

**30 épocas completas, 120 updates y cierre ordinario**, seguido de 30 evaluaciones GPQA. El terminal registra 23 checkpoints archivados al cierre. Se recuperó el canal compacto Entendimiento de 5.027 registros consecutivos y RUN_END. Tras recuperar los diarios originales del Z6, quedan conservados también 3.766 eventos fuente consecutivos y 383 registros de Camino, con 120 updates cotejados entre ambos y el terminal.

## Ejecución / Run

- [Ficha de ejecución / Run sheet](FICHA_EJECUCION.md)
- [Terminal y GPQA originales / Original terminal and GPQA reports](logsenygpqaparaAyoepochsforja19.txt)
- [Tabla de 120 updates](TABLA_UPDATES.csv) y [30 evaluaciones GPQA](TABLA_GPQA.csv): vistas derivadas del terminal con números de línea. No son las predicciones por pregunta ni el diario de eventos original.
- [Fuente y pruebas históricas / Historical source and tests](../../forja/historico/forja19/). El programa de entrenamiento es un solo archivo; los otros dos Python son pruebas.
- [Informe de cierre textual](auditoria_cierre/Informe_Cierre_Forja19_AGIO_Eunoia.txt) y [JSON](auditoria_cierre/Informe_Cierre_Forja19_AGIO_Eunoia.json): copias exactas de miembros presentes en ambos paquetes; no son dos auditorías independientes.
- [Diarios fuente y Camino (partes gzip)](diarios/README.md): 362.169.003 bytes originales reconstruibles; 4.426 referencias de Entendimiento a los 3.766 eventos fuente, todas localizadas.
- [Metadatos originales de cierre](Forja19_cierre_metadatos.tar.gz): acogida, contrato, ideas, estado y Entendimiento (5.027 registros, U120 ID 5003 → seq fuente 3746, RUN_END ID 5027 → seq fuente 3766). Las referencias no contienen necesariamente los datos completos de los eventos.
- [Manifiesto SHA-256](MANIFIESTO.json), incluye inventario y huellas de todos los miembros ZIP.

## Debates y transición a Forja20 / Debates and transition to Forge20

- [Ideas ATMA y Carry/Pichi](planes_forja20/AGIO_ideas_ATMA_y_Carry_Pichi19.txt), [pista Carry/BOS](planes_forja20/AGIO_pista_Carry_BOS_E6_E7_E9_E10.txt) y [cuaderno vivo de ideas](planes_forja20/ideas_mejoras_para_ayudar_a_Eunoia_Forja20%2831%29.txt): observaciones, lecturas progresivas y propuestas, **no** código de entrenamiento ejecutado en F19/F20.
- [Paquete de auditoría y puente](planes_forja20/Paquete_Auditoria_Y_Puente_AGIO_F20.zip), [edición portátil](planes_forja20/Paquete_Auditoria_Y_Puente_AGIO_F20_PORTATIL.zip): cinco miembros de siete son idénticos entre ambos; se conservan las dos versiones porque LEEME y prueba del puente difieren. Incluyen informe, auditor offline y prototipo candidato, no los datos de entrenamiento íntegros.
- [Carry/GAP y regreso Pichi](planes_forja20/AGIO20_Carry_GAP_Regreso_Pichi_Auditoria.zip): auditor de lectura, sensor candidato y prueba, no una política F20 ejecutada.

El terminal conserva resultados de testigos generativos, incluidas afirmaciones erróneas y comandos sugeridos por el modelo: son observaciones, no hechos ni instrucciones recomendadas. La documentación anterior de otros experimentos sigue siendo histórica. Los tres ZIP pasaron comprobación CRC; se conservaron tal cual. No se repitió entrenamiento ni se ejecutaron scripts históricos.

## English

**30 completed epochs, 120 updates, normal campaign completion**, followed by 30 GPQA evaluations. Terminal reports 23 archived checkpoints. The recovered closure metadata contains the compact Entendimiento channel with 5,027 consecutive IDs and RUN_END (ID 5027, source seq 3766); the subsequently recovered source event journal contains 3,766 consecutive records and Camino contains 383 records; all 4,426 compact channel references to the source journal resolve to an event. The 120 applied updates match between source, Camino and terminal. The compact CSV tables above are derived from terminal output and retain source line numbers; they do not replace raw per-question predictions or event records. Discussions and three ZIP packages are exploratory records and candidates for Forge20, not evidence that Forge20 ran. Both audit ZIP variants are retained; five members match exactly and the test and readme differ. All 14 initially received originals and the two recovered original journals are reconstructible byte for byte, verified against the manifests; no historical programs were run.
