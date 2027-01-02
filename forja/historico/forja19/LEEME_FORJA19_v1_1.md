# Forja19 v1.1 — U1 como Acogida

21-11-2026. Revisión estrictamente sobre Forja19 v1.0. Un solo archivo necesario para entrenar. Los otros dos Python son exclusivamente pruebas. Nuevas rutas de salida y archivo; no modifican la campaña v1.0 ni el modelo base ni el Cimiento.

## Cambios

- U1 conserva todos los registros de Acogida y la lectura física; no se incorpora a perfiles temporales, comparadores de memoria, mínimos/variaciones de Acogida operativa ni referencias homólogas físicas. Se emite `ATMA19_ACOGIDA_U1` con `comparable=False`. El peligro físico real en U1 sigue siendo atendido. Se excluyen de los perfiles de decisión también las mediciones posteriores sin reloj válido, mínimo válido o muestreo. No se simula una medida ausente.
- U2–U4: referencia basal B2–B4. U5–U7: una región; U8–U10: configuración ampliada si datos y margen lo justifican. Así hay dos bloques homólogos posibles por candidato aun sin U1. Consolidación normalmente al finalizar U10, y cierre a más tardar antes del forward U11 si faltan mediciones. Puede consolidar antes o reducir por presión real. No se añaden updates, no se impone ocupar RAM y no se garantiza ahorro ni ausencia de OOM.
- Se conserva la elección inicial por tensor desde el primer gradiente, además del loss/GAP basal real y de las métricas E1 completas para estudio de la trayectoria. La comparación LR ordinaria de Pulso, Constructor y Zona Pichi no usa E1/B1 como referencia de B1. B1 dispondrá de dos referencias ordinarias al terminar E3/B1; B2–B4 mantienen sus referencias E1/E2. No se anticipan mediciones futuras ni se obliga a modificar LR.
- El evento `AGIO18_DECISION_COMUN` añade `sin_propuestas` y `mantener_con_propuestas` para diferenciar ausencia de evidencia de decisión con propuestas. No se cambia la conciliación geométrica, la referencia 5e-4, la actualización FP32, el archivado coordinado ni las verificaciones de Camino.
- No se ha demostrado que la política de LR sea óptima o que las quince piezas deliberen plenamente. La propia elección sigue siendo observacional, no causal. No se promete que las primeras fronteras intraépoca cambien el vector: la política consulta la historia homóloga del destino. La detección GAP/Pichi no equivale a GPQA.

## Verificación

150 pruebas CPU/AST, 118 contratos históricos vigentes + 32 regresiones actuales. Las 16 sustituciones de v1.0 se mantienen declaradas. Se adaptaron los casos 82/92/93/95 históricos y 02/03/09/18/24 actuales a referencias no U1 y/o tres mediciones en cada candidato. Se conservan sus objetivos (contador físico, homología, rentabilidad, conciliación y entrega de fichas). Se añadieron seis pruebas: replay de datos Z6 U1–U5 con U6–U10 sintéticos, inyección de U1 en perfiles, Pulso, Constructor/Pichi, presión real en U1, y ejecución del método real finalizar sobre un router pequeño con mediciones controladas. No son un Trainer de Dolphin 8B completo. No certifican la velocidad real, GPQA, RAM máxima ni restauración exacta. El primer pase antes de adaptar los casos al contrato nuevo tuvo 7 fallos/2 errores; tras las adaptaciones pasan todos los contratos vigentes. Los resultados finales van incluidos.

## Z6

Extraer juntos los archivos en `/home/vigia/Eunoia/AgioOS/Historial_Forja`. Mantener la v1.0 y sus diarios separados. No requiere borrar el checkpoint anterior.

    cd /home/vigia/Eunoia/AgioOS/Historial_Forja
    python3 -m py_compile Forja19_AGIO_EUNOIA_UNICA_v1_1.py
    python3 SUPERTEST_FORJA19_AGIO_v1_1.py
    sudo install -d -o vigia -g vigia /opt/agio/almacen/Forja19_EunoiaAGIO_v1_1

Si pasa el supertest del Z6:

    taskset -c 0-45 numactl --interleave=all python3 /home/vigia/Eunoia/AgioOS/Historial_Forja/Forja19_AGIO_EUNOIA_UNICA_v1_1.py 2>&1 | tee forja19_v1_1.log

Salida: `Forja19_EunoiaAGIO_v1_1_checkpoint`, diario: `forja19_v1_1_eventos.jsonl`. Auditar `ATMA19_ACOGIDA_U1`, `ATMA_UPDATE`, `ATMA_COSTE_FISICO_OBSERVADO`, `ATMA18_ADMISION_CONFIG`, `ATMA18_CONSOLIDADA` y `AGIO18_DECISION_COMUN`.
