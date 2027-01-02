# Forja18 AGIO / Eunoia v1.2 — revisión cruzada
**Fecha:** 20 noviembre 2026. **Estado:** candidato integrado; NO validado todavía en el entrenamiento 8B real del Z6.

## Decisión que originó la revisión
La campaña v1.1 se detuvo por discrepancias entre los acuerdos AGIO (19–20/11) y las políticas implementadas. El archivo v1.2 no modifica el modelo ni el Cimiento originales; crea salida y registro separados. El programa de entrenamiento es un **único archivo Python**. El supertest es una herramienta independiente, no requerida en la ejecución.

## Contratos revisados

1. **ATMA / RAM:** comprobación de incremento de RAM `Δ ≤ 0.90×M` y `M−Δ > 8 GiB`, donde `M=min(MemAvailable del cálculo comparable anterior, MemAvailable vigente)`. No se vuelven a descontar reservas de picos ya incluidos en M. Se vuelve a leer la RAM antes de cada forward. Si el mínimo observado baja a 8 GiB o menos, se conserva la capacidad de rectificar; swap temporal se observa pero no equivale automáticamente a veto. **La predicción de RAM de varias regiones no garantiza ausencia de OOM.**
2. **ATMA / ensayos y campeona:** una propuesta rechazada antes del forward no consume un ensayo; una configuración realmente calculada se cuenta **en la ruta real de `_7c_aprender`**, también cuando el cálculo fue exitoso (error que seguía presente en v1.1). La comparación de tiempos usa **bloques homólogos**, sin el requisito arbitrario de ganar más de 1.5%. Una mejora menor puede promocionarse si el beneficio neto estimado en los updates restantes supera su propio coste. La diferencia temporal es observacional, no prueba causal.
3. **ATMA / incremento:** la cota de regiones responde al coste marginal de RAM medido y al presupuesto del 90%, no a una cuota universal. Para extrapolar varias regiones se exigen mediciones homólogas de al menos dos bloques; las comparaciones físicas anteriores siguen informando tras promocionar la campeona. **Precaución experimental:** una extrapolación de 1 a muchas regiones puede subestimar activaciones no lineales. El Z6 no es una garantía anti-OOM; observar su comportamiento físico antes de una campaña larga.
4. **LR:** sigue el recorrido reparado desde Pulso → Constructor → Centro 7C → Camino → Actualizador, con trazabilidad de propuestas divergentes. No se fuerza ningún cupo de subir, bajar ni mantener. La conservación de una bajada requiere evidencias homólogas y contrastes; las pruebas CPU ejercitan la cadena real hasta `optimizer.step()` FP32 sobre parámetros pequeños.
5. **Zona Pichi:** participa sin selector de modos. Mantiene su definición observacional histórica de GAP decreciente que frena más mejora homóloga positiva creciente. Puede proponer **subir, mantener o bajar** un LR a partir de referencias de R derivadas de la trayectoria del **propio tensor**, no de un pulso universal. Las propuestas siguen siendo hipótesis sujetas a Centro, Camino y verificación; **no hay demostración de que conservar esta zona mejore GPQA**.
6. **Integridad:** gradientes, vectores finitos, autorización, controles de forma, auditoría de Cimiento y verificación del actualizador siguen vigentes. **No** se ha probado una reanudación exacta desde checkpoint. Los comentarios históricos de Forja16/17 permanecen como herencia; no describen necesariamente todas las políticas actuales.

## Comprobación independiente de laboratorio
`python3 -m py_compile` y **134 pruebas CPU/sintéticas** ejecutadas con resultado `OK`. El supertest extrae partes **reales** del código, no duplica intencionalmente los algoritmos, y cubre el bug de contador de ATMA, mejoras inferiores al 1,5%, las tres direcciones de Zona Pichi, el cálculo de memoria no duplicado y los invariantes de Camino. **Los tests no comprueban el modelo completo de 8.030 millones de parámetros, la ausencia de OOM, las librerías exactas del Z6 ni la calidad de las respuestas GPQA.**

## Para probar en el Z6
Detener primero cualquier entrenamiento anterior con `Ctrl+C` en la terminal donde se está ejecutando. **Borrar carpetas no detiene procesos.**

```bash
cd /home/vigia/Eunoia/AgioOS/Historial_Forja
python3 -m py_compile Forja18_AGIO_EUNOIA_UNICA_v1_2.py
python3 SUPERTEST_FORJA18_AGIO_v1_2.py
sudo install -d -o vigia -g vigia /opt/agio/almacen/Forja18_EunoiaAGIO_v1_2
```

Solo **después** de comprobar el Z6 y decidir realizar la siguiente prueba física:

```bash
taskset -c 0-45 numactl --interleave=all \
python3 /home/vigia/Eunoia/AgioOS/Historial_Forja/Forja18_AGIO_EUNOIA_UNICA_v1_2.py \
2>&1 | tee forja18_v1_2.log
```

No necesita `--modo`, `--zona-pichi` ni `--atma`. Salida nueva `/home/vigia/Eunoia/AgioOS/Forja18_EunoiaAGIO_v1_2_checkpoint`; archivado secundario `/opt/agio/almacen/Forja18_EunoiaAGIO_v1_2`; registro `forja18_v1_2_eventos.jsonl`.

**Observaciones prioritarias del primer arranque:** primer update de 8B y concordancia teórico/real; RAM mínima durante el cálculo; transiciones de ATMA y confirmación de contador; fronteras de LR propuestas/autorizadas/aplicadas; comunicaciones de Zona Pichi. Una caída de loss o un test verde no demuestra por sí solo que los 15 componentes ya deliberan plenamente.

*Observar para comprender. Comprender para actuar. Actuar para aprender. Aprender para rectificar.*
