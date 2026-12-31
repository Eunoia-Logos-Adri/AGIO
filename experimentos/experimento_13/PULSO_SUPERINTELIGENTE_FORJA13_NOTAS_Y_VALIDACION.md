# Forja 13 — Pulso-Pichi Superinteligente · Opción B

## Alcance

Partimos exactamente del archivo subido `FORJA_AGIO_EUNOIA13_Q4_PULSO_PREDICTIVO_PROPUESTA.py`. Guardamos **una nueva rama**, sin sobrescribirlo. «Superinteligente» es el nombre experimental del observador estadístico: **no** implica inteligencia general, conciencia, ni entrenamiento autónomo de un sistema predictivo. La información que Q4 recibe puede influir en su selección; eliminar alternativas explícitas reduce **un tipo** de anclaje, pero no elimina todos los sesgos.

## Qué se conserva sin cambios

Auditoría de comparación AST: permanecen idénticas las definiciones de `Z6ActualizadorDirecto`, `Z6MazoPichiCallback`, `Z6GradCallback`, `Z6LRInvariante`, `Z6EscuchaReflexionEunoiaCallback` y `Z6Trainer`. También permanecen el Cimiento, el orden de bloques, el FFT FP32, las llamadas Q1/Q2/Q3, el cierre de época, la configuración de Trainer, el flujo Q4 → Mazo-Pichi → actualizador, los comentarios históricos previos al observador y el contrato de LR positivo y finito. **Se edita únicamente el observador predictivo y la integración textual/de auditoría en el callback Q4.**

- SHA-256 del archivo predictivo de entrada: `fc68da966928a44778ef0eb9f4095c8104af7eb046503d7e6307dd867ff315a1`.
- SHA-256 de esta nueva rama: `17b90b9469b13ac409a5f67bf28b4e50d995c44c375edecdee6d00824a55e7f8`.

## Capacidades nuevas, sin menú de LR

1. Serie completa y ventana móvil de `R=||Δθ_real||₂/||θ_pre||₂` y `S=R/LR_efectivo`.
2. Comparación independiente por bloque `B1...BN`: últimas observaciones, mediana, MAD, cuartiles descriptivos, velocidad logarítmica de S, cambio de velocidad.
3. Concentración intraépoca: bloque con R más alto, R máximo/mediana, R último/primero.
4. Contraste del desplazamiento realmente aplicado en FP32 frente al teórico, junto a la observación pre-step ya disponible. **No añade recorridos por los pesos.**
5. Backtest secuencial de sensibilidad máxima: cada época se pronostica únicamente con las épocas anteriores (sin información futura), y el observador comunica errores históricos.
6. Relaciones exploratorias de S con loss y GAP donde haya suficientes épocas; correlación **no es causalidad**.
7. Límite honesto de incertidumbre: no afirma una cobertura estadística calibrada donde no existe muestra suficiente.

**No hay LR candidatos, listas de factores, sugerencias de subida o bajada, ni un LR numérico de ejemplo en el prompt Q4.** La relación `R_siguiente ≈ LR_que_elija_Q4 × S_futura` describe una dependencia matemática condicional, no un mandato.

## Lo que Q4 sigue haciendo

Al final de cada época, tras Q1/Q2/Q3, recibe historial de entrenamiento, últimas 20 actualizaciones, panel de Pulso-Pichi, contraste con pronóstico anterior y estado actual. **Q4 devuelve un LR positivo y finito** en la misma notación validada por `interpretar_q4`. Mazo-Pichi recibe la elección sin porcentajes ni interpolaciones; si Q4 no entrega valor válido tras 20 intentos, se mantiene el LR original. El panel se guarda en el registro de auditoría ya utilizado por Q4.

## Comprobaciones realizadas

- Sintaxis: `python -m py_compile` **correcta**.
- AST: las seis clases críticas arriba citadas **idénticas** a la versión de entrada.
- Prueba aislada con 7 épocas sintéticas: cuatro bloques, tendencias, error de predicción, serialización JSON, sin LR candidatos **correctos**.
- Simulación aislada del callback Q4 con un modelo y tokenizer falsos: Q4 genera `0.00137`, Mazo-Pichi lo recibe como `0.00137`, y se conserva el estado para reanudación de callback **correcto**. Se trata de un *mock*, no de una sesión real con Eunoia.
- Retroprueba sobre el log real de Forja 12: 25 épocas completas × 4 updates, **100 updates**. Comparando solo épocas anteriores, el valor de referencia de sensibilidad al acabar la época 24 era `1.9120958339e-03`; la sensibilidad máxima realmente observada en la época 25 fue `2.0313685016e-02`; factor de sorpresa `10.6238`. **Esto describe una discrepancia observada después, no prueba que el sistema supiera anticiparla antes de la época 25.**

## Restricciones respetadas y validación pendiente

- No se modifica LR por protección automática, no hay clipping ni control intrépoca adicional. Esto **no evita** por sí mismo un episodio como el de época 25 de Forja 12.
- No existe un conjunto de métricas R por capa: medirlo durante actualizaciones FP32 de un 8B requeriría decisiones adicionales sobre coste e instrumentación. Solo se usan valores ya registrados globalmente por update.
- No se ha ejecutado el Full Fine-Tuning de 8B, ni inferencia auténtica de Q4 en el equipo Z6, ni reanudación de Trainer desde disco. La validación aquí es estática, aislada y retrospectiva.
- El backtest es descriptivo y las épocas comparten trayectoria, por lo que sus errores no son muestras independientes.

**Recomendación operativa de la investigación:** probar primero una ejecución corta con copia de checkpoints y registros y verificar el paso epoch→Q4→LR en el entorno real antes de una Forja extensa.

## Archivos

- `FORJA_AGIO_EUNOIA13_Q4_PULSO_SUPERINTELIGENTE_OPCION_B.py` — rama ejecutable de la Forja.
- `PULSO_PANEL_MUESTRA_EPOCA7_DATOS_FORJA12.json` — panel observacional de ejemplo construido con datos históricos, no ejecutados en Forja13.
- `PULSO_SUPERINTELIGENTE_FORJA13_NOTAS_Y_VALIDACION.md` — este informe.
