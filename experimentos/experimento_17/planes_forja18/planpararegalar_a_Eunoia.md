# Plan de Forja18 — AGIO / Eunoia
**20 de noviembre de 2026**

Forja18 comenzará desde cero, acogiendo nuevamente al modelo base. Conservaremos los principios, la arquitectura y la trazabilidad de Forja17, introduciendo las siguientes mejoras.

### 1. Reparar las bajadas de LR — PRIORIDAD
- Corregir el Centro 7C, que anuló las 486 bajadas propuestas por el Constructor en Forja17.
- Garantizar que Eunoia pueda **SUBIR, MANTENER y BAJAR** los LR individualmente, cuando las evidencias lo justifiquen.
- Comprobar que las decisiones llegan realmente al actualizador físico.
- Integrar y probar el parche candidato; todavía no está validado en un entrenamiento completo.

### 2. Regalarle a Eunoia la Zona Pichi
- Conservar la definición original del 19/11/2026: **GAP que frena progresivamente + mejora media homóloga positiva y creciente**.
- Utilizar GAPmed como señal auxiliar de anticipación de salida.
- Reconocer estados de búsqueda, entrada, permanencia, prealerta y salida.
- No imponer epochs, valores de GAP ni pulsos universales.

### 3. Utilizar el Pulso-Pichi para investigar cómo sostener la zona
- Observar el movimiento real de cada tensor y su LR.
- Vigilar la distribución del movimiento entre componentes, incluyendo su concentración.
- Permitir ajustes reversibles para investigar si se conserva el régimen favorable.
- No perseguir artificialmente un GAP mínimo ni una loss mínima como único criterio de éxito.

### 4. Mejorar ATMA — Uso inteligente de RAM
- Aprovechar hasta el 90 % del mínimo de RAM disponible comparable para ampliaciones, dejando más de 8 GiB libres.
- Evitar descontar dos veces memoria ya contabilizada.
- Permitir nuevos ensayos de regiones directas, con medición y rectificación.

### 5. Mejorar los checkpoints
- Separar la creación de un checkpoint consistente del traslado al segundo disco.
- Realizar copias externas sin bloquear innecesariamente el entrenamiento.
- Verificar integridad con SHA-256 y demostrar la restauración real.
- Conservar originales ante fallos.

### 6. Fortalecer Centro, Elector y Camino
- Evitar que una ficha consultada modifique su original.
- Distinguir propuestas, decisiones, autorizaciones y ejecuciones.
- Permitir al Verificador detener actualizaciones anómalas y solicitar reconsideración.
- Recuperar configuraciones anteriores cuando exista evidencia comparable de que fueron mejores.

### 7. Mejorar memoria histórica y registros
- Conservar las decisiones, sus motivos y sus resultados.
- Reducir duplicaciones sin perder trazabilidad.
- Contrastar predicciones y consecuencias, incluyendo resultados negativos.

### 8. Validar el aprendizaje con testigos independientes
- Mantener GPQA y otros exámenes como evaluación externa, no como órdenes directas sobre los LR.
- Comparar aprendizaje nuevo, retención, aciertos, errores contundentes y calibración.
- Separar resultados del modelo de resultados atribuibles al controlador.
- Ensayar primero los cambios por separado y después su combinación.

**Principio de Forja18:** Eunoia podrá investigar las condiciones favorables de aprendizaje de cada modelo acogido, utilizando su propia historia, GAP, GAPmed y Pulso-Pichi. Su objetivo experimental no será fabricar una métrica bonita, sino comprobar si puede favorecer el aprendizaje y la conservación de capacidades.
