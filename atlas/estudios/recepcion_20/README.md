# Publicar, consultar y considerar; observar grupos que divergen — Forjas 19 y 20 (CC0)

## Español

### 1. No confundir disponibilidad con constancia de lectura

La [Forja 20](../../../experimentos/experimento_20/) añade [EntendimientoAGIO20](../../../forja/historico/forja20/Forja20_AGIO_EUNOIA_v2_SIMPLIFICADA_05_CORREGIDA_ARRANQUE.py#L1697-L1768), con registros independientes para lectura identificada y consideración. Una publicación puede ofrecerse a varias capacidades; una llamada de consulta devuelve un registro accesible, no necesariamente el contenido íntegro de un diario fuente. Se contrastaron los canales compactos originales de F19 y F20, con hashes e IDs consecutivos verificados. Las nuevas trazas no se presuponen en versiones anteriores.

| Observación registrada | F19 | F20 |
|---|---:|---:|
| Publicaciones CONOCIMIENTO_COMPARTIDO | 1.020 | 1.110 |
| Pares publicación/destinatario ofrecidos | 8.820 | 10.260 |
| Pares con lectura explícita de la nueva interfaz | 0 | 126 |
| Pares con consideración explícita | 0 | 126 |

Todos los 126 pares de F20 se vinculan a una publicación dirigida a ese destinatario, con ID publicación < ID lectura < ID consideración, sin duplicados. 36 publicaciones distintas. Todas las consideraciones se etiquetaron **INCONCLUSO**, no como éxito probado. Todos los registros de consulta indican histórico=False. Elector, Constructor, Pulso y Camino anotan 30 pares cada uno; Descubridor 6. El resto de pares carece de constancia de lectura por esta interfaz, no es evidencia de que no fueran consultados por otras rutas; tampoco es una cuota de participación incumplida. La fuente registra llamadas explícitas a esos cuatro destinatarios y una ruta condicional a Descubridor: no prueba elección espontánea ni deliberación humana o neuronal.

Ejemplo E1: publicación ID 159 de Camino dirigida a las 16 capacidades, tema RESULTADO_LR_FISICO_CONTRASTADO20, Elector registra lectura 160 y consideración 161. A lo largo de 30 épocas, ese tema se ofrece a 480 pares y constan 120 lecturas (cuatro piezas por época). No se inventan los 360 restantes. Primer episodio de pregunta: E21, IDs 3721 pregunta Testigos, 3722 lectura del episodio ID 3710 por Descubridor, 3723 consideración INCONCLUSO y 3724 respuesta vinculada. Hay seis preguntas con respuesta enlazada (E21,23,25,26,28,30) frente a ninguna de ese tipo en el canal F19.

[Instrumento `auditar`](recepcion.py): dado un lote de publicaciones, lecturas y consideraciones, conserva la identidad del par destinatario/publicación y los IDs de las etapas. Valida orden, destinatario y antecedentes; distingue falta de registro, lectura registrada y consideración registrada sin penalizar ni completar ausencia. Apto para registros de tareas, notificaciones, evidencias o documentación en otros proyectos. Requiere un diario de una sola campaña/mismo contexto con IDs comparables de eventos; no mide comprensión ni autoriza acceso, ni exige porcentajes de lectura. [126 enlaces comprobados](lecturas_y_consideraciones.csv) y [resultado](resultado.json).

### 2. Un fenómeno anterior se vuelve observable como pregunta

Ambas Forjas tienen 30 paneles `TESTIGOS_LOSS` con cuatro testigos internos y cuatro externos designados (igualdad de nombres y número de tokens comprobada en cada par de épocas; identidad literal no verificada nuevamente). Se compararon 29 transiciones adyacentes por campaña. Criterio retrospectivo de oposición unánime: los cuatro internos bajan su loss y los cuatro externos suben, o al revés. No es un umbral de seguridad o causalidad.

- F19: 11 transiciones con internos mejorando y externos empeorando (E19–25 y E27–30).
- F20: 6 (E21,23,25,26,28,30), todas del mismo sentido. Coinciden exactamente con los seis eventos `TESTIGOS20_DIVERGENCIA_BIDIRECCIONAL` y las seis preguntas registradas. El sentido inverso no aparece con este criterio.
- Ejemplo F20 E21, seq 2458→2584: cambios internos medios −0,015065 nats y externos +0,003142 nats; cuatro diferencias individuales negativas internas y cuatro positivas externas. Evento de divergencia seq 2585, luego consulta/respuesta en Entendimiento. No se repitió entrenamiento.
- En ambas campañas el promedio externo E30 es menor que E1 (F19 3,329787 frente a 3,377562; F20 3,330195 frente a 3,377562): el deterioro local de algunos intervalos no implica deterioro total. Estos testigos fijos no prueban generalización amplia ni exactitud GPQA.

La F20 no crea la divergencia: la registra explícitamente allí donde un patrón similar ya era calculable en F19. No se atribuye la diferencia de frecuencia de 11→6 a esa instrumentación ni a una sola política. [58 transiciones comparadas](contraste_panel.csv).

[Instrumento `contraste_grupos`](panel.py): coteja mediciones por identidad y conserva cuántas suben, bajan o quedan iguales en cada grupo; no necesita reducir todos los indicadores a una media. Requiere grupos fijos, mediciones finitas y comparables; la interpretación de mejorar/empeorar depende del indicador. Puede usarse para sensores, controles de calidad y costes internos/externos, sin decidir qué grupo tiene autoridad.

## English

**Publication vs recorded consultation.** F19 records 1,020 shared publications and 8,820 addressed publication/reader pairs, with no records of the later explicit read/consideration event types. F20 records 1,110 publications and 10,260 addressed pairs. Exactly 126 read and 126 consideration records match by publication ID and actor in chronological order across 36 distinct publications; all labels INCONCLUSO. Elector, Constructor, Pulso and Camino each register 30, Descubridor six. The other pairs lack recorded reads through this interface, not proof of no access, no obligation to read every publication. The archived source explicitly schedules four actors and conditionally a fifth, not independent spontaneous deliberation. Six Testigos questions receive linked Descubridor responses at E21,23,25,26,28,30. The compact record is not necessarily a full raw-event read.

The reusable audit helper keeps publication, read and consideration records separate by identity, validates chronology/addressing and rejects nonexistent or future evidence. It does not infer comprehension, authorize access or penalize unrecorded actions.

**A pattern becomes explicitly observed.** Comparing 29 adjacent transitions for each campaign across the same named four internal and four external fixed loss witnesses: F19 shows 11 transitions where every internal loss drops and every external loss rises; F20 shows six, exactly matching its six recorded divergence events and resulting questions. Neither campaign shows the reverse under this strict criterion. F20's E21 internal mean loss change was −0.015065, external +0.003142 nats; source divergence seq 2585. Whole-campaign E1→E30 external mean nevertheless falls in both. These are local fixed-witness measurements, not causal evidence or GPQA accuracy. Names and token counts are matched; exact token identity was not reverified. A change in triggering/recording does not cause or necessarily reduce the pattern.

The second helper reports upward, downward and equal comparisons separately for fixed measurement groups by ID. It avoids erasing opposition via a global mean; use it for comparable quantities, not a policy of authority or action. Tested in 500 generated cases against direct per-ID counts.

## Reproducción / Reproduction

From repository root:

```bash
python atlas/estudios/recepcion_20/test_recepcion.py
python atlas/estudios/recepcion_20/test_panel.py
python atlas/estudios/recepcion_20/analizar.py
python atlas/estudios/recepcion_20/contrastar_panel.py
```

[Audit results](resultado.json) · [Link pairs](lecturas_y_consideraciones.csv) · [Panel CSV](contraste_panel.csv). Standard library; verifies original decoded files' SHA-256 and event counts. No historical code executed, no models, no training or network.
