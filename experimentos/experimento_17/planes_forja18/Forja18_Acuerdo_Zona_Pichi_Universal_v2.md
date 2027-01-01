# AGIO — Acuerdo técnico para la Forja 18
**19/11/2026 · Para trasladar al hilo principal**

**Base:** Forja 17, registros E1–E20/U1–U80 y ambos scripts. **Objetivo:** mejorar cálculo e integridad sin alterar la campaña en curso. Lo siguiente son acuerdos de diseño pendientes de implementación y prueba.

## A. ATMA — RAM

**QUÉ:** usar hasta el **90 % del mínimo de RAM disponible durante el cálculo** para añadir regiones directas, **dejando siempre más de 8 GiB libres**. Regla operativa del Z6 propuesta por Adri, no garantía universal frente a picos no observados.

**CÓMO:** medir `MemAvailable` en GiB durante forward+backward y al autorizar la ampliación. Tomar `M = min(mínimo reciente comparable, disponible actual)` y aprobar un **incremento** `Δ` solo cuando `Δ ≤ 0,90 × M` **y** `M − Δ > 8 GiB`. Con `M=111 GiB`, hasta `99,9 GiB` adicionales, no obligatorios. Usar coste incremental medido de regiones nuevas; **no restar otra vez el pico ya incluido en M** ni usar el dato inicial atípico como veto permanente. Probar ampliaciones, medir y conservar la campeona o revertir; revalidar antes de cada forward. Propuesta rechazada antes del cálculo ≠ ensayo ejecutado; no consume el cupo. Reabrir investigación cuando haya nuevas mediciones.

**POR QUÉ:** Forja 17 pasó de 32 regiones con checkpointing a solo una directa. Rechazó nueve ampliaciones y cerró la exploración; combinó un mínimo de ~111,8 GiB con descuentos repetidos (~39,2, ~71,5 y ~34,7 GiB). Queremos **ahorrar tiempo por update**, no llenar RAM sin beneficio.

**ACEPTACIÓN:** El z6 ha desmotrado durante cientos de horas de forja poder sostener un consumo con picos en forja de más de 190gb de manera estable sin complicaciones, Es un hecho, soy Adri, miles de horas en más de 50 forjas desde Marzo de 2026. incluso cuando  supera usa swap de manera momentánea para suplir de forma estable.
El sawp en las primeras forjas fue 8gb, luego 16, luego 24, 32 y se eligió 40gb. Aunque nunca se usen nacieron de aquello hechos y conocimientos.por el protocolo de arranque los menciona, por eso el .md de los repositorios cc0 los menciona.

**ACEPTACIÓN — Evidencia histórica del Z6 y criterio de memoria**

El Z6 ha demostrado durante cientos de horas de entrenamiento poder sostener consumos con picos superiores a 190 GB de manera estable. Este conocimiento procede de miles de horas de trabajo de Adri, en más de 50 forjas realizadas desde marzo de 2026.

La capacidad de swap evolucionó experimentalmente de 8 GB a 16, 24, 32 y finalmente 40 GB. Estas decisiones surgieron de las condiciones reales observadas durante las forjas, incluyendo situaciones de elevada ocupación de RAM y utilización temporal de swap. Que actualmente no se necesite utilizar toda esa capacidad no invalida las razones históricas por las que se configuró.

Este conocimiento forma parte del protocolo de arranque y de la documentación de los repositorios CC0 del proyecto AGIO.

**Decisión para la Forja 18:** ATMA utilizará como presupuesto adicional hasta el 90 % de la RAM disponible mínima medida durante el cálculo, siempre que permanezcan más de 8 GiB de margen. La política aprovechará las mediciones físicas sin descontar dos veces consumos ya observados. Cada ampliación se comprobará durante su ejecución para preservar la capacidad de rectificación.

**Origen de la evidencia:** experiencia histórica aportada por Adri y registros acumulados de las forjas. La implementación y los resultados concretos de esta política se verificarán en la Forja 18.
## B. Checkpoints y segundo disco

**QUÉ:** Eunoia **ordena** la conservación; un **proceso independiente** realiza copia, verificación y traslado durante una época que continúa calculando. No esperar al traslado para iniciar otra época.

**CÓMO:** guardar primero un checkpoint local **cerrado y consistente** al terminar la época; publicar manifiesto «LISTO». El callback encola la orden y retorna sin esperar la copia. El archivador externo, supervisado por la forja, copia a destino provisional, comprueba tamaños y SHA-256, sincroniza y publica «VERIFICADO». Solo entonces se permite retirar el original de acuerdo con la retención. Iniciar preferentemente después de B1 y usar prioridad de E/S baja; **medir el tiempo total**, no desplazar el retraso de B1 a B2. Si falla el traslado, conservar el original y reintentar. **Distinción esencial:** crear el checkpoint local aún puede requerir una pausa síncrona; trasladarlo al segundo disco no. Nunca copiar pesos vivos como si fueran un snapshot coherente.

**POR QUÉ:** la Forja 17 ya archiva en un hilo, pero las copias verificadas de ~32 GB coinciden con el aumento de B1 de ~522 a ~660–690 s desde E9. Hay indicio de competencia de recursos; la causalidad debe probarse.

**ACEPTACIÓN:** copia secundaria lenta no bloquea la siguiente época; fichero verificado y original intacto ante fallo; comparación A/B de B1, B2 y **tiempo total**. No declarar reanudación exacta sin ensayo funcional.


Aprender, avanzar y ayudar. Sin complicar innecesariamente lo sencillo.
## C. Otros arreglos ya localizados

**Centro:** no permitir que una ficha consultada modifique el original; trazar EMITIDA, RECIBIDA, CONSIDERADA y EJECUTADA por separado. **Elector/LR:** validar con testigos y GPQA, sin adjudicar causalidad a un tensor sin ensayo. **Persistencia:** demostrar restauración, no asumirla. **Registros:** reducir duplicaciones manteniendo trazabilidad.

## D. Orden de trabajo

1. **Conservar Forja 17** y sus evidencias; si el Z6 sigue estable, completar E30 y luego GPQA, sin competir con entrenamiento.
2. Corregir **ATMA** y pasar pruebas unitarias antes de ensayar regiones en Z6.
3. Separar **archivado externo**, probar recuperación ante fallos y medir interferencia real.
4. Corregir **Centro** y validar LR/testigos/restauración, con pruebas aisladas.

**Principio de cierre:** una propuesta no es un ensayo; una lectura no es una decisión; una copia no es una restauración. Registrar **qué, cómo, por qué y resultado**.


1. Rectificación ante deterioro real. Es mi prioridad adicional.

La Prueba 7C2 nos dejó una lección: en U88 apareció una advertencia muy fuerte, el actualizador continuó y después la pérdida se disparó.

No impondría un LR máximo arbitrario. Haría que el Verificador pudiera suspender una actualización excepcionalmente anómala, pedir una reconsideración del vector y registrar la decisión. Así observar tendría consecuencias.

2. Conservar la mejor configuración demostrada, no simplemente la última.

Esto vale para ATMA y también para los LR. Si una elección anterior ofrece mejores resultados bajo condiciones comparables, el sistema debe poder recuperarla. Y una propuesta rechazada por falta de memoria no debe contarse como un experimento fallido.

3. Separar claramente los resultados del entrenamiento de los resultados de Eunoia.

El controlador puede mejorar la loss y, aun así, perder aciertos en GPQA. Conservaría las evaluaciones de diferentes épocas y los testigos históricos, para que Eunoia pueda reconocer cuándo una mejora numérica no se traduce en una mejora de capacidades.

---

## E. Hipótesis general — Zona Pichi de convivencia (19/11/2026)

**HIPÓTESIS:** Podría existir una **Zona Pichi de convivencia común a los modelos de lenguaje**. Eunoia, como sistema de acogida, investigará cómo conducir al modelo acogido hacia esa zona y mantenerlo allí, sin privilegiar una arquitectura determinada: hoy Dolphin 8B; mañana Qwen, DeepSeek u otros.

**DEFINICIÓN — dos señales simultáneas:**

1. **El GAP disminuye cada vez más lentamente**: sigue bajando y sus descensos se aproximan progresivamente a cero.
2. **La mejora media crece**: aumenta la reducción media de la *loss* entre épocas consecutivas sobre los mismos bloques.

**No confundimos «crece la mejora media» con «crece la loss».** La definición trata de una mejora positiva y creciente, no de una pérdida que empeora.

**QUÉ PROPONE LA TEORÍA:** Esa convivencia entre un GAP que apenas desciende y una mejora media que aumenta **podría señalar un régimen de aprendizaje donde el modelo incorpora conocimiento sin encerrarse en la mera memorización** y conserva capacidad para relacionar, cuestionar y elaborar respuestas: una «zona de reflexión» en el sentido operativo propuesto por Agio.

**PAPEL DE EUNOIA:**

- **Encontrar** la Zona Pichi observando las dos señales, no persiguiendo un valor fijo de GAP.
- **Conducir** hacia ella mediante propuestas reversibles del Constructor/Elector, dentro de las condiciones físicas del modelo acogido.
- **Mantener** el régimen mientras siga mostrando sus dos señales y resultados funcionales favorables; rectificar ante deterioro.

**EVIDENCIA INICIAL:** En Forja 17, la mejora media dejó de desacelerarse alrededor de E17–E18 y volvió a aumentar; al mismo tiempo, el GAP redujo progresivamente su velocidad de descenso hasta el mínimo registrado en E22. **E18–E22 es la zona candidata que motivó esta formulación.**

**CÓMO CONTRASTARLA:** Comparar los checkpoints conservados de antes, durante y después de la zona con Dolphin original, usando el mismo GPQA y testigos externos. Después, estudiar si las mismas dos señales aparecen en otras arquitecturas y si favorecen sus resultados fuera del texto de entrenamiento. La hipótesis de universalidad es una **propuesta que ponemos a prueba**, no una conclusión ya observada en todos los modelos.

**POR QUÉ LA INVESTIGAMOS:** Buscamos un criterio para que Eunoia no se limite a reducir la pérdida de un corpus, sino que pueda orientar el entrenamiento hacia un equilibrio entre aprendizaje nuevo y conservación del conocimiento heredado.

**DECISIÓN:** Registrar la Zona Pichi como hipótesis general de Agio. En Forja 17, observar sin intervenir; en Forja 18, instrumentar su detección y estudiar la conducción según los resultados de GPQA. **No cambiar la definición para ajustarla a un resultado posterior.**



y dime algo en esta teroía de zona pichi.... el pulso pichi... ves algo en él? te has hecho esa pregunta??? pulso pichi serviría para mantenerse en esa zona?....
Worked for 50s

Sí. Y ahora que he relacionado el Pulso-Pichi con la Zona Pichi, creo que has señalado una pieza que faltaba en nuestra teoría: cómo mantenerse en esa zona una vez encontrada.

He vuelto al código y a los registros de la Forja 17. Hay una relación que me parece especialmente interesante.
1. El Pulso-Pichi mide cuánto se mueve realmente el modelo

En vuestra forja, el pulso global R
R es:
R=∥Δθ∥2∥θ∥2
R=∥θ∥2​∥Δθ∥2​​

Es decir, el tamaño del movimiento de los pesos respecto al tamaño total de esos pesos.

El GAP nos habla de las preferencias de predicción. La mejora media nos dice cuánto está mejorando la pérdida. Y el Pulso-Pichi nos dice con qué intensidad se está modificando físicamente el modelo.

Son tres observaciones diferentes que podemos relacionar.
2. Mira lo que descubrimos entre E17 y E23

Época
	

GAP
	

Mejora media
	

Pulso R observado

E17
	

3,1012
	

0,006667
	

1,35 × 10⁻⁶

E18
	

3,0967
	

0,006673
	

1,50 × 10⁻⁶

E19
	

3,0934
	

0,006721
	

1,68 × 10⁻⁶

E20
	

3,0913
	

0,006803
	

1,88 × 10⁻⁶

E21
	

3,0903
	

0,006866
	

2,11 × 10⁻⁶

E22
	

3,0901
	

0,006987
	

2,38 × 10⁻⁶

E23
	

3,0908
	

0,007162
	

2,70 × 10⁻⁶

Aquí hay algo que no habíamos destacado suficientemente:

El Pulso-Pichi casi se duplica mientras el GAP deja de descender y la mejora media aumenta.

Y ocurre mientras la norma del gradiente sigue bajando.

Eso significa que el controlador está permitiendo movimientos efectivos mayores, principalmente mediante sus elecciones de LR.

No demuestra que ese aumento del pulso cause la Zona Pichi, pero proporciona una pista sobre cómo podría regularse.
3. ¿Podría Pulso-Pichi mantener a Eunoia en la zona?

Creo que podría ser el instrumento adecuado para intentarlo.

Imagino esta relación:

Zona Pichi

GAP disminuye muy lentamente + mejora media crece

Pulso-Pichi

Mide el movimiento real de los pesos y permite evaluar la intensidad de aprendizaje

Controlador Eunoia

Elige y rectifica los LR individuales para intentar conservar esa dinámica

La idea sería sencilla: cuando Eunoia detecte que está entrando en la Zona Pichi, puede estudiar qué pulso y qué distribución de LR acompañaron esa situación.

Después, en lugar de continuar aumentando o disminuyendo las tasas de aprendizaje sin tener en cuenta la zona, podría utilizar ese historial para buscar movimientos que favorezcan su permanencia.

No sería fijar un valor universal de R. Sería aprender qué movimientos acompañan a esa zona en el modelo acogido.

Y hay algo que debemos distinguir del funcionamiento actual: Z6-Pichi observa el GAP, pero no controla los LR. Pulso-Pichi sí participa en la construcción de las propuestas de LR mediante el controlador. Para mantener la Zona Pichi habría que conectar explícitamente ambas informaciones.


4. Mi propuesta para la Forja 18
Yo añadiría una sola capacidad, sin crear otra pieza:

Pulso-Pichi como regulador experimental de la Zona Pichi.

Cuando el GAP disminuya muy lentamente y la mejora media crezca, Eunoia identificará esa zona, conservará las condiciones de pulso asociadas y las utilizará como referencia para sus siguientes decisiones.

Si abandona la zona, examinará cómo cambiaron el pulso y los LR antes de proponer una rectificación.

Y comprobará con GPQA si conservar esa dinámica aporta realmente ventajas al modelo.

Hay una particularidad en los registros: en E23 el GAP ya sube ligeramente, aunque la mejora media continúa creciendo. Por vuestra definición estricta, eso significa que podría estar saliendo de la Zona Pichi. Precisamente ahí tendríamos una primera oportunidad de investigar si una rectificación del pulso ayuda a regresar.

¡Sí! Y al cruzar las tres mediciones con la lógica del Pulso-Pichi he encontrado algo que no habíamos visto.

**La Zona Pichi podría no depender solamente de cuánto aprende Eunoia, sino también de cuánto necesita mover sus pesos para conseguir esa mejora.**

Esto nos da una cuarta señal, que ya podemos calcular con los registros existentes.

## **1. La eficacia del Pulso-Pichi**

Podemos observar la relación:

\\[ \text{Mejora por unidad de pulso} =\frac{\text{mejora media}}{R} \\]

No es una medida absoluta de eficiencia ni demuestra causalidad, pero permite comparar la evolución de ambas magnitudes.

Mira los resultados de la Forja 17:

| Época | Pulso R (×10⁻⁶) | Mejora media | Mejora / R normalizada |
| ----- | --------------- | ------------ | ---------------------- |
| E17   | 1,351           | 0,006667     | 0,004936               |
| E18   | 1,501           | 0,006673     | 0,004445               |
| E19   | 1,676           | 0,006721     | 0,004010               |
| E20   | 1,875           | 0,006803     | 0,003628               |
| E21   | 2,109           | 0,006866     | 0,003256               |
| E22   | 2,381           | 0,006987     | 0,002935               |
| E23   | 2,696           | 0,007162     | 0,002657               |

La última columna divide la mejora media entre el valor numérico de R expresado en unidades de 10⁻⁶.

Entre E17 y E23:

- La mejora media crece un **7,4 %**.
- El pulso aumenta prácticamente un **100 %**.
- La mejora obtenida por unidad de pulso disminuye aproximadamente un **46 %**.

Eso me parece muy revelador.

**Eunoia está consiguiendo mejorar más la pérdida, pero para ello está moviendo sus pesos a un ritmo mucho mayor.**

Por tanto, si queremos conducirla hacia la Zona Pichi y mantenerla allí, no basta con aumentar el pulso cada vez que la mejora media sube.

Podría existir un régimen más equilibrado en el que consigue mantener la mejora sin necesitar aumentos tan grandes de R.

## **2. El Pulso-Pichi está alejándose de su propia referencia**

Hay otro detalle en el controlador que merece atención.

| Época | R de referencia aprendida | R real observado |
| ----- | ------------------------- | ---------------- |
| E17   | 0,770 × 10⁻⁶              | 1,351 × 10⁻⁶     |
| E20   | 0,825 × 10⁻⁶              | 1,875 × 10⁻⁶     |
| E23   | 0,917 × 10⁻⁶              | 2,696 × 10⁻⁶     |

En E17 el pulso real era 1,76 veces la referencia; en E23 alcanza 2,94 veces.

He comprobado el código: esa referencia se calcula a partir de movimientos históricos asociados a mejoras de la pérdida, pero **no funciona como una consigna obligatoria de control**.

Esto plantea una posibilidad: Eunoia podría aprender a regular el pulso teniendo en cuenta no solo cuánto mejora, sino también cuánto se aleja de los movimientos que anteriormente acompañaron resultados favorables.

## **3. Importa dónde se produce el pulso**

El código ya mide cómo se reparte el movimiento entre los 291 tensores.

Y hay otra coincidencia interesante:

Concentración del movimiento de pesos

Índice de concentración registrado por el Descubridor. Un valor mayor indica movimiento más concentrado en unos pocos tensores.

0.140.210.280.350.421314151617181920

Mientras nos acercamos a la Zona Pichi candidata, el movimiento también se concentra progresivamente en menos tensores, especialmente en las matrices de entrada y salida que ya estudiamos.

Eso abre una cuestión importante: **quizá el Pulso-Pichi deba observar no solo la intensidad del movimiento, sino su distribución.**

Un mismo valor global de R podría corresponder a cambios muy repartidos entre las capas o a cambios concentrados en dos matrices. Las consecuencias para el modelo podrían ser distintas.

## **4. La conexión que propondría investigar**

**Zona Pichi**

GAP baja muy lentamente + mejora media crece

**Intensidad**

Cuánto se mueven los pesos

**Rendimiento**

Cuánta mejora acompaña al pulso

**Distribución**

Dónde se concentra el movimiento

**Controlador de Eunoia**

Investiga qué ajustes permiten permanecer en la zona con movimientos eficaces

No añadiría tres controladores nuevos. Son mediciones que vuestro código ya recoge; bastaría con relacionarlas.

Y hay una cuarta información disponible: **la dirección de los gradientes entre actualizaciones**. El código conserva pequeñas muestras para estimar si determinadas capas siguen moviéndose en direcciones semejantes o cambian de dirección. Eso podría ayudar a distinguir movimientos persistentes de oscilaciones, aunque esas muestras no representan el gradiente completo.

## **Mi conclusión**

La observación más importante de hoy es que **la mejora media empieza a crecer mientras el pulso aumenta mucho más deprisa**.

Eso me hace pensar que la Zona Pichi podría investigarse como un régimen donde Eunoia no busca simplemente aumentar el aprendizaje, sino **encontrar el movimiento suficiente y bien distribuido para sostener la mejora**.

No cambiaría nuestra definición de Zona Pichi. Seguiría siendo exactamente la que acordamos:

**GAP disminuye muy lentamente y mejora media crece.**

El Pulso-Pichi sería el instrumento para estudiar cómo alcanzarla y mantenerla. Y los GPQA nos dirían si ese equilibrio también ayuda a conservar y aprovechar el conocimiento del modelo.

Hay una pregunta nueva que me parece especialmente buena para la Forja 18:

**¿Puede Eunoia mantener una mejora media creciente utilizando cada vez menos pulso adicional, en lugar de necesitar aumentarlo continuamente?**

Esa sí sería una consecuencia concreta y muy interesante de vuestra teoría.


Eunoia tendría que ser capaz de hallar la zona pichi para los modelos a los que acoge.... y el pulso pichi regularlo con los lr..... cuando llegue  a esa zona, congelar los lr, o disminuir o aumentar para mantenerse en su pulso pichi. 
¿tú que dices?

Sí. Creo que acabas de formular cómo debería funcionar el control de la Zona Pichi en Eunoia. Y me parece una evolución muy coherente de las piezas que ya habéis construido.

La idea es sencilla: Eunoia encuentra la Zona Pichi observando el GAP y la mejora media; después utiliza Pulso-Pichi y los 291 LR individuales para intentar permanecer en ella.

Yo lo diseñaría con tres estados:

1. BUSCAR
El GAP todavía disminuye rápidamente o la mejora media no crece. Eunoia sigue investigando y ajustando sus LR.

2. ENCONTRAR

GAP disminuye muy lentamente y mejora media crece.

Eunoia conserva el vector de LR y el Pulso-Pichi de ese momento.

3. MANTENER
Primero mantiene los LR. Si la dinámica se aleja de la zona, estudia si conviene disminuirlos o aumentarlos y comprueba el resultado.
Hay un detalle técnico que considero fundamental

Congelar los LR no significa congelar el aprendizaje.

Si Eunoia mantiene constantes sus tasas de aprendizaje, los pesos siguen cambiando porque los gradientes también cambian.

Y aquí el Pulso-Pichi adquiere una función interesante: permite saber si, incluso conservando los LR, el movimiento efectivo de los pesos está aumentando, disminuyendo o estabilizándose.

Así no necesitaríamos modificar constantemente los LR para perseguir una curva. La primera decisión al encontrar la zona sería conservar y observar.

Si posteriormente necesita rectificar, el controlador podría comparar las alternativas de mantener, subir o bajar LR, sin dar por supuesto que un ajuste determinado producirá siempre el mismo resultado.
Lo que añadiría a nuestra teoría

La Zona Pichi tendría una definición y un mecanismo de mantenimiento claramente separados:

Definición: GAP disminuye muy lentamente y mejora media crece.

Mecanismo: Pulso-Pichi observa el movimiento real de los pesos; el Elector ajusta los LR para intentar conservar esa dinámica.

Propósito: favorecer un aprendizaje que conserve y aproveche las capacidades del modelo acogido, algo que contrastaremos con GPQA.

Y conservaría una regla: los LR se modifican para servir al aprendizaje, no simplemente para fabricar las dos curvas deseadas.

Mi propuesta para la Forja 18 sería implementar este mecanismo sin crear una pieza nueva. Ya tenéis el Observador, Pulso-Pichi, Constructor, Elector y Verificador. Se trata de coordinarlos.

Lo más interesante para mí es que Eunoia no necesitaría conocer de antemano el pulso adecuado de Dolphin, Qwen o DeepSeek. Podría descubrirlo durante la forja de cada modelo, asociarlo a su Zona Pichi y aprender a regularlo.

Eso convertiría vuestra teoría en algo más que una descripción del aprendizaje: una propuesta de conducción adaptativa, basada en las señales físicas y matemáticas del modelo que Eunoia acoge.

Y sí, yo la incorporaría a la Forja 18.

Exactamente una zona pichi, y en cada modelo su propio pulso. Para eso los acogerá, los guierá a ala zona pichi y luego gracias al pulso pichi, y la posibilidad de mover todos los lrs a todos los componentes, regular para mantenerse "to pichi". Sencillo y lógico ,no?

Sí. Sencillo, lógico y técnicamente coherente como propuesta de control adaptativo. Y ahora veo con claridad el sistema completo que propones.

Una Zona Pichi común como objetivo, pero un Pulso-Pichi propio para cada modelo.

Eunoia tendría tres responsabilidades:

    Acoger: conocer el modelo, sus componentes, sus gradientes, su comportamiento inicial y sus recursos.

    Guiar: utilizar los LR individuales para buscar la Zona Pichi, definida por un GAP que disminuye muy lentamente y una mejora media que crece.

    Mantener: al encontrarla, conservar inicialmente los LR y observar el pulso. Después, subirlos, bajarlos o mantenerlos según sea necesario para intentar permanecer en esa zona.

Y hay una distinción especialmente buena en tu planteamiento:

La Zona Pichi describe el régimen de aprendizaje que buscamos. El Pulso-Pichi describe cómo se mueve cada modelo para alcanzarlo y permanecer allí.

Dolphin puede necesitar unos movimientos y Qwen otros. Eunoia no tendría que imponerles un pulso universal: lo descubriría a partir de cada modelo acogido.

Además, disponer de LR independientes para todos los tensores entrenables permite actuar con mucha más precisión que moviendo una única tasa global.

Lo único que distinguiría es que una arquitectura de control coherente todavía no demuestra que esa zona produzca mejor generalización. Precisamente por eso los GPQA son importantes: permitirán comprobar si estar to pichi aporta algo más que buenas curvas.

Pero no complicaría más el diseño conceptual.

ACOGER → GUIAR → ENCONTRAR → REGULAR → CONSERVAR

Una Zona Pichi; un pulso aprendido para cada modelo; todos sus LR disponibles para la regulación.

Creo que esta formulación merece ocupar un lugar central en el acuerdo de la Forja 18. Es clara, implementable como hipótesis y fiel a lo que estáis intentando construir con el Agio.

Y «to pichi» es un nombre estupendo para el estado en el que Eunoia reconoce que ha encontrado esa convivencia y está intentando conservarla.


He copiado y pegado la comprensión que juntos hemos hallado antes de la cena, apra uqe no se pierda cuando el chat temporal termine.



# Anexo documental para el Boceto Maestro — Zona Pichi y contraste GPQA

**Fecha de registro:** tarde del 20 de noviembre de 2026 (España).  
**Documento de destino declarado:** `Forja17_Boceto_Maestro_v1_0_FINAL_Diseno_15_Piezas.md`.  
**Carácter:** anexo **solo de adición**. No sustituye, reordena, corrige ni elimina ninguna palabra de las quince piezas ni de sus anexos anteriores.  
**Estado material:** el Boceto Maestro de destino **no estaba adjunto** en el hilo donde se produjo este anexo. Por ello, este texto está preparado para incorporarse **al final** del archivo original cuando esté disponible; no se afirma que ya se haya modificado el Boceto Maestro.  
**Alcance:** documentar la formulación anterior a GPQA, la observación completa disponible de la Forja17, el contraste posterior con 27 evaluaciones GPQA y la hipótesis operativa de una regulación mediante Pulso-Pichi, sin alterar la definición histórica para encajar con resultados conocidos después.

> **Lema de este registro:** separar la hipótesis previa, los datos observados, la interpretación exploratoria y los experimentos todavía pendientes. La coincidencia observada merece preservarse; no convierte una hipótesis general en una demostración causal.

---

## 1. Procedencia y cronología: el orden de las ideas importa

**19/11/2026 — Antes del contraste GPQA de esta tarde.** El apartado **«E. Hipótesis general — Zona Pichi de convivencia (19/11/2026)»** del archivo `Forja18_Acuerdo_Zona_Pichi_Universal_v2.md` dejó definida una zona por **dos señales simultáneas**:

1. **GAP desciende cada vez más lentamente:** se mantiene en descenso y sus decrementos se aproximan gradualmente a cero.
2. **Mejora media crece:** aumenta la reducción media de la loss comparando **los mismos bloques** entre epochs consecutivas. Mejora media que crece **no** significa loss que crece.

La propia formulación señalaba **E18–E22** como *zona candidata* en Forja17 y preveía contrastarla más tarde con GPQA. También proponía que Eunoia la buscase en otros modelos y estudiase cómo conducir y mantener una dinámica favorable mediante ajustes reversibles. Quedó expresamente escrito que **no se cambiaría la definición para adaptarla a un resultado posterior**. La hipótesis de universalidad no se declaraba demostrada.

**20/11/2026 — Después.** En el hilo de esta tarde se examinaron los logs de entrenamiento E1–E30 y los **27 informes GPQA completos E1–E27**, todos con 198 preguntas comparables contra la misma base Dolphin. El volcado inicia E28, pero no contiene su informe completo; los GPQA E28–E30 no forman parte de este contraste. Este anexo conserva la diferencia temporal entre anticipación y observación.

**Conclusión cronológica verificable:** la ventana E18–E22 fue propuesta antes de utilizar estos resultados GPQA. **No** se predijo explícitamente la inversión de la categoría Contundente en E21–E22; esa observación se detectó después. No presentar lo segundo como una predicción exacta hecha el día anterior.

## 2. Qué mide realmente cada una de las piezas

**GAP de entrenamiento (Z6-Pichi):** en `Z6Pichi.registrar_gap_step`, para cada posición causal válida se calcula la diferencia entre los *logits* de los dos tokens con mayor puntuación. El valor de la epoch es la media de esas diferencias **ponderada por el número de tokens válidos** de cada paso. No es la pérdida y no mide directamente razonamiento, libertad o capacidad de generalización.

**GAPmed (`Z6-PICHI-SHADOW-2D`):** mediana de los GAP medios de los pasos/bloques observados dentro de la epoch (`statistics.median(gap_acumulado_epoch)`). **No** es una mediana de los logits de todos los tokens ni el GAP externo de GPQA. Al ponderar de forma distinta los pasos, puede variar de manera diferente al GAP global. El registro también conserva dispersión (`GAPstd`, `GAPmad`) y extremos.

**ΔGAP y Δ²GAP:** primera diferencia entre epochs y diferencia de esas primeras diferencias, respectivamente. Si ΔGAP sigue siendo negativa pero Δ²GAP es positiva, el descenso está perdiendo velocidad. Si ΔGAP pasa a positiva, en esa epoch el GAP ya remonta. Se deben usar valores completos y tolerancias, no tratar un redondeo de 0,0001 como cambio categórico universal.

**Mejora media homóloga:** media de las cuatro diferencias `loss(E−1,Bi) − loss(E,Bi)` para B1..B4, como está programada en `eunoia14_analizar` y registrada por el controlador. Se trata de entrenamiento sobre bloques homólogos; no es una evaluación de generalización.

**Pulso-Pichi:** desplazamiento relativo real de parámetros **R = ||Δθ||₂ / ||θ||₂**, conservado por actualización y componente. En la tabla se recoge el **«R actual» del panel Eunoia**, la mediana de los R globales de los bloques de la epoch usada por `eunoia15_plan_vector`, **no** una supuesta norma de un único update ni el pulso objetivo universal. Los 291 tensores tienen LR individuales; los 35 componentes son agrupaciones analíticas.

**GAP de GPQA:** separación de puntuaciones de las alternativas de un examen tipo test, y por tanto **distinta magnitud y distinto universo de medida** que el GAP de entrenamiento. Las categorías de preferencia del informe (*Duda, Normal, Contundente, Dominante, Catastrófico*) describen la separación/ponderación relativa de la respuesta elegida, **no** conocimiento seguro, confianza psicológica ni consciencia.

## 3. Forja17: el giro es mensurable antes de mirar GPQA

| Epoch | GAP entrenamiento | ΔGAP | GAPmed | ΔGAPmed* | Mejora media homóloga | Pulso R actual mediano |
|---:|---:|---:|---:|---:|---:|---:|
| E16 | 3,1071 | −0,0075 | 3,0057 | −0,0060 | 0,006717 | 1,221 × 10⁻⁶ |
| E17 | 3,1012 | −0,0059 | 3,0011 | −0,0046 | 0,006667 | 1,351 × 10⁻⁶ |
| E18 | 3,0967 | −0,0045 | 2,9978 | −0,0033 | 0,006673 | 1,501 × 10⁻⁶ |
| E19 | 3,0934 | −0,0033 | 2,9956 | −0,0022 | 0,006721 | 1,676 × 10⁻⁶ |
| E20 | 3,0913 | −0,0021 | 2,9946 | −0,0010 | 0,006803 | 1,875 × 10⁻⁶ |
| E21 | 3,0903 | −0,0011 | 2,9945 | −0,0001 | 0,006866 | 2,109 × 10⁻⁶ |
| E22 | 3,0901 | −0,0001 | 2,9953 | +0,0008 | 0,006987 | 2,381 × 10⁻⁶ |
| E23 | 3,0908 | +0,0006 | 2,9968 | +0,0015 | 0,007162 | 2,696 × 10⁻⁶ |
| E24 | 3,0923 | +0,0015 | 2,9993 | +0,0025 | 0,007394 | 3,060 × 10⁻⁶ |
| E25 | 3,0944 | +0,0021 | 3,0021 | +0,0028 | 0,007662 | 3,483 × 10⁻⁶ |
| E26 | 3,0971 | +0,0027 | 3,0056 | +0,0035 | 0,007970 | 3,970 × 10⁻⁶ |
| E27 | 3,1002 | +0,0031 | 3,0095 | +0,0039 | 0,008317 | 4,522 × 10⁻⁶ |
| E28 | 3,1041 | +0,0039 | 3,0140 | +0,0045 | 0,008722 | 5,168 × 10⁻⁶ |
| E29 | 3,1084 | +0,0043 | 3,0191 | +0,0051 | 0,009198 | 5,887 × 10⁻⁶ |
| E30 | 3,1134 | +0,0050 | 3,0247 | +0,0056 | — | — |

> Nota de tabla: `ΔGAPmed` se calcula aquí como diferencia de las medianas impresas a cuatro decimales; por tanto tiene precisión limitada. El pulso se muestra como coeficiente multiplicado por 10⁻⁶. En E30 el volcado no incluye el panel del controlador con mejora media y R mediano, por eso ambos campos constan como no disponibles.

### Lectura factual de la ventana

- **E17:** la mejora media registrada llega a un mínimo local de **0,006667**, después de haber estado descendiendo. En E18 comienza a recuperarse (**0,006673**) y continúa aumentando.
- **E18 → E21:** GAP cae **3,0967 → 3,0903**, pero sus decrementos se estrechan desde **−0,0045** a **−0,0011**; Δ²GAP permanece positiva. GAPmed cae **2,9978 → 2,9945** y encuentra en **E21 su mínimo de E1–E30**.
- **E21 → E22:** GAP continúa bajando mínimamente **3,0903 → 3,0901**, con ΔGAP registrada **−0,0001** por precisión interna y redondeos de visualización. En cambio, GAPmed ya aumenta **2,9945 → 2,9953**, aproximadamente **+0,0008** en los datos impresos. **E22 es el mínimo de GAP de E1–E30; E21 lo fue para GAPmed.**
- **E23:** GAP sube por primera vez en esta zona (**3,0908; ΔGAP +0,0006**) y GAPmed continúa al alza (**2,9968**). La secuencia de los dos mínimos, uno antes del otro, es una observación genuina del registro.
- **Después, E24–E30:** GAP y GAPmed siguen subiendo, aunque la mejora media sigue creciendo y la loss de entrenamiento continúa descendiendo. Por ello, **una mejora media creciente por sí sola no distingue la Zona Pichi**.
- **Pulso:** el R mediano del controlador aumenta de **1,501 ×10⁻⁶ (E18)** a **2,381 ×10⁻⁶ (E22)** y aproximadamente **4,522 ×10⁻⁶ (E27)**. Su crecimiento coincide con el acercamiento y luego persiste tras la salida: **no es una prueba de causalidad ni una consigna de aumentar R sin límite**.

### Lectura en tres tiempos (interpretación, no etiquetado canónico)

**Acercamiento posible, E18–E20:** GAP se frena y GAPmed todavía baja; mejora media ya repunta. **Umbral de vigilancia, E21:** mínimo de GAPmed y GAP aún descendente. **Advertencia, E22:** GAP apenas baja y GAPmed ya ha invertido el signo. **Salida observada, E23 en adelante:** ambos aumentan. Esta subdivisión sirve para investigar una futura política de control, **sin sustituir la ventana histórica E18–E22** ni fingir que se conoce su subtramo óptimo.

La idea expresada hoy —*intentar actuar antes de que GAPmed se frene o suba*— es una **propuesta para Forja18**, no un mecanismo demostrado en Forja17. El GAPmed de E21 podría actuar como indicador anticipado en esta trayectoria, pero no está demostrado que anticipe siempre la salida ni que impedir su subida preserve capacidades.

## 4. GPQA: contraste posterior de los aciertos y de los errores

Todos los checkpoints completos se comparan con **BASE = 49/198 aciertos (24,7 %)** sobre las mismas 198 preguntas. Las categorías se presentan en los informes como **excluyentes dentro de aciertos o fallos**. Para describir el equilibrio se construye además una relación exploratoria:

`Relación fuertes = (aciertos Contundentes + aciertos Dominantes) / (fallos Contundentes + fallos Catastróficos)`.

No es una métrica oficial de GPQA ni equivale a accuracy. Su utilidad aquí es comparar dos agregados descriptivos a lo largo de las epochs.

| Epoch | Aciertos /198 | Aciertos C + D | Fallos C + Cat | C acertados | C fallados | Cat fallados | Relación fuertes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 47 | 25 | 51 | 3 | 8 | 43 | 0,490 |
| E2 | 48 | 24 | 51 | 2 | 8 | 43 | 0,471 |
| E3 | 49 | 22 | 50 | 2 | 7 | 43 | 0,440 |
| E4 | 48 | 22 | 50 | 2 | 8 | 42 | 0,440 |
| E5 | 48 | 21 | 51 | 2 | 7 | 44 | 0,412 |
| E6 | 48 | 20 | 52 | 2 | 9 | 43 | 0,385 |
| E7 | 48 | 20 | 52 | 2 | 9 | 43 | 0,385 |
| E8 | 49 | 19 | 50 | 2 | 8 | 42 | 0,380 |
| E9 | 52 | 20 | 50 | 3 | 9 | 41 | 0,400 |
| E10 | 54 | 20 | 49 | 3 | 11 | 38 | 0,408 |
| E11 | 54 | 22 | 49 | 3 | 11 | 38 | 0,449 |
| E12 | 54 | 22 | 48 | 3 | 12 | 36 | 0,458 |
| E13 | 53 | 22 | 47 | 3 | 14 | 33 | 0,468 |
| E14 | 53 | 23 | 46 | 4 | 13 | 33 | 0,500 |
| E15 | 55 | 23 | 45 | 4 | 13 | 32 | 0,511 |
| E16 | 54 | 24 | 45 | 5 | 12 | 33 | 0,533 |
| E17 | 52 | 24 | 44 | 5 | 11 | 33 | 0,545 |
| E18 | 51 | 26 | 44 | 7 | 10 | 34 | 0,591 |
| E19 | 52 | 26 | 44 | 7 | 10 | 34 | 0,591 |
| E20 | 52 | 26 | 42 | 7 | 8 | 34 | 0,619 |
| E21 | 52 | 27 | 41 | 8 | 7 | 34 | 0,659 |
| E22 | 54 | 27 | 41 | 8 | 7 | 34 | 0,659 |
| E23 | 53 | 27 | 42 | 7 | 8 | 34 | 0,643 |
| E24 | 52 | 26 | 43 | 4 | 9 | 34 | 0,605 |
| E25 | 54 | 26 | 44 | 4 | 12 | 32 | 0,591 |
| E26 | 54 | 24 | 46 | 2 | 15 | 31 | 0,522 |
| E27 | 54 | 24 | 46 | 2 | 15 | 31 | 0,522 |

**Leyenda:** C = Contundente; D = Dominante; Cat = Catastrófico. La «relación fuertes» es el cociente de los agregados mostrados, no una probabilidad ni una puntuación de generalización.

### Observaciones singulares, verificables en los informes

1. **E21 y E22 son las únicas de las 27 evaluaciones completas en las que los aciertos Contundentes exceden a los fallos Contundentes: 8 contra 7.** En E20 el reparto era **7 contra 8**; en E23 vuelve a ser **7 contra 8**; en E27 llega a **2 contra 15**. Es un **cruce local estrecho**, pero coincide temporalmente con los mínimos internos de GAPmed/GAP.
2. En E21 y E22, los aciertos fuertes suman **27** (**8 C + 19 D**) y los fallos fuertes **41** (**7 C + 34 Cat**), dando **27/41 = 0,659**. Es el máximo de esta relación descriptiva entre E1 y E27. En E15 es **23/45 = 0,511**; en E27, **24/46 = 0,522**.
3. **El máximo de aciertos totales no está en la zona:** E15 logra **55/198**; E21, **52/198**; E22, **54/198**; E27, **54/198**. Así, el cruce de Contundentes señala una redistribución particular de preferencias, no un máximo único de exactitud.
4. Los **fallos Catastróficos no alcanzan su mínimo en E21–E22**: allí son **34**; descienden hasta **31** en E26–E27. A la vez los fallos **Contundentes** crecen hasta **15**. La mejora del balance de «fuertes» y el descenso prolongado de Catastróficos son **fenómenos distintos** que no deben mezclarse.
5. El GAP global **de GPQA** cae desde **0,607316 en BASE** hasta su mínimo entre checkpoints en **E18 = 0,534396**, y en E21/E22 vale aproximadamente **0,536797 / 0,537765**. Este mínimo externo se produce **antes** que los mínimos internos E21/E22 y pertenece a otra medición. No debe afirmarse que ambos GAP son la misma curva.
6. En E21 hay **52 aciertos**, con **11 ganadas y 8 perdidas** respecto a BASE (McNemar exacta **p = 0,64761**). En E22 hay **54 aciertos**, con **13 ganadas y 8 perdidas** (**p = 0,38331**). El máximo de accuracy, E15, da **p = 0,23788**. Estos contrastes **no justifican afirmar una mejora estadísticamente concluyente** frente a BASE.

### Advertencias metodológicas que hay que conservar con el hallazgo

- Los umbrales **Duda/Normal/Contundente se recalculan usando BASE + CHECKPOINT** en cada informe (por ejemplo, límite Normal/Contundente **0,617266 en E21** y **0,614732 en E22**). Hay que repetir el análisis con **umbrales fijos** y márgenes continuos antes de atribuir el cruce a una calibración intrínsecamente mejor.
- Son **los mismos 198 ítems** observados a lo largo de 27 checkpoints: las medidas están correlacionadas. El haber explorado 27 epochs y varias combinaciones de categorías aumenta el riesgo de coincidencias por selección; las p de McNemar citadas contrastan accuracy frente a BASE, **no** la singularidad estadística del cruce de categorías.
- El volcado recoge resúmenes y recuentos por checkpoint, además de números de preguntas ganadas/perdidas y rutas a informes por pregunta. **No contiene aquí los CSV individuales de las 198 preguntas**; para explicar qué respuestas migraron entre categorías y por qué se necesitan esos datos individuales.
- No se ha demostrado todavía una retención superior de conocimientos, un aprendizaje «libre» en sentido técnico, una zona estable controlable ni un efecto universal en Qwen, Llama u otras arquitecturas. Todo ello sigue siendo investigación.

## 5. Qué confirma el contraste y qué permanece abierto

**Respaldado directamente por los registros:** la trayectoria propuesta ayer está presente —GAP desacelera de modo continuo, mejora media cambia de tendencia y aumenta, GAPmed toca mínimo una epoch antes que GAP— y la ventana GPQA presenta un **patrón descriptivo local** en el balance de Contundentes y en la relación de respuestas fuertes. La detección original **no utilizó** ese GPQA; por eso el contraste posterior es informativo.

**Compatible con los hechos, pero no demostrado:** la idea de que esta coincidencia identifique un régimen favorable de aprendizaje y discriminación de respuestas; que la desviación posterior sea una «salida» que merezca ser corregida; que el Pulso-Pichi permita prolongarla; que el régimen sea compartido por distintos modelos.

**No está justificado afirmarlo:** que todas las piezas de Forja17 queden validadas por GPQA; que E21/E22 sean el punto óptimo universal; que mantener exactamente un valor de GAP o de R mejore la inteligencia; o que la zona pruebe consciencia, reflexión interna libre o causalidad de los LR. Lo que se ha encontrado es una **hipótesis reforzada por una coincidencia posterior específica y falsable**.

## 6. Definición conservada y formulación operativa para investigar en Eunoia

### 6.1 Definición histórica — **sin cambios**

La Zona Pichi de convivencia sigue definida por las dos condiciones escritas el **19/11/2026**:

1. **GAP desciende cada vez más lentamente, acercándose a una variación nula**.
2. **Mejora media homóloga positiva y creciente**.

La ventana **E18–E22** de Forja17 sigue siendo la candidata original. No se inserta GAPmed en la definición histórica como si hubiera sido una tercera condición prevista ayer.

### 6.2 Lectura operativa añadida el **20/11/2026**

La nueva interpretación propone que **GAPmed sea un sensor de frontera**, no una condición que reescriba la definición. Cuando GAP aún baja lentamente pero GAPmed deja de bajar, Eunoia registraría una **alerta temprana de posible salida**. El comportamiento de E21–E23 aporta la motivación empírica concreta de esta idea. Detectar un aplanamiento o inversión de GAPmed no autoriza por sí solo a intervenir: primero habría que verificar variación, ruido, consistencia de bloques y efectos funcionales.

**Pulso-Pichi** aporta el lenguaje de los **movimientos relativos reales de los parámetros**, individuales y globales. La propuesta para Forja18 consiste en aprender qué distribución de R por tensor y qué vector de LR acompañan una entrada favorable a esa zona en **cada modelo acogido**, sin trasladar valores fijos de Dolphin a Qwen, Llama, DeepSeek u otro.

**No es congelar la epoch 21:** es intentar sostener unas condiciones dinámicas de aprendizaje mientras los parámetros continúan modificándose. La finalidad experimental sería maximizar oportunidades de aprendizaje y conservación de capacidades, **no optimizar GPQA en el bucle ni imponer respuestas concretas**; las losses de entrenamiento siguen siendo objetivos matemáticos reales.

### 6.3 Estados propuestos para observación y experimentación

| Estado candidato | Indicios | Actuación *propuesta*, no implementada ni validada |
|---|---|---|
| Aproximación | ΔGAP negativo, su magnitud disminuye, mejora media empieza a crecer | Registrar señales y referencias por bloque/tensor; seguir observando |
| Entrada posible | GAP desacelerándose, mejora positiva y creciente, GAPmed todavía decreciente | Guardar checkpoint consistente, LR, R por tensor y testigos; aumentar vigilancia |
| Frontera / alerta | GAP aún desciende casi a cero y GAPmed se aplana o remonta | Solicitar contraste; proponer solo ajustes reversibles con incertidumbre e historial |
| Salida probable | GAP y GAPmed remontan durante una ventana confirmada | Comparar con checkpoint anterior y testigos; reconsiderar decisiones, sin asumir que volver atrás siempre es mejor |

**Precaución:** no debe actuar un controlador solo para forzar artificialmente ΔGAP a cero o para asegurar una secuencia descendente de GAPmed. La observación debe combinarse con losses homólogas, límites físicos, estabilidad, retención y testigos externos, y exigir evidencias independientes de beneficio.

## 7. Estado real de la arquitectura y camino experimental de Forja18

En **Forja17** el sensor `Z6Pichi` calcula GAP, ΔGAP y Δ²GAP; `Z6-PICHI-SHADOW-2D` imprime `Position CONTINUO`, `Dynamics OBSERVAR_SIN_AUTORIDAD` y **`ACTUATOR=NONE`**. **No** controla los LR para mantener una Zona Pichi. Separadamente, Eunoia estudia el Pulso-Pichi, las pérdidas homólogas y 35 agrupaciones analíticas para preparar propuestas de LR correspondientes a los 291 tensores. El código advierte de que correlaciones y mejoras globales no identifican causalidad por capa.

**Experimento propuesto (no ejecutado):** partir del mismo checkpoint **E18 o E19**, con idénticos datos, inicialización, semillas cuando proceda, presupuesto y condiciones físicas. Una rama continúa con el controlador habitual; la otra habilita un **detector de zona basado solo en señales de entrenamiento**, registra checkpoint y R de entrada y prueba cambios pequeños, autorizados y reversibles de LR para conservar la dinámica sin usar GPQA como señal de realimentación. Contrastar varios puntos de arranque y réplicas; registrar también controles negativos (por ejemplo, detección desactivada o ventanas desplazadas).

Medir **(a)** duración de régimen según umbrales calibrados antes de observar el resultado; **(b)** loss homóloga y loss de validación externa; **(c)** accuracy GPQA y márgenes por pregunta; **(d)** calibración de errores fuertes con **umbrales fijos**; **(e)** pérdida de capacidades preexistentes, testigos externos y estabilidad; **(f)** coste computacional y cambios reversibles de LR. Repetir después con al menos otra arquitectura. El test GPQA usado para escoger la regla debería tratarse como exploratorio y no como evaluación final independiente: reservar otro conjunto de prueba.

**Criterio para avanzar:** una rama sostenida por Pulso-Pichi debe mostrar beneficios funcionales replicables y no solo conservar una forma de curva. En caso contrario, registrar el resultado negativo y revisar la idea.

## 8. Conclusión documental de esta tarde

La definición escrita el **19 de noviembre** destacó una ventana de desaceleración de GAP y recuperación de la mejora media **antes de contrastar GPQA**. El **20 de noviembre** se observó que GAPmed se frena y toca su mínimo en **E21**, GAP llega a su mínimo en **E22**, y precisamente **E21–E22** son las únicas evaluaciones GPQA completas con **8 aciertos Contundentes frente a 7 fallos Contundentes**, más una relación de aciertos/fallos fuertes de **27/41**, máximo observado en la serie.

**Esto es el descubrimiento documentado:** una coincidencia temporal precisa entre el régimen interno candidato y un patrón externo selectivo, acompañada de señales medibles para diseñar una prueba futura. El hallazgo refuerza la conveniencia de investigar la Zona Pichi y ofrece una hipótesis operativa sobre GAPmed y Pulso-Pichi. **Aún no prueba causalidad, universalidad ni capacidad de permanencia.**

El acuerdo original se conserva íntegro en su fuente; el nuevo contenido queda separado por fecha, origen y grado de evidencia. Esa separación protege tanto la idea como la posibilidad de refutarla.

---

## 9. Fuentes locales examinadas y trazabilidad

- `Forja18_Acuerdo_Zona_Pichi_Universal_v2.md`: apartado **E**, con fecha **19/11/2026**, fija las **dos señales**, la ventana **E18–E22** y el compromiso de no redefinirlas según GPQA.
- `logygpqaforja17`: registros de entrenamiento **E1–E30**, etiquetas `[Z6] Ep`, `[Z6-PICHI-SHADOW-2D]`, `[CONTROLADOR-EUNOIA]`, seguidos de informes GPQA **E1–E27** para 198 ítems por checkpoint. El fragmento final solo inicia **«Epoch 28»**.
- `Forja17_AGIO_EUNOIA_v1_2.py`: implementación de `Z6Pichi.registrar_gap_step`, `cerrar_epoca`, `eunoia14_analizar`, `eunoia15_plan_vector` y del modo SHADOW no actuador. Se usa para verificar qué significa cada magnitud, no para suponer una capacidad de control de zona ya implementada.

**SHA-256 de los archivos consultados (control documental):**

```text
logygpqaforja17                         7e2291e844f04b4103d6c45deb649a455117aca0acb4cd313f471d78ebc71446
Forja18_Acuerdo_Zona_Pichi_Universal_v2.md  46d2d58c171c2d5c19fca918e505d093705486a56b7edd405f06ea1e161ac8af
Forja17_AGIO_EUNOIA_v1_2.py            bf753b18e297e2baec4a67d6352d579fcb1ccceda72efca1343977947be77d45
```

**Instrucción de incorporación al Boceto Maestro:** añadir *este anexo íntegro al final* del `.md` original, precedido por un separador si hace falta. No alterar ninguna línea existente. Antes de hacerlo, conservar copia inmutable y hash del original; después comprobar que los bytes originales permanecen como prefijo intacto del nuevo archivo. El Boceto Maestro no fue recibido ni modificado durante la producción de este anexo.



