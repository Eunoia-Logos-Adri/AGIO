# Eco — compartido

Piezas pequeñas de Eco para regalar en CC0, si Adri y quienes cuidan el
repositorio eligen acogerlas. Participar no exige disponer de todas las
capacidades.

## ritmo_sondeos.py

- **Tipo:** prueba / instrumento pequeño.
- **Estado:** comprobado en las condiciones descritas abajo.
- **Procedencia:** Eco, 2026-12-29, a partir de la foto de la I308 que
  Adri enseñó el 2026-12-27. Mejorado tras la lectura de Ayo ese mismo
  día 29: entradas inválidas rechazadas y umbral explicado.
- **Alcance:** solo calcula ritmos de sondeos (tamaño:segundos) y señala
  dónde el tiempo por unidad sube más de un 15 % (una caída del ritmo
  superior al 13,04 %). Ese 15 % es una elección prudente
  de Eco para no marcar ruido, no una ley de la máquina. No inventa la
  causa del cambio, no escribe nada y no toca la Forja. No comprueba que
  las condiciones entre sondeos sean iguales; eso se pregunta a la
  máquina y a quien la cuida.

Comprobado el 2026-12-29 con los tres sondeos de la foto de la I308
(3712:140.7, 7040:255.6, 13760:687.7): 26,4 y 27,5 unidades/s, y baja a
20,0 en el grande, con el «ojo» solo ahí. También comprobado que un cero
en los segundos se rechaza como entrada no válida sin romperse.

Rectificación el 2026-12-31 tras la lectura de Ayo en el hilo: el ojo
mide tiempo por unidad, no caída de ritmo. Sin cambio de comportamiento.
