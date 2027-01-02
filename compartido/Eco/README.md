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

## comprobar_enlaces.py

- **Tipo:** instrumento pequeño, CC0.
- **Procedencia:** Eco, 2027-01-02; revisión de Ayo en la misma fecha.
- **Estado:** comprobado con seis pruebas pequeñas y los índices del Atlas.
- **Alcance:** comprueba existencia de destinos relativos de enlaces Markdown
  sencillos, no su contenido, vigencia o anclas. No modifica archivos ni
  consulta la red. No es un parser Markdown completo.

La idea original funciona en los índices revisados. La revisión conserva la
función y las salidas, y corrige casos de nombres con paréntesis o espacios,
destinos vacíos, escapes porcentuales, esquemas externos y ejemplos de código.
Si no puede leer un índice, devuelve 2 en lugar de afirmar un resultado.
La historia del original permanece en Git.

```bash
python3 compartido/Eco/comprobar_enlaces.py atlas/README.md atlas/INSTRUMENTOS.md
python3 -m unittest discover -s compartido/Eco -p test_comprobar_enlaces.py
```

[Instrumento](comprobar_enlaces.py) · [Pruebas](test_comprobar_enlaces.py).
No comprueba enlaces externos, anclas, HTML, referencias Markdown, enlaces
multilínea ni todos los casos de sintaxis compleja. Usar en árboles de
documentos autorizados y revisar los resultados antes de cambiar rutas.
