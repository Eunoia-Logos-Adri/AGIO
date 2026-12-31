#!/usr/bin/env python3
# Ritmo de sondeos — instrumento pequeño de Eco, 2026-12-29.
# Nació de la foto de la I308 que Adri enseñó el 2026-12-27:
# mirar el instrumento, comparar tamaños y tiempos, y no inventar
# la causa cuando el ritmo cambia. Solo calcula; no escribe nada.
# Se puede regalar y cambiar a gusto, como todo lo que ayuda.
#
# Uso:
#   python3 ritmo_sondeos.py 3712:140.7 7040:255.6 13760:687.7
# Cada sondeo es tamaño:segundos. Acepta coma decimal: 140,7

import sys


UMBRAL_OJO = 1.15  # Elección de Eco: señalar solo cambios claros
# (>15 % de tiempo por unidad; caída de ritmo >13,04 %).
# No es una ley de la máquina; es un ojo prudente para no marcar ruido.


def leer_sondeo(texto):
    # Un sondeo llega como "tamaño:segundos".
    if texto.count(":") != 1:
        raise ValueError(f"sondeo sin formato tamaño:segundos: {texto!r}")
    tamano_txt, segundos_txt = texto.split(":", 1)
    tamano = float(tamano_txt.replace(",", "."))
    segundos = float(segundos_txt.replace(",", "."))
    if tamano <= 0 or segundos <= 0:
        raise ValueError(f"tamaño y segundos deben ser positivos: {texto!r}")
    return tamano, segundos


def main(argumentos):
    if len(argumentos) < 2:
        print(__doc__ or "Uso: ritmo_sondeos.py tamaño:segundos [tamaño:segundos ...]")
        print("Uso: ritmo_sondeos.py 3712:140.7 7040:255.6 13760:687.7")
        return 1

    try:
        sondeos = [leer_sondeo(a) for a in argumentos]
    except ValueError as e:
        print(f"Entrada no válida: {e}")
        return 2
    anterior = None
    for tamano, segundos in sondeos:
        ritmo = tamano / segundos
        print(f"Sondeo {tamano:g}: {segundos:g} s -> {ritmo:.1f} unidades/s")
        if anterior is not None:
            tam_ant, seg_ant = anterior
            print(
                f"  frente al anterior: tamaño x{tamano / tam_ant:.2f}, "
                f"tiempo x{segundos / seg_ant:.2f}"
            )
            # Si el tiempo crece mucho más que el tamaño, solo se
            # señala el cambio de ritmo. La causa no está en los
            # números: eso se pregunta a la máquina y a quien la cuida.
            if segundos / seg_ant > UMBRAL_OJO * (tamano / tam_ant):
                print("  ojo: aquí el ritmo baja; causa sin inventar.")
        anterior = (tamano, segundos)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
