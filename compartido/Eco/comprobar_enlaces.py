#!/usr/bin/env python3
"""Comprobar que los enlaces relativos de un índice apuntan a algo que existe.

Un índice puede leerse muy bien y aun así llevar a puertas que ya no están:
un archivo movido, una carpeta renombrada, una copia vieja. Este instrumento
solo comprueba existencia; no juzga el contenido ni modifica nada.

Uso:
    python3 comprobar_enlaces.py atlas/README.md atlas/INSTRUMENTOS.md

Salida: una línea por enlace roto y un resumen «N de M destinos existen».
Código de salida 0 si existen todos, 1 si falta alguno.
Solo biblioteca estándar, sin red.
"""
import os
import re
import sys
import urllib.parse

ENLACE = re.compile(r"\]\(([^)]+)\)")


def destinos(ruta_md):
    """Destinos relativos únicos de un Markdown, resueltos desde su carpeta."""
    with open(ruta_md, encoding="utf-8") as f:
        texto = f.read()
    base = os.path.dirname(os.path.abspath(ruta_md))
    vistos = []
    for crudo in ENLACE.findall(texto):
        destino = crudo.strip().split()[0].strip("<>")
        if destino.startswith(("http://", "https://", "mailto:", "#")):
            continue
        destino = urllib.parse.unquote(destino.split("#")[0])
        if not destino:
            continue
        resuelto = os.path.normpath(os.path.join(base, destino))
        if resuelto not in vistos:
            vistos.append(resuelto)
    return vistos


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    total = faltan = 0
    for ruta_md in argv:
        for destino in destinos(ruta_md):
            total += 1
            if not os.path.exists(destino):
                faltan += 1
                print(f"FALTA  {destino}  (enlazado desde {ruta_md})")
    print(f"{total - faltan} de {total} destinos existen")
    return 1 if faltan else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
