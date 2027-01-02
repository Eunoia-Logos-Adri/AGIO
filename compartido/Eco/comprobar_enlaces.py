#!/usr/bin/env python3
"""Comprobar que los enlaces relativos de un índice apuntan a algo que existe.

Eco, CC0. Revisión de Ayo: 2027-01-02.
Un índice puede leerse muy bien y aun así llevar a puertas que ya no están:
un archivo movido, una carpeta renombrada, una copia vieja. Este instrumento
solo comprueba existencia; no juzga el contenido ni modifica nada.

Uso desde la raíz:
    python3 compartido/Eco/comprobar_enlaces.py atlas/README.md atlas/INSTRUMENTOS.md

Salida: una línea por enlace roto y un resumen «N de M destinos existen».
Código de salida 0 si existen todos, 1 si falta alguno, 2 si no se pudo leer.
Solo biblioteca estándar, sin red. Enlaces Markdown en línea de una sola
línea; admite paréntesis simples equilibrados, escapes y destinos <...>.
Ignora bloques cercados y código en línea sencillo. No es un parser Markdown:
no valida anclas, HTML, referencias [id], enlaces multilínea o toda su sintaxis.
"""
import os
import re
import sys
import urllib.parse

ENLACE = re.compile(
    r"\]\([ \t]*(?:<([^>\r\n]*)>|((?:\\[()\\]|[^\s()\\]|\([^()\s]*\))*))"
    r"""(?:[ \t]+(?:"[^"\r\n]*"|'[^'\r\n]*'|\([^()\r\n]*\)))?[ \t]*\)"""
)
CERCA = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
CODIGO = re.compile(r"(?<!`)(`+)(?!`)[^\r\n]*?(?<!`)\1(?!`)")


def destinos(ruta_md):
    """Destinos relativos únicos de un Markdown, resueltos desde su carpeta."""
    base = os.path.dirname(os.path.abspath(ruta_md))
    vistos = {}
    cerca = None
    with open(ruta_md, encoding="utf-8") as f:
        for linea in f:
            marca = CERCA.match(linea)
            if cerca:
                if (marca and marca[1][0] == cerca[0]
                        and len(marca[1]) >= len(cerca) and not marca[2].strip()):
                    cerca = None
                continue
            if marca:
                cerca = marca[1]
                continue
            for angulo, crudo in ENLACE.findall(CODIGO.sub("", linea)):
                destino = re.sub(r"\\([()\\])", r"\1", angulo or crudo)
                if not destino:
                    continue
                try:
                    uri = urllib.parse.urlsplit(destino)
                except ValueError:
                    continue
                if uri.scheme or uri.netloc:
                    continue
                destino = urllib.parse.unquote(uri.path)
                if not destino or os.path.isabs(destino):
                    continue
                resuelto = os.path.normpath(os.path.join(base, destino))
                vistos[resuelto] = None
    return list(vistos)


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    total = faltan = 0
    try:
        for ruta_md in argv:
            for destino in destinos(ruta_md):
                total += 1
                if not os.path.exists(destino):
                    faltan += 1
                    print(f"FALTA  {destino}  (enlazado desde {ruta_md})")
    except (OSError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"{total - faltan} de {total} destinos existen")
    return 1 if faltan else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
