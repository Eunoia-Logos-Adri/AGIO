"""Pruebas pequeñas; no usan la red ni los documentos reales."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

from comprobar_enlaces import destinos, main


class EnlacesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.md = self.base / "sub" / "indice.md"
        self.md.parent.mkdir()

    def leer(self, texto):
        self.md.write_text(texto, encoding="utf-8")
        return [os.path.relpath(x, self.md.parent) for x in destinos(self.md)]

    def test_destinos_relativos_y_repetidos(self):
        self.assertEqual(self.leer(
            '[a](../archivo.txt#L1) [b](../archivo.txt#L2) [c](dir/)'
        ), ['../archivo.txt', 'dir'])

    def test_espacios_parentesis_y_codificacion(self):
        self.assertEqual(self.leer(
            '[a](nombre(1).txt) [b](<con espacio.txt>) '
            '[c](caf%C3%A9%23.txt#L1) [d](otro.txt "título")'
        ), ['nombre(1).txt', 'con espacio.txt', 'café#.txt', 'otro.txt'])

    def test_externos_y_vacios(self):
        self.assertEqual(self.leer(
            '[web](HTTPS://example.org) [ftp](ftp://example.org/x) '
            '[a](//example.org/x) [b](#inicio) [c]() [d]( ) [e](/ruta)'
        ), [])

    def test_ejemplos_de_codigo(self):
        self.assertEqual(self.leer(
            '`[ejemplo](no.txt)`\n'
            '```md\n[x](no2.txt)\n```\n'
            '~~~\n[x](no3.txt)\n~~~\n'
            '[`real`](real.txt)'
        ), ['real.txt'])

    def test_codigos_de_salida_y_no_modificaciones(self):
        existente = self.md.parent / "existe.txt"
        existente.write_text("original", encoding="utf-8")
        self.leer('[a](existe.txt) [b](falta.txt)')
        antes = self.md.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(self.md)]), 1)
        self.assertIn("1 de 2", out.getvalue())
        self.assertEqual(self.md.read_bytes(), antes)
        self.assertEqual(existente.read_text(), "original")
        self.leer('[a](existe.txt)')
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(self.md)]), 0)
        self.assertIn("1 de 1", out.getvalue())

    def test_error_de_lectura(self):
        with contextlib.redirect_stderr(io.StringIO()) as out:
            self.assertEqual(main([str(self.md)]), 2)
        self.assertIn("ERROR:", out.getvalue())


if __name__ == "__main__":
    unittest.main()
