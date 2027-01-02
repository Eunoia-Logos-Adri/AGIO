"""Small CC0 adaptations; do not execute historical shell commands."""
import os
import stat


def nuevas_unicas(existentes, candidatas, clave=lambda x: x):
    """Return only first occurrences of previously unseen hashable keys."""
    vistas = {clave(x) for x in existentes}
    nuevas = []
    for x in candidatas:
        k = clave(x)
        if k not in vistas:
            nuevas.append(x)
            vistas.add(k)
    return nuevas


def vistazo_archivo(ruta, inicio=4096, final=4096):
    """Return non-overlapping raw byte excerpts and exact omitted byte count.

    For a stable regular disk file (not virtual files such as /proc). Byte budgets are NOT token budgets.
    This is not a snapshot, integrity check or authorization mechanism.
    """
    if any(type(n) is not int or n < 0 for n in (inicio, final)):
        raise ValueError("Use nonnegative integer byte budgets")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(ruta, flags), "rb", buffering=0) as f:
        antes = os.fstat(f.fileno())
        if not stat.S_ISREG(antes.st_mode):
            raise ValueError("Regular file required")
        n = antes.st_size
        a = min(n, inicio)
        b = min(n - a, final)
        cabeza = f.read(a)
        if b:
            f.seek(n - b)
            cola = f.read(b)
        else:
            cola = b""
        despues = os.fstat(f.fileno())
        if (len(cabeza) != a or len(cola) != b
                or (n, antes.st_mtime_ns, antes.st_ctime_ns) !=
                (despues.st_size, despues.st_mtime_ns, despues.st_ctime_ns)):
            raise OSError("File changed or short read")
    return {"inicio": cabeza, "final": cola, "total_bytes": n,
            "omitidos_bytes": n - a - b}
