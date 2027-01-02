"""CC0. Group a finite batch by immutable identity, retain all requests."""

def proyectar_una_vez(solicitudes, registros, clave, proyectar):
    """(request_id, full_key) pairs + a source iterable.

    Distinct identity includes data version and operation context, not merely
    a name. The projection must be pure and return small immutable values.
    Only requested keys are projected. No full records or global cache retained.
    Duplicate requested source keys and missing sources fail explicitly.
    """
    por_clave = {}
    peticiones = set()
    for peticion, identidad in solicitudes:
        if peticion in peticiones:
            raise ValueError(f"duplicate request id: {peticion!r}")
        peticiones.add(peticion)
        por_clave.setdefault(identidad, []).append(peticion)
    halladas = set()
    resultados = {}
    for registro in registros:
        identidad = clave(registro)
        if identidad not in por_clave:
            continue
        if identidad in halladas:
            raise ValueError(f"duplicate source identity: {identidad!r}")
        valor = proyectar(registro)
        halladas.add(identidad)
        for peticion in por_clave[identidad]:
            resultados[peticion] = valor
    faltan = por_clave.keys() - halladas
    if faltan:
        raise ValueError(f"{len(faltan)} missing source identities")
    return resultados
