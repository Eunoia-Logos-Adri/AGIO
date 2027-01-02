"""CC0. Two independent, read-only accounting helpers from Forge 18/19."""
from fractions import Fraction
from math import ceil, isfinite


def caben_unidades(disponible, coste, reserva, fraccion="0.9"):
    """Projected integer count under two limits, not a safety guarantee.

    n*coste <= fraccion*disponible and disponible - n*coste > reserva.
    Returns None if even zero new units cannot leave the strict reserve.
    Use consistent units; cost must be positive and known.
    Decimal input is converted to exact rational arithmetic.
    """
    m, c, r, f = (Fraction(str(v)) for v in (disponible, coste, reserva, fraccion))
    if m < 0 or c <= 0 or r < 0 or not 0 <= f <= 1:
        raise ValueError("invalid budget, unit cost, reserve or fraction")
    if m <= r:
        return None
    return min((f*m)//c, ceil((m-r)/c)-1)


def clasificar_decision(anterior, propuesto, n_propuestas):
    """Report separate axes: numerical direction and proposal availability.

    Not an assertion of reasoning, acceptance, execution or causality.
    Exact equality here; set any domain tolerance separately.
    """
    if type(n_propuestas) is not int or n_propuestas < 0:
        raise ValueError("proposal count must be a nonnegative integer")
    if not isfinite(anterior) or not isfinite(propuesto):
        raise ValueError("missing/nonfinite measurement")
    direccion = "SUBIR" if propuesto > anterior else "BAJAR" if propuesto < anterior else "MANTENER"
    evidencia = "CON_PROPUESTAS" if n_propuestas else "SIN_PROPUESTAS"
    return direccion, evidencia
