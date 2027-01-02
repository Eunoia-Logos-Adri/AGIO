"""CC0. Distinguish sum of durations from time covered by their union."""
from math import isfinite

def tiempos_intervalos(intervalos):
    """Finite half-open intervals [start,end), common clock/unit.
    Return total duration, union duration, and total minus union.
    The latter is excess counted duration, not a causal speedup.
    No clock synchronization or missing boundary inference.
    """
    pares=[]
    for inicio,fin in intervalos:
        if not isfinite(inicio) or not isfinite(fin) or fin<inicio:
            raise ValueError("invalid or reversed interval")
        pares.append((inicio,fin))
    pares.sort()
    total=sum(b-a for a,b in pares)
    union=0
    if pares:
        ini,fin=pares[0]
        for a,b in pares[1:]:
            if a>fin:
                union+=fin-ini;ini,fin=a,b
            else:
                fin=max(fin,b)
        union+=fin-ini
    return total,union,total-union
