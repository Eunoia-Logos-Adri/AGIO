"""CC0. Compare two fixed groups without collapsing to one mean."""
from math import isfinite

def contraste_grupos(anterior, actual, grupos):
    """Match by ID; all values must be finite and group membership fixed.
    Direction is exact numeric comparison; interpretation depends on metric.
    Returns per-group counts; does not decide which direction is desirable.
    """
    if set(anterior)!=set(actual) or set(actual)!=set(grupos):
        raise ValueError("unmatched measurement identities")
    res={}
    for k,before in anterior.items():
        after=actual[k]
        if not isfinite(before) or not isfinite(after):
            raise ValueError("nonfinite measurement")
        counts=res.setdefault(grupos[k],{"sube":0,"baja":0,"igual":0})
        counts["sube" if after>before else "baja" if after<before else "igual"]+=1
    return res
