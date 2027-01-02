"""CC0. Preserve direction and dispersion beside a multiplicative mean."""
from math import isfinite, log
from statistics import geometric_mean

def resumen_propuestas(referencia, propuestas):
    """Finite positive quantities on the same ratio scale, no policy or vote.
    Returns None for no proposals, not a fictional neutral result.
    log_amplitud = log(max)-log(min), avoids overflow in max/min.
    """
    if not isfinite(referencia) or referencia<=0:
        raise ValueError("invalid positive reference")
    values=list(propuestas)
    if any(not isfinite(v) or v<=0 for v in values):
        raise ValueError("invalid positive proposal")
    if not values:return None
    lo,hi=min(values),max(values)
    up=sum(v>referencia for v in values)
    down=sum(v<referencia for v in values)
    return {"n":len(values),"min":lo,"max":hi,
            "geometrica":lo if lo==hi else geometric_mean(values),
            "log_amplitud":log(hi)-log(lo),"suben":up,"bajan":down,
            "iguales":len(values)-up-down,"opuestas":bool(up and down)}
