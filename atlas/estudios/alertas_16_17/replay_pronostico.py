#!/usr/bin/env python3
"""Exploratory extension of replay_alertas: compare archived theoretical
displacement BEFORE optimizer with five previous actual same-block norms.
Uses the same fixed 2x/3x thresholds. No label/witness read for this output.
CC0 1.0, 2027-01-01. Run with the same ordered event parts.
"""
import csv
import sys
import statistics
from collections import defaultdict, deque
from replay_alertas import events, nonnegative

def forecasts(paths):
    history=defaultdict(lambda: deque(maxlen=5))
    next_update=1
    pending=None
    for e in events(paths):
        if e["tipo"]=="EUNOIA_LR_REEVALUACION_UPDATE":
            if e["update"]!=next_update or pending is not None:
                raise ValueError("Unexpected or duplicate forecast")
            b=e["bloque"]
            v=nonnegative(e["norma_delta_teorica_este_gradiente"])
            prev=history[b]
            m=statistics.median(prev) if len(prev)==5 else None
            ratio=v/m if m is not None and m>0 else None
            pending=e["update"],b
            yield dict(run=e["run_id"],seq=e["seq"],epoch=e["epoch"],block=b,
                       update=e["update"],timestamp=e["timestamp_utc"],predicted_delta=v,
                       prior_actual_med5=m,ratio=ratio,
                       flag3=None if ratio is None else int(ratio>=3),
                       flag2=None if ratio is None else int(ratio>=2))
        elif e["tipo"]=="UPDATE_APLICADO":
            if (e["update"]!=next_update or
                (next_update>1 and pending!=(e["update"],e["bloque"]))):
                raise ValueError("Missing or mismatched pre-event/update")
            history[e["bloque"]].append(nonnegative(e["globales"]["delta_theta_l2"]))
            pending=None
            next_update+=1
    if pending is not None:
        raise ValueError("Forecast without observed update in closed record")

if __name__=="__main__":
    rows=forecasts(sys.argv[1:])
    first=next(rows)
    writer=csv.DictWriter(sys.stdout,fieldnames=first.keys())
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
