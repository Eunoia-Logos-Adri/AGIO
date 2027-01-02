#!/usr/bin/env python3
"""Compare archived pre-step, FP64 chunk-theoretical and actual norms.
CC0 1.0, 2027-01-02. Read one run, no model access, no changes to input.
Use with the same ordered event files as replay_alertas.py.
"""
import csv
import math
import sys
from replay_alertas import events, nonnegative


def compare(paths):
    pending = None
    detail = None
    next_update = 1
    for e in events(paths):
        kind = e["tipo"]
        if kind == "EUNOIA_LR_REEVALUACION_UPDATE":
            if e["update"] != next_update or pending is not None:
                raise ValueError("Unexpected projection")
            pending = e
        elif kind == "PRONOSTICO_R_INMEDIATO_PRESTEP":
            if e["update"] != next_update or detail is not None:
                raise ValueError("Unexpected component projection")
            detail = e
        elif kind == "UPDATE_APLICADO":
            if e["update"] != next_update:
                raise ValueError("Missing or unordered update")
            g = e["globales"]
            t = nonnegative(g["delta_theta_teorico_l2"])
            a = nonnegative(g["delta_theta_l2"])
            if not t or not a:
                raise ValueError("Zero reference")
            cs = {c["capa"]: c for c in e["componentes"]}
            if len(cs) != len(e["componentes"]):
                raise ValueError("Repeated component")
            exact = math.sqrt(math.fsum(
                (nonnegative(c["lr"])*nonnegative(c["grad_l2"]))**2
                for c in cs.values()))
            if not math.isclose(exact, t, rel_tol=1e-10):
                raise ValueError("Component terms do not reconstruct theory")
            if next_update > 1:
                if pending is None or any(pending[k] != e[k] for k in ("run_id","epoch","bloque","update")):
                    raise ValueError("Missing or mismatched pre-step record")
                p = nonnegative(pending["norma_delta_teorica_este_gradiente"])
                n = under = over = equal = 0
                recalc = None
                if detail is not None:
                    d = detail["tensores"]
                    if set(d) == set(cs):
                        recalc = math.sqrt(math.fsum(
                            (cs[k]["lr"]*nonnegative(d[k]["grad_actual"]))**2
                            for k in cs))
                        if not math.isclose(recalc, p, rel_tol=1e-10):
                            raise ValueError("Pre-step and actual LR/component terms differ")
                        n = len(cs)
                        under = sum(d[k]["grad_actual"] < cs[k]["grad_l2"] for k in cs)
                        over = sum(d[k]["grad_actual"] > cs[k]["grad_l2"] for k in cs)
                        equal = n-under-over
                yield dict(run=e["run_id"], update=next_update, epoch=e["epoch"],
                           block=e["bloque"], seq_pre=pending["seq"], seq_post=e["seq"],
                           pre_norm=p, chunk_theory=t, actual_norm=a,
                           pre_vs_theory=(p-t)/t, actual_vs_theory=(a-t)/t,
                           pre_vs_actual=(p-a)/a,
                           matched_components=n, pre_grad_under=under,
                           pre_grad_over=over, pre_grad_equal=equal,
                           precalc_from_actual_lr=recalc)
            elif pending is not None:
                raise ValueError("Unexpected first projection")
            pending=detail=None
            next_update+=1
    if pending is not None or detail is not None:
        raise ValueError("Incomplete final update")


if __name__ == "__main__":
    rows=compare(sys.argv[1:])
    first=next(rows)
    writer=csv.DictWriter(sys.stdout,fieldnames=first.keys())
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
