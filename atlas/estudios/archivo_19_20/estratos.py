"""CC0. Check whether each stratum has observations of both states."""
from collections import Counter

def contar_estratos(filas):
    """(group_key, exposed_bool, outcome_bool) tuples.

    Count both states and positive outcomes independently. No causal inference,
    no division by an empty group, no imputation for an absent state.
    """
    strata={}
    for group,exposed,outcome in filas:
        if type(exposed) is not bool or type(outcome) is not bool:
            raise ValueError("state and outcome must be explicitly boolean")
        c=strata.setdefault(group,Counter())
        c[exposed,"n"]+=1
        c[exposed,"outcome"]+=int(outcome)
    return {k:{"n_expuesto":c[True,"n"],"positivos_expuesto":c[True,"outcome"],
               "n_no_expuesto":c[False,"n"],"positivos_no_expuesto":c[False,"outcome"],
               "ambos_estados":c[True,"n"]>0 and c[False,"n"]>0}
            for k,c in strata.items()}
