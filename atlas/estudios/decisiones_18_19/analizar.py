"""Reproduce the two archival contrasts. Run from repository root (stdlib)."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
from instrumentos import caben_unidades, clasificar_decision

HERE=Path(__file__).resolve().parent
EXPECTED18="3b68c3cffe6bd4f1fcdd730fd92bf992906ade7db4dd8d2c636c93e0973cc239"
EXPECTED19="e72a3b7cd17769cbd02e4895653d5d359ce5cc11cdf18241970adad6cfabf93c"

def events(paths, expected, count, kinds):
    h=hashlib.sha256();n=0;rows=[]
    for p in paths:
        with gzip.open(p,"rb") as f:
            for l in f:
                h.update(l); n+=1
                r=json.loads(l)
                if r["tipo"] in kinds: rows.append(r)
    if n!=count or h.hexdigest()!=expected: raise ValueError("unexpected source digest or record count")
    return rows

def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def main(root):
    a=events([root/"experimentos/experimento_18/diagnostico_forja18_v1_2.jsonl.gz"],EXPECTED18,256,{"ATMA_UPDATE","ATMA18_RECTIFICACION_MEMORIA"})
    b=events(sorted((root/"experimentos/experimento_19/diarios").glob("forja19_v1_1_eventos_p*.jsonl.gz")),EXPECTED19,3766,{"AGIO18_DECISION_COMUN","ATMA_UPDATE"})
    at={r["update"]:r for r in a if r["tipo"]=="ATMA_UPDATE"}
    rejections=[]
    for r in a:
        if r["tipo"]!="ATMA18_RECTIFICACION_MEMORIA":continue
        x=r["razon"];m=x["memavailable_gib"];c=x["coste_marginal_usado_gib"]
        cap=caben_unidades(m,c,8)
        if cap is None or x["n_altas"]<=cap:raise ValueError("unexpected rejection")
        rejections.append({"update":r["update"],"seq_rejection":r["seq"],"seq_actual":at[r["update"]]["seq"],
                           "available_gib":m,"assumed_marginal_gib":c,"requested_extra":x["n_altas"],
                           "projected_extra_ceiling":cap,"projected_delta_gib":x["delta_incremental_gib"],
                           "actual_direct_regions":len(at[r["update"]]["directas"])})
    assert len(rejections)==13
    write("presupuestos18.csv",rejections)
    decision_rows=[];total=collections.Counter()
    for r in b:
        if r["tipo"]!="AGIO18_DECISION_COMUN":continue
        if len(r["decisiones"])!=291 or len({d["tensor"] for d in r["decisiones"]})!=291:raise ValueError("tensor map mismatch")
        cnt=collections.Counter(clasificar_decision(d["lr_anterior"],d["lr_propuesto"],len(d["propuestas_comunes_lr"])) for d in r["decisiones"])
        assert sum(v for (direction,evidence),v in cnt.items() if evidence=="SIN_PROPUESTAS")==r["sin_propuestas"]
        assert cnt["MANTENER","CON_PROPUESTAS"]==r["mantener_con_propuestas"]
        assert all(sum(v for (direction,evidence),v in cnt.items() if direction==k)==v0 for k,v0 in r["conteos"].items())
        total.update(cnt)
        decision_rows.append({"epoch":r["epoch"],"block_destination":r["bloque"],"seq":r["seq"],**{f"{direction}_{evidence}":cnt[direction,evidence] for direction in ("SUBIR","MANTENER","BAJAR") for evidence in ("CON_PROPUESTAS","SIN_PROPUESTAS")}})
    assert len(decision_rows)==119
    write("decisiones19.csv",decision_rows)
    print("F18 projected ceilings:",[r["projected_extra_ceiling"] for r in rejections])
    print("F19:",dict(total))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=HERE.parents[2])
    args=parser.parse_args();main(args.root)
