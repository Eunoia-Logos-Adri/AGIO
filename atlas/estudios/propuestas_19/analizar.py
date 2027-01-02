"""Historical replay of recorded proposals, not a new experiment."""
import argparse,collections,csv,gzip,hashlib,json,math
from pathlib import Path
from resumen import resumen_propuestas
HERE=Path(__file__).resolve().parent
EXPECTED="e72a3b7cd17769cbd02e4895653d5d359ce5cc11cdf18241970adad6cfabf93c"
def main(root):
    h=hashlib.sha256();n=0;counts=collections.Counter();rows=[];examples=[]
    for p in sorted((root/"experimentos/experimento_19/diarios").glob("forja19_v1_1_eventos_p*.jsonl.gz")):
        with gzip.open(p,"rb") as f:
            for l in f:
                h.update(l);n+=1;r=json.loads(l)
                if r["tipo"]!="AGIO18_DECISION_COMUN":continue
                total=collections.Counter()
                assert len(r["decisiones"])==291 and len({d["tensor"] for d in r["decisiones"]})==291
                for d in r["decisiones"]:
                    a,b=d["lr_anterior"],d["lr_propuesto"]
                    s=resumen_propuestas(a,d["propuestas_comunes_lr"].values())
                    if s is None:
                        total["sin_propuestas"]+=1; continue
                    assert s["n"]==3
                    assert math.isclose(s["geometrica"],b,rel_tol=1e-14)
                    total["con_propuestas"]+=1
                    total["media_reproducida"]+=1
                    if s["opuestas"]:
                        total["opuestas"]+=1
                        if b>a:total["opuestas_resultado_sube"]+=1
                        elif b<a:total["opuestas_resultado_baja"]+=1
                        else:total["opuestas_resultado_igual"]+=1
                        if (s["suben"]>s["bajan"] and b<a) or (s["bajan"]>s["suben"] and b>a):
                            total["direccion_contraria_mayoria"]+=1
                        if s["min"]/a<=.9 and s["max"]/a>=1.1 and abs(b/a-1)<=.01:
                            total["opuestas_10pct_resultado_1pct"]+=1
                            examples.append({"seq":r["seq"],"epoch":r["epoch"],"block":r["bloque"],"tensor":d["tensor"],
                                             "lr_previo":a,"lr_resultante":b,"cambio_relativo":b/a-1,
                                             "factor_max_min":s["max"]/s["min"],"propuestas":d["propuestas_comunes_lr"]})
                counts.update(total)
                keys=("sin_propuestas","con_propuestas","media_reproducida","opuestas","opuestas_resultado_sube","opuestas_resultado_baja","opuestas_resultado_igual","direccion_contraria_mayoria","opuestas_10pct_resultado_1pct")
                rows.append({"seq":r["seq"],"epoch":r["epoch"],"block":r["bloque"],**{k:total[k] for k in keys}})
    assert n==3766 and h.hexdigest()==EXPECTED and len(rows)==119
    with (HERE/"por_frontera.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={"conteos":dict(counts),"umbrales_descriptivos":{"propuestas_min_rel_max_rel":[.9,1.1],"resultado_distancia_max_rel":.01},
            "ejemplos_mayor_amplitud_en_subgrupo":sorted(examples,key=lambda r:r["factor_max_min"],reverse=True)[:5]}
    (HERE/"resultado.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=HERE.parents[2]);main(ap.parse_args().root)
