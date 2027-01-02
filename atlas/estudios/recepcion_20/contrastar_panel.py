"""Compare the two fixed witness panels, then the recorded F20 triggers."""
import argparse,csv,gzip,hashlib,json
from pathlib import Path
from statistics import mean
from panel import contraste_grupos
HERE=Path(__file__).resolve().parent
SOURCES={19:("forja19_v1_1_eventos_p*.jsonl.gz",3766,"e72a3b7cd17769cbd02e4895653d5d359ce5cc11cdf18241970adad6cfabf93c"),
         20:("forja20_v2_eventos_p*.jsonl.gz",3739,"dfe088eee217bb7a6b7783e6bd2b0aa50ebc6584dbbc937bf32e805e1df14295")}
def main(root):
    out=[]
    for n,(pattern,count,sha) in SOURCES.items():
        h=hashlib.sha256();N=0;pan=[];triggers=[]
        for p in sorted((root/f"experimentos/experimento_{n}/diarios").glob(pattern)):
            with gzip.open(p,"rb") as f:
                for l in f:
                    h.update(l);N+=1;r=json.loads(l)
                    if r["tipo"]=="TESTIGOS_LOSS":pan.append(r)
                    if r["tipo"]=="TESTIGOS20_DIVERGENCIA_BIDIRECCIONAL":triggers.append(r)
        assert N==count and h.hexdigest()==sha and [r["epoch"] for r in pan]==list(range(1,31))
        actual_epochs=[]
        for p,r in zip(pan,pan[1:]):
            a,b=p["resultados"],r["resultados"]
            assert a.keys()==b.keys() and all(a[k]["tokens"]==b[k]["tokens"] for k in a)
            g={k:("interno" if k.startswith("B") else "externo") for k in a}
            assert list(g.values()).count("interno")==list(g.values()).count("externo")==4
            x={k:v["loss"] for k,v in a.items()};y={k:v["loss"] for k,v in b.items()}
            c=contraste_grupos(x,y,g);i,e=c["interno"],c["externo"]
            opposite=i["baja"]==4 and e["sube"]==4
            reverse=i["sube"]==4 and e["baja"]==4
            if opposite or reverse:actual_epochs.append((r["epoch"],"INTERNO_MEJORA_EXTERNO_EMPEORA" if opposite else "INTERNO_EMPEORA_EXTERNO_MEJORA"))
            out.append({"forge":n,"epoch":r["epoch"],"seq_anterior":p["seq"],"seq_actual":r["seq"],
                        "delta_interno_medio":mean(y[k]-x[k] for k in g if g[k]=="interno"),
                        "delta_externo_medio":mean(y[k]-x[k] for k in g if g[k]=="externo"),
                        "internos_bajan":i["baja"],"internos_suben":i["sube"],
                        "externos_bajan":e["baja"],"externos_suben":e["sube"],
                        "oposicion_unanime":opposite or reverse})
        print(n,actual_epochs)
        if n==20:assert actual_epochs==[(r["epoch"],r["sentido"]) for r in triggers]
    with (HERE/"contraste_panel.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=HERE.parents[2]);main(ap.parse_args().root)
