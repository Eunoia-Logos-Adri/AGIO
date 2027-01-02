"""Reproduce the compact-journal audit without loading the models."""
import argparse,collections,csv,hashlib,json,tarfile
from pathlib import Path
from recepcion import auditar
HERE=Path(__file__).resolve().parent
SOURCES={
 19:("Forja19_cierre_metadatos.tar.gz",5027,"f3258492bc296c38f4358e396575734b040c428ae0bc29a2427a7cdab1fdeceb"),
 20:("Forja20_metadatos_y_entendimiento.tar.gz",5356,"735180bbfe91de4022e4c93d4ee31e0570cd63554ac4473f61a0fba9915946c8")}
def read(root,n):
    name,count,sha=SOURCES[n]
    with tarfile.open(root/f"experimentos/experimento_{n}"/name) as t:
        b=t.extractfile("entendimiento_agio.jsonl").read()
    assert hashlib.sha256(b).hexdigest()==sha
    d=[json.loads(l) for l in b.splitlines()]
    assert len(d)==count and [r["id"] for r in d]==list(range(1,count+1)) and len({r["run_id"] for r in d})==1
    return d
def main(root):
    report={};rows=[]
    for n in SOURCES:
        d=read(root,n); by_id={r["id"]:r for r in d}
        pubs=[(r["id"],r["datos"]["destinatarios"]) for r in d if r["tipo"]=="CONOCIMIENTO_COMPARTIDO"]
        reads=[(r["id"],r["pieza"],i) for r in d if r["tipo"]=="LECTURA_EVIDENCIA_20" for i in r["datos"]["ids"]]
        cons=[(r["id"],r["pieza"],r["datos"]["evidencia_id"],r["datos"]["juicio"]) for r in d if r["tipo"]=="CONSIDERACION_EVIDENCIA_20"]
        audit=auditar(pubs,reads,cons)
        bytheme=collections.defaultdict(collections.Counter)
        for (p,a),v in audit.items():
            theme=by_id[p]["datos"]["tema"];bytheme[theme][v["estado"]]+=1
            if v["lecturas"]:
                rows.append({"forge":n,"publication_id":p,"theme":theme,"actor":a,
                             "read_id":";".join(map(str,v["lecturas"])),
                             "consideration_id":";".join(str(x) for x,_ in v["consideraciones"]),
                             "labels":";".join(str(v) for _,v in v["consideraciones"])})
        qs=[r for r in d if r["tipo"]=="PREGUNTA_INTERCAPACIDAD"]
        answers={r["datos"]["propuesta_id"]:r for r in d if r["tipo"]=="RESPUESTA_INTERCAPACIDAD"}
        question_pairs=[]
        for q in qs:
            a=answers.get(q["id"])
            if a:
                assert a["id"]>q["id"] and a["pieza"]==q["datos"]["destinatario"]
                question_pairs.append({"epoch":q["epoch"],"question_id":q["id"],"answer_id":a["id"],"actor":a["pieza"]})
        report[n]={"publicaciones":len(pubs),"pares_destinatarios":len(audit),
                   "estados":dict(collections.Counter(v["estado"] for v in audit.values())),
                   "distintas_publicaciones_leidas":len({p for (p,a),v in audit.items() if v["lecturas"]}),
                   "lecturas_explicitas":len(reads),"consideraciones_explicitas":len(cons),
                   "lecturas_identificadas_no_historicas":sum(r["datos"].get("identificada") is True and r["datos"].get("historico") is False for r in d if r["tipo"]=="LECTURA_EVIDENCIA_20"),
                   "actores_con_lectura":dict(collections.Counter(a for _,a,_ in reads)),
                   "juicios":dict(collections.Counter(v for *_,v in cons)),
                   "por_tema":{k:dict(v) for k,v in bytheme.items()},
                   "preguntas_y_respuestas_vinculadas":question_pairs}
    (HERE/"resultado.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    with (HERE/"lecturas_y_consideraciones.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({n:{k:v for k,v in r.items() if k!="por_tema"} for n,r in report.items()},indent=2,ensure_ascii=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=HERE.parents[2]);main(ap.parse_args().root)
