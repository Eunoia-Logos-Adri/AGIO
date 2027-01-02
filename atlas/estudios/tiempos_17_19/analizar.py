"""Read-only archival comparisons; Python standard library, no training."""
import argparse
import collections
import csv
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
from intervalos import tiempos_intervalos

HERE=Path(__file__).resolve().parent
SOURCES={
 "17":("experimentos/experimento_17/forja17_eventos_p*.jsonl.gz",2969,"bc8374b080350d701a46d4fde855e17d16d88385c8d19530559c32a8c550cfa1"),
 "18":("experimentos/experimento_18/diagnostico_forja18_v1_2.jsonl.gz",256,"3b68c3cffe6bd4f1fcdd730fd92bf992906ade7db4dd8d2c636c93e0973cc239"),
 "19":("experimentos/experimento_19/diarios/forja19_v1_1_eventos_p*.jsonl.gz",3766,"e72a3b7cd17769cbd02e4895653d5d359ce5cc11cdf18241970adad6cfabf93c")}
KEEP={"ACTUALIZADOR_FASES_C2","ATMA_UPDATE","CHECKPOINT","CHECKPOINT_ARCHIVADO_17","ARCHIVO19_INICIO_TURNO","ARCHIVO19_FIN_TURNO","RUN_START","RUN_END","ATMA_ACOGIDA","BLOQUE_LOSS_PRE","EUNOIA_LR_REEVALUACION_UPDATE","EPOCH_START"}

def source(root,spec):
    glob,n_expected,sha_expected=spec
    result=[];all_kinds={};h=hashlib.sha256();n=0;first=last=None
    for p in sorted(root.glob(glob)):
        with gzip.open(p,"rb") as f:
            for l in f:
                h.update(l);n+=1
                r=json.loads(l)
                if first is None:first=r["timestamp_utc"]
                last=r["timestamp_utc"]
                if r["seq"] in all_kinds:raise ValueError("duplicate event sequence")
                all_kinds[r["seq"]]=r["tipo"]
                if r["tipo"] in KEEP:result.append(r)
    if n!=n_expected or h.hexdigest()!=sha_expected:raise ValueError("input mismatch")
    return result,all_kinds,first,last

def select(rows,kind):return [r for r in rows if r["tipo"]==kind]
def ts(r):return datetime.fromisoformat(r["timestamp_utc"]).timestamp()
def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(root):
    phases=[];summaries=[];arch_rows=[]
    for forge,spec in SOURCES.items():
        rows,kinds,first,last=source(root,spec);f=select(rows,"ACTUALIZADOR_FASES_C2");atma=select(rows,"ATMA_UPDATE");archives=select(rows,"CHECKPOINT_ARCHIVADO_17")
        assert [x["update"] for x in f]==list(range(1,len(f)+1))
        assert [x["update"] for x in atma]==list(range(1,len(f)+1))
        for x in f:
            phases.append({"forge":forge,"seq":x["seq"],"update":x["update"],"precheck_s":x["precheck_s"],
                           "total_step_s":x["total_step_s"],"chunks":x["chunks"],"major_faults":x["fallos_pagina_mayores"],
                           "minor_faults":x["fallos_pagina_menores"],**x["fases_s"]})
        for n in sorted({36,len(f)}):
            a=f[:n]
            summaries.append({"forge":forge,"updates":n,"precheck_sum_s":sum(r["precheck_s"] for r in a),
                              "precheck_median_s":median(r["precheck_s"] for r in a),
                              "step_sum_s":sum(r["total_step_s"] for r in a),"chunks":sum(r["chunks"] for r in a),
                              "major_faults":sum(r["fallos_pagina_mayores"] for r in a),
                              "minor_faults":sum(r["fallos_pagina_menores"] for r in a),
                              "atma_sum_s":sum(r["segundos"] for r in atma[:n])})
        print(forge,"observed interval", (datetime.fromisoformat(last)-datetime.fromisoformat(first)).total_seconds(),
              "archives",len(archives),"logical bytes",sum(r["bytes"] for r in archives))
        if forge=="19":
            start={r["checkpoint"]:r for r in select(rows,"ARCHIVO19_INICIO_TURNO")}
            end={r["checkpoint"]:r for r in select(rows,"ARCHIVO19_FIN_TURNO")}
            arch={r["checkpoint"]:r for r in archives}
            assert len(start)==len(end)==len(arch)==23 and start.keys()==end.keys()==arch.keys()
            intervals=[]
            for name,a in start.items():
                b=end[name];c=arch[name]
                assert a["seq"]+1==c["seq"] and c["seq"]+1==b["seq"]
                assert kinds[a["seq"]-1]=="CHECKPOINT" and c["sha256_verificado"] and b["error"] is None
                intervals.append((ts(a),ts(b)))
                arch_rows.append({"checkpoint":name,"update":a["update"],"seq_start":a["seq"],"seq_verified":c["seq"],
                                  "seq_end":b["seq"],"start_utc":a["timestamp_utc"],"end_utc":b["timestamp_utc"],
                                  "turn_s":b["segundos"],"verified_bytes":c["bytes"]})
            print("F19 archived turn sum",sum(r["turn_s"] for r in arch_rows),
                  "timestamp sum/union/excess",tiempos_intervalos(intervals))
        elif forge=="17":
            context=collections.Counter((kinds.get(r["seq"]-1),kinds.get(r["seq"]+1)) for r in archives)
            print("F17 archive completion neighbor types",context)
    write("fases_por_update.csv",phases);write("resumen_fases.csv",summaries);write("turnos_archivo19.csv",arch_rows)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=HERE.parents[2]);main(ap.parse_args().root)
