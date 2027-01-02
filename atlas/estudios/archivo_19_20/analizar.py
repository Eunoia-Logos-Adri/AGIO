"""Reproduce the observed clock/archival contrasts from archived records."""
import argparse,ast,collections,csv,datetime,gzip,hashlib,json,re
from pathlib import Path
from estratos import contar_estratos
HERE=Path(__file__).resolve().parent
SOURCES={19:(3766,"e72a3b7cd17769cbd02e4895653d5d359ce5cc11cdf18241970adad6cfabf93c","logsenygpqaparaAyoepochsforja19.txt"),
         20:(3739,"dfe088eee217bb7a6b7783e6bd2b0aa50ebc6584dbbc937bf32e805e1df14295","logsterminalforja20ygpqa")}
def main(root):
    reports={};rows=[]
    def seconds(a,b):return (datetime.datetime.fromisoformat(b)-datetime.datetime.fromisoformat(a)).total_seconds()
    for n,(N,sha,log) in SOURCES.items():
        exp=root/f"experimentos/experimento_{n}";h=hashlib.sha256();count=0
        kinds={};archive=[];at={};ph={};start=[];ends=[];affinity=[];rs=re_=None;last=None
        for p in sorted((exp/"diarios").glob("forja*_eventos_p*.jsonl.gz")):
            with gzip.open(p,"rb") as f:
                for l in f:
                    h.update(l);count+=1;r=json.loads(l)
                    k=r["tipo"];seq=r["seq"];kinds[seq]=(k,r["update"]);last=r["timestamp_utc"]
                    if k=="CHECKPOINT_ARCHIVADO_17":archive.append(r)
                    if k=="ATMA_UPDATE":at[r["update"]]=r
                    if k=="ACTUALIZADOR_FASES_C2":ph[r["update"]]=r
                    if k=="ARCHIVO19_INICIO_TURNO":start.append(r)
                    if k=="ARCHIVO19_FIN_TURNO":ends.append(r)
                    if k=="ARCHIVADOR20_AFINIDAD":affinity.append(r)
                    if k=="RUN_START":rs=r["timestamp_utc"]
                    if k=="RUN_END":re_=r["timestamp_utc"]
        assert count==N and h.hexdigest()==sha and len(kinds)==N
        assert set(at)==set(ph)==set(range(1,121)) and len(archive)==23 and all(r["sha256_verificado"] for r in archive)
        rt=ast.literal_eval(re.search(r"\[HF\] (\{'train_runtime':[^\n]+?\})",(exp/log).read_text()).group(1))["train_runtime"]
        updates_with_archive={}
        neighbors=collections.Counter()
        for r in archive:
            a=kinds.get(r["seq"]-1,(None,None));b=kinds.get(r["seq"]+1,(None,None))
            neighbors[(a[0],b[0])]+=1
            if a[0]=="BLOQUE_LOSS_PRE" and b[0]=="EUNOIA_LR_REEVALUACION_UPDATE":
                assert a[1]==b[1]
                updates_with_archive[a[1]]=r["seq"]
        total_atma=sum(r["segundos"] for r in at.values())
        reports[n]={"hf_train_runtime_s":rt,"sum_atma_s":total_atma,"arithmetic_residual_s":rt-total_atma,
                    "run_start_to_run_end_s":seconds(rs,re_),"run_start_to_last_event_s":seconds(rs,last),
                    "archive_completions":len(archive),"archive_bytes_logical":sum(r["bytes"] for r in archive),
                    "archive_turn_sum_s":sum(r["segundos"] for r in ends) if ends else None,
                    "archive_neighbor_counts":[{"before":a,"after":b,"count":v} for (a,b),v in neighbors.items()],
                    "affinity":affinity[0]["cpus"] if affinity else None,
                    "minimum_memavailable_gib":min(r["min_memavailable_calculo_gib"] for r in at.values()),
                    "direct_regions_counts":dict(collections.Counter(len(r["directas"]) for r in at.values())),
                    "major_page_faults_in_step_profiles":sum(r["fallos_pagina_mayores"] for r in ph.values())}
        assert rs and re_
        for u,r in at.items():
            f=ph[u];rows.append({"forge":n,"update":u,"block":r["bloque"],"epoch":r["epoch"],
                                 "direct_regions":len(r["directas"]),"seq_atma":r["seq"],"seq_profile":f["seq"],
                                 "archive_completion_in_record_sequence":updates_with_archive.get(u),
                                 "major_faults":f["fallos_pagina_mayores"],"atma_s":r["segundos"],
                                 "memavailable_min_gib":r["min_memavailable_calculo_gib"]})
    f20=[r for r in rows if r["forge"]==20]
    near=[r for r in f20 if r["archive_completion_in_record_sequence"] is not None];other=[r for r in f20 if r["archive_completion_in_record_sequence"] is None]
    reports["f20_neighborhood"]={name:{"n":len(group),"major_positive":sum(r["major_faults"]>0 for r in group),
                                      "major_total":sum(r["major_faults"] for r in group)}
                                  for name,group in [("archive_completion_adjacent_to_pre_loss",near),("other_updates",other)]}
    first=min(r["update"] for r in near)
    strata=contar_estratos([((r["block"],r["direct_regions"],"before" if r["update"]<first else "after_or_at"),r["archive_completion_in_record_sequence"] is not None,r["major_faults"]>0) for r in f20])
    reports["f20_strata"]=[{"block":k[0],"direct_regions":k[1],"period":k[2],**v} for k,v in sorted(strata.items())]
    with (HERE/"updates.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (HERE/"resultado.json").write_text(json.dumps(reports,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(reports,indent=2,ensure_ascii=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=HERE.parents[2]);main(ap.parse_args().root)
