"""Replay archived references with exact hashes; no model/network required."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from una_vez import proyectar_una_vez

HERE=Path(__file__).resolve().parent
RAW_SHA="e72a3b7cd17769cbd02e4895653d5d359ce5cc11cdf18241970adad6cfabf93c"
CHANNEL_SHA="f3258492bc296c38f4358e396575734b040c428ae0bc29a2427a7cdab1fdeceb"
RUN="20261121T090628260710Z-7bb49c89"
SOURCE="forja19_v1_1_eventos.jsonl"

def main(root):
    exp=root/"experimentos/experimento_19"
    with tarfile.open(exp/"Forja19_cierre_metadatos.tar.gz") as t:
        compact=t.extractfile("entendimiento_agio.jsonl").read()
    assert hashlib.sha256(compact).hexdigest()==CHANNEL_SHA
    events=[json.loads(line) for line in compact.splitlines()]
    assert len(events)==5027 and [r["id"] for r in events]==list(range(1,5028))
    def identity(run,seq):
        return run,SOURCE,RAW_SHA,seq,"sha256_raw_line"
    requests=[]
    for r in events:
        assert r["run_id"]==RUN
        ref=r.get("referencia") or {}
        if ref.get("archivo")==SOURCE:
            requests.append((r["id"],identity(r["run_id"],ref["seq"])))
    counts=collections.Counter(k for _,k in requests)
    ids_by_key=collections.defaultdict(list)
    for i,k in requests:ids_by_key[k].append(i)
    naive={};repeated_bytes=collections.Counter();n=0;h=hashlib.sha256();raw_size=0
    def records():
        nonlocal n,raw_size
        for path in sorted((exp/"diarios").glob("forja19_v1_1_eventos_p*.jsonl.gz")):
            with gzip.open(path,"rb") as f:
                for line in f:
                    h.update(line);n+=1;raw_size+=len(line)
                    r=json.loads(line)
                    assert r["run_id"]==RUN
                    k=identity(r["run_id"],r["seq"])
                    for i in ids_by_key[k]:
                        naive[i]=hashlib.sha256(line).hexdigest()
                    repeated_bytes[r["tipo"]]+=max(0,counts[k]-1)*len(line)
                    yield k,line
    calls=0
    def project(x):
        nonlocal calls
        calls+=1
        return hashlib.sha256(x[1]).hexdigest()
    result=proyectar_una_vez(requests,records(),lambda x:x[0],project)
    assert h.hexdigest()==RAW_SHA and n==3766 and len(counts)==n
    assert result==naive and calls==len(counts)
    report={
        "channel_records":len(events),"channel_bytes":len(compact),
        "source_records":n,"source_bytes":raw_size,"source_references":len(requests),
        "unselected_channel_records":len(events)-len(requests),
        "distinct_source_identities":len(counts),"reference_multiplicity":dict(collections.Counter(counts.values())),
        "naive_projection_calls":len(naive),"grouped_projection_calls":calls,
        "duplicated_projection_input_bytes":sum(repeated_bytes.values()),
        "naive_projection_input_bytes":raw_size+sum(repeated_bytes.values()),
        "grouped_projection_input_bytes":raw_size,
        "repeated_input_bytes_by_event_type":dict(repeated_bytes),
        "identical_result_digests_by_request":len(result),
    }
    (HERE/"resultado.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=HERE.parents[2])
    main(parser.parse_args().root)
